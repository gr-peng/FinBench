"""Execute order-sensitive financial programs against full binary transitions and real vintage changes."""

from collections import Counter, defaultdict
from dataclasses import replace
import hashlib
from itertools import product

import macro_reader_repair as output
import macro_receipt as rates
import quantlib_calendar_data as files
import receipt_interface_bench as receiver
import receipt_interface_repair as interface
import receipt_order_graph as graph
import receipt_order_model as model
import receipt_stream_model as runtime
import receipt_writer_agent as writer

OUT = model.FROZEN.parent / "receipt_order_benchmark.json"


def binary_windows(finite_widths):
    for n in finite_widths:
        for x, y in product(range(1 << n), repeat=2):
            yield (
                model.Ordered(
                    f"binary-{n}/{x}/{y}",
                    f"binary-{n}",
                    graph.bits(x, n),
                    graph.bits(y, n),
                    (1,) * n,
                    count=2,
                ),
                (0,),
            )


def windows(finite_widths=(3, 4, 5), output_width=8, rate_width=6):
    yield from binary_windows(finite_widths)
    for family, source, width, grid in (
        (
            "output",
            output.output_windows(1970, 2026),
            output_width,
            range(-10000, 60001, 5000),
        ),
        (
            "unemployment",
            rates.windows(1970, 2026),
            rate_width,
            range(3_000_000, 10_000_001, 100_000),
        ),
    ):
        for w in source:
            if w.width == width:
                yield (
                    model.Ordered(
                        f"{w.release}/{w.skip}",
                        family,
                        tuple(w.before[j] for j in range(width)),
                        tuple(w.after[j] for j in range(width)),
                        (1,) * width,
                        count=2,
                    ),
                    grid,
                )


def action_symbol(answer, error):
    if error:
        return b"E"
    if answer is None:
        return b"R"
    return b"1" if answer else b"0"


def evaluate(programs, stream, signatures=False, reference=None):
    programs = dict(programs)
    programs.update(
        bitset=reference
        if reference is not None
        else interface.compile_pair(model.BITSET, with_index=True, bitwise=True),
        carry_count=interface.compile_pair(interface.REF),
        reuse={"write_sql": "SELECT NULL", "read_sql": "SELECT 1"},
    )
    by_code = defaultdict(list)
    for n, p in programs.items():
        by_code[p["write_sql"], p["read_sql"]].append(n)
    reps = {names[0]: programs[names[0]] for names in by_code.values()}
    totals = defaultdict(Counter)
    counts = defaultdict(lambda: defaultdict(Counter))
    source = defaultdict(Counter)
    examples = {}
    traces = {n: hashlib.sha256() for n in reps} if signatures else {}
    for case, grid in stream:
        source[case.tag].update(
            windows=1,
            unchanged=case.before == case.after,
            multiple_edits=len(case.edits) > 1,
        )
        env = writer.Runner(runtime.window(case))
        try:
            for t in grid:
                q = replace(case, threshold=t)
                params = q.public()
                want = q.truth(q.before) == q.truth(q.after)
                source[q.tag].update(queries=1, flips=not want)
                for rep, prog in reps.items():
                    _, ans, error = runtime.execute(env, prog, params)
                    if signatures:
                        traces[rep].update(action_symbol(ans, error))
                    item = receiver.counters(want, ans, error)
                    counts[q.tag][rep].update(item)
                    totals[rep].update(item)
                    ek = f"{q.tag}/{rep}"
                    if ek not in examples and (error or ans is None or ans != want):
                        examples[ek] = dict(
                            key=q.key,
                            threshold=t,
                            before=q.before,
                            after=q.after,
                            expected=want,
                            actual=ans,
                            error=error,
                        )
        finally:
            env.close()
    by_group = {
        g: {n: rs[names[0]] for names in by_code.values() for n in names}
        for g, rs in counts.items()
    }
    total = {n: totals[names[0]] for names in by_code.values() for n in names}
    for g, rs in by_group.items():
        if rs["bitset"]["correct_direct"] != source[g]["queries"]:
            raise ValueError(
                "Ordered bitset disagrees with the independent adjacent-pair oracle"
            )
    result = dict(
        source=source,
        totals=total,
        by_source=by_group,
        unique_sql_pairs=len(reps),
        first_failures=examples,
    )
    if signatures:
        result["action_sha256"] = {
            n: traces[names[0]].hexdigest() for names in by_code.values() for n in names
        }
    return result


def run():
    frozen = files.load(model.FROZEN)
    if frozen["protocol_sha256"] != files.sha(model.PROTOCOL.read_bytes()):
        raise ValueError("Ordered financial screen protocol mismatch")
    result = evaluate(
        {key: r["program"] for key, r in frozen["repairs"].items()}, windows()
    )
    total, by_group = result["totals"], result["by_source"]
    theory = {}
    for n in (3, 4, 5):
        theory[str(n)] = {
            ("adjacent" if k is None else f"count_{k}"): graph.distinguish(n, k)
            for k in (None, *range(1, n + 1))
        }
        if any(
            v["symmetric_required_rereads"]
            for k, v in theory[str(n)].items()
            if k != "adjacent"
        ):
            raise ValueError("Full multiset unexpectedly loses count information")
        if theory[str(n)]["adjacent"]["symmetric_required_rereads"] == 0:
            raise ValueError("No order-symmetry obstruction found")
    cells = {}
    for surface, evidence in product(model.SURFACES, model.EVIDENCE):
        keys = [f"{i}/{surface}/{evidence}" for i in range(4)]
        cells[f"{surface}/{evidence}"] = dict(
            modes=[frozen["repairs"][k]["source"].get("mode") for k in keys],
            all_correct=[
                total[k]["correct_direct"] == total[k]["queries"] for k in keys
            ],
            by_source={
                g: [scores[k]["correct_direct"] for k in keys]
                for g, scores in by_group.items()
            },
        )
    files.save(
        OUT,
        result
        | dict(
            theory=theory,
            cells=cells,
            frozen_sha256=files.sha(model.FROZEN.read_bytes()),
        ),
    )
    print("Order-dependent histories", dict(result["source"]), flush=True)
    print(
        "Correct in all receivers",
        {k: sum(v["all_correct"]) for k, v in cells.items()},
        flush=True,
    )
    print(
        "Optimal one-word alphabet and unavoidable symmetric rereads",
        {
            n: (
                r["adjacent"]["states"],
                r["adjacent"]["symmetric_required_rereads"],
                r["adjacent"]["queries"],
            )
            for n, r in theory.items()
        },
        flush=True,
    )


if __name__ == "__main__":
    run()
