"""Independent three-row exhaustive evaluation and new five/eight-period financial receivers."""

import itertools
from collections import Counter, defaultdict
from dataclasses import replace

import blind_receipt_cases as base
import macro_reader_repair as output
import macro_receipt as unemployment
import quantlib_calendar_data as files
import receipt_breadth_data as data
import receipt_breadth_model as parent_model
import receipt_interface_repair as repair
import receipt_stream_model as runtime
import receipt_writer_agent as writer

OUT = parent_model.FROZEN.parent / "receipt_interface_benchmark.json"


def tiny():
    rows = list(itertools.product((-1, 0, 1), repeat=3))
    for x, y in itertools.product(rows, repeat=2):
        yield data.Breadth(f"tiny/{x}/{y}", "finite", x, y, (1, 1, 1), threshold=0)


def natural():
    sources = (
        ("output", output.output_windows(1970, 2026), 8, 8, range(-10000, 60001, 5000)),
        (
            "unemployment",
            unemployment.windows(1970, 2026),
            6,
            5,
            range(3_000_000, 10_000_001, 100_000),
        ),
    )
    for family, windows, width, n, thresholds in sources:
        for w in windows:
            if w.width != width:
                continue
            x, y = (
                tuple(rows[i] for i in range(width - n, width))
                for rows in (w.before, w.after)
            )
            key = f"{family}/{w.release}/{w.skip}/{n}"
            t = thresholds[int(base.digest(key), 16) % len(thresholds)]
            yield data.Breadth(key, family, x, y, (1,) * n, threshold=t)


def counters(want, answer, err):
    return dict(
        queries=1,
        flips=not want,
        correct_direct=not err and answer is not None and answer == want,
        wrong=not err and answer is not None and answer != want,
        wrong_reuse=not err and answer is True and not want,
        explicit_rereads=not err and answer is None,
        errors=bool(err),
    )


def evaluate(programs):
    parents = files.load(parent_model.FROZEN)["writers"]
    programs = dict(programs)
    programs.update(
        {
            "parent": parents["initial"],
            "blind_review": parents["blind"],
            "additive_reference": repair.compile_pair(repair.REF),
            "always_reuse": {"write_sql": "SELECT NULL", "read_sql": "SELECT 1"},
        }
    )
    by_code = defaultdict(list)
    for n, p in programs.items():
        by_code[p["write_sql"], p["read_sql"]].append(n)
    unique = {names[0]: programs[names[0]] for names in by_code.values()}
    stats = defaultdict(lambda: defaultdict(Counter))
    source = defaultdict(Counter)
    dates = defaultdict(set)
    failures = {}
    for case in itertools.chain(tiny(), natural()):
        dates[case.tag].add(
            case.key.split("/")[1] if case.tag != "finite" else case.key
        )
        source[case.tag].update(
            windows=1,
            unchanged_windows=case.before == case.after,
            multiple_edits=len(case.edits) > 1,
            threshold_ties=case.threshold in (*case.before, *case.after),
        )
        env = writer.Runner(runtime.window(case))
        try:
            for k in range(1, len(case.before) + 1):
                query = replace(case, count=k)
                params = query.public()
                want = query.truth(query.before) == query.truth(query.after)
                source[case.tag].update(queries=1, flips=not want)
                for rep, prog in unique.items():
                    _, ans, error = runtime.execute(env, prog, params)
                    stats[case.tag][rep].update(counters(want, ans, error))
                    if (error or ans is None or ans != want) and (
                        case.tag,
                        rep,
                    ) not in failures:
                        failures[case.tag, rep] = dict(
                            query=case.key,
                            k=k,
                            threshold=case.threshold,
                            before=case.before,
                            after=case.after,
                            answer=ans,
                            expected=want,
                            error=error,
                        )
        finally:
            env.close()
    for group, seen in dates.items():
        source[group][
            "distinct_vintages" if group != "finite" else "distinct_table_pairs"
        ] = len(seen)
    full = {}
    for group, results in stats.items():
        full[group] = {
            n: results[names[0]] for names in by_code.values() for n in names
        }
        correct = full[group]["additive_reference"]
        if (
            correct["queries"] != correct["correct_direct"]
            or correct["flips"] != source[group]["flips"]
        ):
            raise ValueError("Reference disagrees with native sorted-row answer")
    return dict(
        source=source,
        results=full,
        unique_sql_pairs=len(unique),
        first_failures={
            f"{g}/{rep}": example for (g, rep), example in failures.items()
        },
    )


def run():
    frozen = files.load(repair.FROZEN)
    if frozen["protocol_sha256"] != files.sha(repair.PROTOCOL.read_bytes()):
        raise ValueError("Interface protocol mismatch")
    result = evaluate({n: row["program"] for n, row in frozen["repairs"].items()})
    full = result["results"]
    cells = {}
    for surface, evidence in itertools.product(repair.SURFACES, repair.EVIDENCE):
        keys = [f"{i}/{surface}/{evidence}" for i in range(4)]
        pass_by_source = {
            g: [r[n]["correct_direct"] == r[n]["queries"] for n in keys]
            for g, r in full.items()
        }
        cells[f"{surface}/{evidence}"] = dict(
            by_source=pass_by_source,
            all_receivers=[
                all(ch[i] for ch in pass_by_source.values()) for i in range(4)
            ],
        )
    files.save(
        OUT,
        result | dict(cells=cells, frozen_sha256=files.sha(repair.FROZEN.read_bytes())),
    )
    print("Independent receivers", dict(result["source"]), flush=True)
    print(
        "Fully correct submitted repairs",
        {k: sum(v["all_receivers"]) for k, v in cells.items()},
        flush=True,
    )


if __name__ == "__main__":
    run()
