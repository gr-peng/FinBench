"""Audit counterexample selection using only actual unaided model proposals."""

from collections import Counter
from itertools import chain

import quantlib_calendar_data as files
import receipt_interface_repair as compiler
import receipt_new_vintages as new
import receipt_order_bench as receiver
import receipt_order_local as local
import receipt_order_model as first
import receipt_teaching as teacher

PROTOCOL = teacher.PROTOCOL.parent / "natural_pool_protocol.json"
OUT = teacher.OUT.parent / "receipt_natural_pool_benchmark.json"


def pools():
    early = files.load(first.FROZEN)["repairs"]
    later = files.load(local.FROZEN)["repairs"]
    taught = files.load(teacher.FROZEN)["repairs"]
    groups = {
        "initial": early,
        "joint": {k: v for k, v in later.items() if "/joint/" in k},
        "writer_only": {k: v for k, v in later.items() if "/writer_only/" in k},
        "teaching_open": {k: v for k, v in taught.items() if k.endswith("/open")},
    }
    by_expr = {}
    rows = {}
    mapping = {}
    invalid = {}
    for group, items in groups.items():
        entries = []
        for name, p in items.items():
            expr = p["source"].get("row_expr")
            try:
                compiler.scalar(expr, {":x", ":threshold", ":id"}, bitwise=True)
            except ValueError as exc:
                invalid[f"{group}/{name}"] = str(exc)
                entries.append(None)
                continue
            if expr not in by_expr:
                rep = f"generated_{len(by_expr)}"
                by_expr[expr] = rep
                rows[rep] = expr
            entries.append(by_expr[expr])
        mapping[group] = entries
    mapping["union"] = [x for entries in mapping.values() for x in entries]
    return rows, mapping, invalid


def run():
    rows, pool, invalid = pools()
    signatures = {}
    _, _, programs, all_examples, training = teacher.training(rows, signatures)
    labels = list(programs)
    markers = {n: 1 << j for j, n in enumerate(labels)}
    decisions = {}
    for name, r in pool.items():
        candidates = [v for v in dict.fromkeys(r) if v is not None]
        mask = sum(markers[k] for k in candidates)
        examples = [
            dict(key=x["key"], eliminates=x["eliminates"] & mask) for x in all_examples
        ]
        records = {}
        for method in ("random", "targeted"):
            trials = []
            for seed in range(16):
                selected = teacher.choose(examples, seed, 1, method)[0]
                survivors = [
                    c for c in candidates if not selected["eliminates"] & markers[c]
                ]
                trials.append(dict(example=selected["key"], survivors=survivors))
            records[method] = trials
        decisions[name] = dict(
            attempts=len(r),
            invalid=r.count(None),
            candidates=candidates,
            syntax_counts=dict(Counter(x for x in r if x is not None)),
            training_behaviors=len({signatures[c] for c in candidates}),
            records=records,
        )
    source = {}
    result = receiver.evaluate(
        programs,
        chain(receiver.binary_windows((8,)), new.windows(source, (10, 11), (1, 4, 7))),
        signatures=True,
    )
    correct = {
        n: result["totals"][n]["queries"] == result["totals"][n]["correct_direct"]
        for n in programs
    }
    for d in decisions.values():
        d["oracle_has_solution"] = any(correct[n] for n in d["candidates"])
        d["held_behaviors"] = len({result["action_sha256"][p] for p in d["candidates"]})
        scored = {}
        for mode, records in d["records"].items():
            summary = Counter()
            for rec in records:
                survivors = rec["survivors"]
                summary.update(
                    seeds=1,
                    abstentions=not survivors,
                    first_pass=bool(survivors) and correct[survivors[0]],
                    every_survivor_passes=bool(survivors)
                    and all(correct[c] for c in survivors),
                )
            scored[mode] = summary
        d["outcomes"] = scored
    files.save(
        OUT,
        result
        | dict(
            pools=decisions,
            rows=rows,
            source_calls=pool,
            invalid=invalid,
            candidate_correct=correct,
            training=training,
            development_action_sha256=signatures,
            archives=source,
            protocol_sha256=files.sha(PROTOCOL.read_bytes()),
        ),
    )
    print(
        "Model-generated pools",
        {
            k: (
                d["attempts"],
                d["training_behaviors"],
                d["oracle_has_solution"],
                d["outcomes"]["random"]["first_pass"],
                d["outcomes"]["targeted"]["first_pass"],
            )
            for k, d in decisions.items()
        },
        flush=True,
    )


if __name__ == "__main__":
    run()
