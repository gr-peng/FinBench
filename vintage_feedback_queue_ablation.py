"""Pair successful and harmful reorderings on identical mandatory batches."""

import argparse
from collections import Counter, defaultdict
from dataclasses import replace

import numpy as np

import vintage_feedback_queue_experiment as study

OUT = study.SUMMARY.with_name("vintage_feedback_queue_pairs.json")
PAIRS = (
    ("planned_queue", "planned_fifo"),
    ("planned_queue_probe", "planned_fifo_probe"),
    ("planned_queue", "planned_fifo_probe"),
    ("adaptive_queue", "planned_queue"),
    ("adaptive_queue", "adaptive_fifo"),
    ("fine_queue", "planned_queue"),
)


def paired(candidate, reference):
    if candidate["authority"] != reference["authority"]:
        raise ValueError("A queue is paired to a different release or filing")
    left = {t["index"]: t for t in candidate["tasks"]}
    right = {t["index"]: t for t in reference["tasks"]}
    if {i: t["slot"] for i, t in left.items()} != {i: t["slot"] for i, t in right.items()}:
        raise ValueError("Reordering changed mandatory tasks or deadlines")
    indices = left.keys()
    moved = sum(left[i]["time"] != right[i]["time"] for i in indices)
    evidence = sum(left[i]["result"]["history"] != right[i]["result"]["history"] for i in indices)
    verified = sum(left[i]["result"]["verified"] - right[i]["result"]["verified"] for i in indices)
    left_probes, right_probes = int(candidate["probe"] is not None), int(reference["probe"] is not None)
    return dict(authority=candidate["authority"], savings=reference["objective"] - candidate["objective"],
                evidence_changes=evidence, moved=moved, extra_verified=verified, probes_saved=right_probes-left_probes,
                shared_model=candidate["shared_model"], initial_gate=candidate["gate_log_odds"])


def expected_savings(engine, record, rule):
    public = [row["slot"] for row in sorted(record["tasks"], key=lambda row: row["index"])]
    slots = []
    for slot in public:
        task = slot["task"]
        shape = study.sim.base.Task(tuple(task["cached"]), tuple(task["risk"]), task["threshold"], task["cap"])
        slots.append(study.sim.Slot(shape, slot["deadline"], slot["exports"]))
    prices = []
    for policy in (replace(rule, advance=0), rule):
        queue = study.sim.Queue(engine, tuple(slots), None, policy)
        prices.append(float(np.interp(engine.stationary, engine.grid, queue.value(queue.all, False))))
        queue.close()
    gain = prices[0] - prices[1]
    if gain < -1e-9:
        raise ValueError("The model forecast charged for an optional expansion of the action set")
    return round(max(0, gain), 9)


def replay():
    files = study.files
    for name, expected in files.load(study.SEAL).items():
        if files.sha((study.ROOT / name).read_bytes()) != expected:
            raise ValueError(f"Cannot pair a modified queue artifact {name}")
    cfg = files.load(study.PROTOCOL)
    traces = files.load(study.TRACE)
    low, high = cfg["switch_releases"]
    base = files.load(study.prior.PARENT.PROTOCOL)
    parameters = cfg | {"palette": [0.02, 0.25, 0.5, 0.75, 0.98], "mode_retention": 1, "stationary_stress": 0.42}
    engine = study.prior.controller(parameters, base)
    main_rule = study.controls(cfg)["planned_queue"]
    summaries, diagnostics = {}, {}
    for profile, arms in traces.items():
        summaries[profile] = {}
        for candidate, reference in PAIRS:
            rows = [paired(a, b) for a, b in zip(arms[candidate], arms[reference], strict=True)]
            totals, groups = Counter(), defaultdict(int)
            for i, row in enumerate(rows, 1):
                effect = row["savings"]
                totals.update({k: row[k] for k in ("savings", "evidence_changes", "moved",
                                                   "extra_verified", "probes_saved", "shared_model")})
                totals["better"] += effect > 0
                totals["worse"] += effect < 0
                totals["ties"] += effect == 0
                if profile.startswith("edgar"):
                    group = row["authority"].split("/")[0]
                else:
                    group = "window" if low <= i <= high else "outside"
                groups[group] += effect
            summaries[profile][f"{candidate}/{reference}"] = dict(totals=dict(totals), by_group=dict(groups), rows=rows)
        if profile.endswith("/elastic"):
            rows = []
            for batch, realized in zip(arms["planned_queue"], summaries[profile]["planned_queue/planned_fifo"]["rows"],
                                       strict=True):
                rows.append(dict(realized, predicted=expected_savings(engine, batch, main_rule)))
            diagnostics[profile] = dict(predicted=sum(r["predicted"] for r in rows),
                                        realized=sum(r["savings"] for r in rows),
                                        projected_benefits=sum(r["predicted"] > 1e-6 for r in rows),
                                        projected_benefits_harmed=sum(r["predicted"] > 1e-6 and r["savings"] < 0
                                                                       for r in rows),
                                        rows=rows)
    seal = str(study.SEAL.relative_to(study.ROOT))
    return dict(seal={seal: files.sha(study.SEAL.read_bytes())}, profiles=summaries,
                expected_and_realized_savings=diagnostics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    result = replay()
    if args.record:
        study.record(OUT, result)
    elif result != study.files.load(OUT):
        raise ValueError("The paired queue effects did not reproduce")
    count = sum(len(pair["rows"]) for groups in result["profiles"].values() for pair in groups.values())
    print(f"Verified {count} paired queue comparisons")
