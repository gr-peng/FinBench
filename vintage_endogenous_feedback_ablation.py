"""Reprice the same probe from the same history under alternate log contracts."""

import argparse
from collections import Counter, deque
from dataclasses import replace
from statistics import median

import vintage_endogenous_feedback_experiment as experiment

OUT = experiment.SUMMARY.with_name("vintage_endogenous_feedback_matched_prices.json")


def replay():
    files = experiment.files
    for name, checksum in files.load(experiment.SEAL).items():
        if files.sha((experiment.ROOT / name).read_bytes()) != checksum:
            raise ValueError(f"Frozen feedback artifact differs: {name}")
    cfg = files.load(experiment.PROTOCOL)
    base = files.load(experiment.PARENT.PROTOCOL)
    assets = files.load(experiment.MANIFEST)["assets"]
    vintages = files.load(experiment.PARENT.parent.prior.prior.PROTOCOL)["receiver_vintages"]
    books = experiment.archive.editions(assets, vintages)
    traces = files.load(experiment.TRACE)
    engine = experiment.controller(cfg, base)
    contracts = (0, cfg["visibility"]["sparse"], cfg["visibility"]["full"])
    matrix, matched = {}, {}
    chosen = experiment.parse(files.load(experiment.FIT)["programs"]["synthetic_selection"], cfg)
    silent_twin = replace(chosen, mode="silent")
    for profile in cfg["archives"]:
        blocks = {key: tuple(experiment.archive_cases(cfg, base, books, len(vintages), profile, key))
                  for key in cfg["visibility"]}
        assert [replace(c, exported=False) for b in blocks["full"] for c in b] == [
            replace(c, exported=False) for b in blocks["sparse"] for c in b
        ]
        matched[profile] = {}
        for channel, stream in blocks.items():
            baseline = experiment.rollout(engine, cfg, stream, silent_twin, channel)
            summary = experiment.summarize(baseline)
            aware = experiment.summarize(traces[f"{profile}/{channel}"]["synthetic_selection"])
            matched[profile][channel] = dict(silent_forecast=summary, full_forecast=aware, horizon=chosen.horizon)
        tasks = [c for b in blocks["sparse"] for c in b]
        snapshots = [r for b in traces[f"{profile}/sparse"]["ordinary_planned"] for r in b]
        matrix[profile] = {}
        for horizon in (cfg["reference"]["horizon"], max(cfg["horizons"])):
            rule = experiment.sim.Rule("joint", horizon)
            previous = deque(maxlen=cfg["past_templates"])
            per_case = []
            for i, (case, row) in enumerate(zip(tasks, snapshots, strict=True)):
                previous.append(case.task)
                price_by_contract = {}
                for visibility in contracts:
                    offers, _ = engine.audit(case.probe_cache, case.probe_risk, row["after_task"], tuple(previous),
                                             rule, visibility, cfg["supplemental_cap_per_release"], i)
                    price_by_contract[str(visibility)] = {x["tool"]: [x["value"], x["net"]] for x in offers}
                per_case.append(dict(position=i, price_by_contract=price_by_contract))
            counts = Counter()
            values = {str(q): [] for q in contracts}
            for row in per_case:
                quotes = row["price_by_contract"]
                for q, quoted in quotes.items():
                    counts[f"buy/{q}"] += max(score[1] for score in quoted.values()) > 1e-9
                    values[q].append(quoted["stamp"][0])
                no_export, sparse, full = (quotes[str(q)]["stamp"][0] for q in contracts)
                counts["sparse_above_no_export"] += sparse > no_export + 1e-6
                counts["full_above_no_export"] += full > no_export + 1e-6
                counts["full_above_sparse"] += full > sparse + 1e-6
            matrix[profile][str(horizon)] = dict(cases=len(per_case), totals=dict(counts),
                                                median_stamp_value={k: median(v) for k, v in values.items()},
                                                rows=per_case)
    ref = str(experiment.SEAL.relative_to(experiment.ROOT))
    return dict(pinned={ref: files.sha(experiment.SEAL.read_bytes())}, profiles=matrix, matched_horizon=matched)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    result = replay()
    if args.record:
        experiment.record(OUT, result)
    elif result != experiment.files.load(OUT):
        raise ValueError("The matched audit prices did not reproduce")
    count = sum(s["cases"] for v in result["profiles"].values() for s in v.values())
    print(f"Verified {count} matched audit pricing cases")
