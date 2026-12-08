"""Separate incomplete cost intervals from missing historical receipt replies."""

import argparse
from collections import Counter, deque
from itertools import groupby
from math import inf

import vintage_queue_receipt_policy_experiment as study

OUT = study.SUMMARY.with_name("vintage_queue_receipt_policy_ablation.json")
CALIBRATION = study.SUMMARY.with_name("vintage_queue_receipt_policy_report_calibration.json")
SETUPS = {
    "as_logged": (False, False),
    "exact_past_bills": (True, False),
    "all_past_replies": (False, True),
    "exact_past_bills_and_replies": (True, True),
}


def historical_examples(row, offers, exact, complete):
    bounds = (row["truth"], row["truth"]) if exact else row["label"]
    archived, _ = row["shadow"]
    output = {}
    for arm, law in offers.items():
        item = row["learning"][arm]
        report, rate = (archived[arm]["report"], 1.0) if complete else (item["report"], item["inclusion"])
        output[arm] = study.learn.Row(law, bounds, report, rate)
    return output


def ablate(receiver, records, cfg):
    histories = {
        k: {a: deque(maxlen=cfg["window"]) for a in ("side", "direct")} for k in SETUPS
    }
    totals = {name: {fee: Counter() for fee in ("priced", "free")} for name in SETUPS}
    policy = study.choices()["D"]
    initialized = Counter()
    probabilities = {arm: Counter() for arm in ("side", "direct")}
    for _, group in groupby(enumerate(records), key=lambda pair: pair[1]["day"]):
        delayed = []
        for i, row in group:
            _, projections = receiver.hypothetical(i)
            offers = study.laws(projections)
            mu = row["frozen_margin"]
            if mu is None:
                mu = inf if row["default"] == "reorder" else -inf
            known, _ = row["shadow"]
            initialized["batches"] += 1
            initialized["exact_bills"] += row["label"][0] == row["label"][1]
            initialized["interval_width"] += row["label"][1] - row["label"][0]
            for arm, law in offers.items():
                seen = known[arm]["report"]
                stats = probabilities[arm]
                stats["predicted"] += law.q
                stats["observed"] += seen
                stats["squared_error"] += (seen - law.q) ** 2
            for name, memory in histories.items():
                for tier, active in (("priced", policy), ("free", study.controls()["learn_zero_price"])):
                    chosen, values = study.plan(mu, offers, memory, cfg, active)
                    observations = totals[name][tier]
                    observations["reads"] += chosen is not None
                    if chosen is not None:
                        after = values[chosen].actions[known[chosen]["report"]]
                        before = row["default"] == "reorder"
                        gain = row["truth"] * (after - before)
                        observations["switched"] += after != before
                        observations["gross"] += gain
                        observations["net"] += gain - (0 if active.free_before else offers[chosen].fee)
            delayed.append((row, offers))
        for row, offers in delayed:
            for name, factors in SETUPS.items():
                for arm, example in historical_examples(row, offers, *factors).items():
                    histories[name][arm].append(example)
    return dict(metrics=initialized, alternatives=totals), probabilities


def run():
    for path, digest in study.files.load(study.SEAL).items():
        if study.files.sha((study.ROOT / path).read_bytes()) != digest:
            raise ValueError(f"Matched receipt-policy input has changed: {path}")
    cfg = study.files.load(study.PROTOCOL)
    pconf, cconf, qconf, _, base = study.prior.configs()
    qconf |= {"seed": cfg["seed"]}
    releases = study.files.load(study.queue.prior.PARENT.parent.prior.prior.PROTOCOL)["receiver_vintages"]
    assets = study.files.load(study.MANIFEST)["assets"]
    books = study.archive.editions(assets, releases)
    data = {name: tuple(study.queue.archived_batches(qconf, base, books, releases, name))
            for name in qconf["macro_profiles"]}
    data["edgar"] = tuple(sorted(study.queue.sec_batches(qconf, base), key=lambda b: b.authority.split("/")[1]))
    traces = study.files.load(study.TRACE)
    panels, probabilities = {}, {}
    for name, trace in traces.items():
        source, layout = name.split("/")
        cases = data[source]
        settings = qconf["layouts"]["elastic"] if layout == "late" else pconf["early_layout"]
        origins = tuple(b.authority.split("/")[0] if source == "edgar" else "macro" for b in cases)
        receiver = study.prior.Receiver(pconf, cconf, qconf, base, settings, cases, origins)
        report, probabilities[name] = ablate(receiver, trace["physical_with_logs"], cfg)
        live = trace["learn_reuse"]
        totals = report["alternatives"]["as_logged"]["priced"]
        if totals["reads"] != sum(row["bought"] is not None for row in live):
            raise ValueError("The matched timeline must agree at the registered read price")
        panels[name] = report
    source = study.files.sha(study.SEAL.read_bytes())
    return dict(source=source, panels=panels), dict(source=source, panels=probabilities)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    result, calibration = run()
    if args.record:
        study.record(OUT, result)
        study.record(CALIBRATION, calibration)
    elif result != study.files.load(OUT) or calibration != study.files.load(CALIBRATION):
        raise ValueError("Matched receipt policy ablations did not reproduce")
    print(f"Verified {sum(v['metrics']['batches'] for v in result['panels'].values())} matched receipt histories")
