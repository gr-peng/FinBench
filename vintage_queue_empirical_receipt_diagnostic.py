"""Measure attainable receipt value and calibration from the same chronological canaries."""

import argparse
from collections import Counter, deque
from dataclasses import replace
from itertools import groupby
from math import isfinite
from random import Random

import vintage_queue_empirical_receipt_experiment as study

OUT = study.SUMMARY.with_name("vintage_queue_empirical_receipt_matched.json")


def visible_stamp(factual, site):
    i, position = site
    task = next(row for row in factual["tasks"] if row["index"] == i)
    if not task["slot"]["exports"]:
        return None
    for line in task["result"]["history"]:
        if line["i"] == position:
            return study.transport.contrast.sim.observation(line["observed"], "stamp")
    return None


def reward(before, offer, report, cutoff, interval):
    _, _, updated = next(row for row in offer.reports if row[0] == report)
    after = study.gate.action(updated, cutoff)
    return after, study.learn.reward_bounds(before, after, interval, offer.fee)


def cases(receiver, baseline):
    rows, previous = [], []
    for i, row in enumerate(baseline):
        threshold = row["cutoff"]
        if not isinstance(threshold, (float, int)) or not isfinite(threshold):
            continue
        base_action = row["default"]
        score, forecasts = receiver.hypothetical(i)
        options, known, actual = {}, {}, {}
        for name, (site, replies, fee) in zip(("side", "direct"), forecasts, strict=True):
            option = study.learn.offer(site, replies, fee, threshold, score)
            if option.switch_probability <= 1e-9:
                continue
            options[name] = option
            report = receiver.buy(i, site)
            after, limits = reward(base_action, option, report, threshold, row["audit"]["bounds"])
            actual[name] = (row["truth"] * (int(after == "reorder") - int(base_action == "reorder")) - fee, limits)
            if site is not None:
                ordinary = visible_stamp(receiver.run(i, base_action), site)
                if ordinary is not None:
                    if ordinary != report:
                        raise ValueError("The paid ordinary receipt contradicts the archive comparison")
                    _, known[name] = reward(base_action, option, ordinary, threshold, row["audit"]["bounds"])
        if options:
            rows.append((row["day"], base_action, options, known, actual))
            previous.append(row["authority"])
    return rows, previous


def observe(records, cfg, seed):
    rng = Random(seed)
    base_model, reused_model = (deque(maxlen=cfg["window"]) for _ in range(2))
    public_reads = deque(maxlen=cfg["window"])
    stats = Counter()
    options = ("model", "no_read", "augmented", "reuse_augmented")
    payoffs = Counter({m: 0 for m in options})
    for _, same_day in groupby(records, key=lambda row: row[0]):
        reports = []
        for _, before, forecasts, passive, actual in same_day:
            stats["opportunities"] += 1
            learned = {}
            for name, offer in forecasts.items():
                history = [limits for arm, mode, limits in public_reads if (arm, mode) == (name, before)]
                replacement = sum(sum(pair) / 2 for pair in history) / len(history) if history else offer.model
                learned[name] = replace(offer, model=replacement)
                stats["past_passive_estimates"] += bool(history)
            planned, _, _ = study.learn.choose(forecasts, before, base_model, "model", cfg["min_selected"])
            aug, _, _ = study.learn.choose(forecasts, before, base_model, "augmented", cfg["min_selected"])
            reuse, _, _ = study.learn.choose(learned, before, reused_model, "augmented", cfg["min_selected"])
            for method, a in (("model", planned), ("augmented", aug), ("reuse_augmented", reuse)):
                payoffs[method] += actual[a][0] if a != "none" else 0
            weights = study.learn.propensities(forecasts, planned, cfg["explore"])
            arm = study.learn.assign(weights, rng.random())
            outcome, limits = actual[arm] if arm != "none" else (0, (0, 0))
            stats["paid_canaries"] += arm != "none"
            stats["canary_net_result"] += outcome
            stats["free_target_labels"] += bool(passive)
            reports.append((
                study.learn.Observation(before, forecasts, weights, arm, limits),
                study.learn.Observation(before, learned, weights, arm, limits),
                before, passive,
            ))
        for main, reuse, before, passive in reports:
            base_model.append(main)
            reused_model.append(reuse)
            for option, limit in passive.items():
                public_reads.append((option, before, limit))
    return dict(net=payoffs, logs=stats)


def run():
    for path, expected in study.files.load(study.SEAL).items():
        if study.files.sha((study.ROOT / path).read_bytes()) != expected:
            raise ValueError(f"Matched opportunity input has changed: {path}")
    cfg = study.files.load(study.PROTOCOL)
    pconf, cconf, qconf, _, base = study.configs()
    qconf |= {"seed": cfg["seed"]}
    versions = study.files.load(study.queue_study.prior.PARENT.parent.prior.prior.PROTOCOL)["receiver_vintages"]
    assets = study.files.load(study.MANIFEST)["assets"]
    books = study.archive.editions(assets, versions)
    samples = {k: tuple(study.queue_study.archived_batches(qconf, base, books, versions, k))
               for k in qconf["macro_profiles"]}
    samples["edgar"] = tuple(sorted(study.queue_study.sec_batches(qconf, base), key=lambda b: b.authority.split("/")[1]))
    traces = study.files.load(study.TRACE)
    results = {}
    for tag, policies in traces.items():
        dataset, layout = tag.split("/")
        batches = samples[dataset]
        origins = tuple(b.authority.split("/")[0] if dataset == "edgar" else "macro" for b in batches)
        settings = qconf["layouts"]["elastic"] if layout == "late" else pconf["early_layout"]
        receiver = study.Receiver(pconf, cconf, qconf, base, settings, batches, origins)
        source, ids = cases(receiver, policies["no_receipt"])
        ceiling = Counter()
        for _, _, forecasts, visible, actual in source:
            ceiling["eligible"] += 1
            ceiling["side_eligible"] += "side" in forecasts
            ceiling["direct_eligible"] += "direct" in forecasts
            ceiling["visible_target"] += bool(visible)
            best = max(x[0] for x in actual.values())
            ceiling["beneficial"] += best > 0
            ceiling["oracle"] += max(0, best)
            ceiling["logical_witnesses"] += sum(v[1][0] == v[1][1] for v in actual.values())
        results[tag] = dict(opportunity=ceiling, archives=ids, seeds={
            str(k): observe(source, cfg, cfg["seed"] + k) for k in (0, 19, 293, 1801, 9527)
        })
    return dict(source=study.files.sha(study.SEAL.read_bytes()), profiles=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    result = run()
    if args.record:
        study.record(OUT, result)
    elif result != study.files.load(OUT):
        raise ValueError("Matched empirical receipt comparisons do not reproduce")
    print(f"Verified {sum(r['opportunity']['eligible'] for r in result['profiles'].values())} archived receipt opportunities")
