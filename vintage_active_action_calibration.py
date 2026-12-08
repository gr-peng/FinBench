"""Fit receipt priors from masked histories and evaluate them on later archive vintages."""

import argparse
from collections import Counter
from functools import partial
from math import log, prod

import vintage_active_action_evidence_experiment as study


sim = study.sim
SUMMARY = study.SUMMARY.with_name("vintage_active_action_calibration_diagnostic.json")
POOLED = study.SUMMARY.with_name("vintage_active_action_calibration_pooled_diagnostic.json")
TRAIN_RELEASES = 8
PSEUDOCOUNT = 8
ITERATIONS = 24


def endpoint(planner, world, budget, strategy):
    trace = sim.execute(planner, world, budget, strategy)["history"]
    state = [sim.UNKNOWN] * len(world)
    for item in trace:
        state[item["i"]] = item["observed"]
    return tuple(state)


def probability(seen, likelihood):
    if seen == sim.UNKNOWN:
        return 1.0
    if seen == sim.STALE:
        return likelihood[sim.NO] + likelihood[sim.YES]
    return likelihood[seen]


def fit(histories, seed_events, epochs=ITERATIONS):
    events = seed_events
    for _ in range(epochs):
        event_mass = [0.0] * len(events)
        hits = [Counter() for _ in events]
        observed = [Counter() for _ in events]
        flips = [0.0] * len(events)
        changes = [0.0] * len(events)
        for cached, risks, state in histories:
            parts = [sim.likelihoods(cached, risks, event) for event in events]
            weights = [event["weight"] * prod(probability(seen, row) for seen, row in zip(state, part, strict=True))
                       for event, part in zip(events, parts, strict=True)]
            normalizer = sum(weights)
            for i, w in enumerate(weights):
                responsibility = w / normalizer
                event_mass[i] += responsibility
                for cache, level, seen in zip(cached, risks, state, strict=True):
                    if seen == sim.UNKNOWN:
                        continue
                    observed[i][level] += responsibility
                    if seen == sim.MATCH:
                        hits[i][level] += responsibility
                    if seen in (sim.NO, sim.YES):
                        changes[i] += responsibility
                        flips[i] += responsibility * (sim.vote(seen, cache) != cache)
        events = [
            {"weight": (event_mass[i] + PSEUDOCOUNT * anchor["weight"]) / (len(histories) + PSEUDOCOUNT),
             "match": [(hits[i][level] + PSEUDOCOUNT * base) / (observed[i][level] + PSEUDOCOUNT)
                       for level, base in enumerate(anchor["match"])],
             "flip": (flips[i] + PSEUDOCOUNT * anchor["flip"]) / (changes[i] + PSEUDOCOUNT)}
            for i, anchor in enumerate(seed_events)
        ]
    return events


def observed_histories(cfg, result):
    prior = cfg["common_events"]
    logs = {profile: {"masked": [], "all": []} for profile in cfg["profiles"]}
    published = sim.parse(result["policies"]["deepseek_repaired"])
    for key, cases in result["detail"].items():
        width, gate, profile, budget, _ = key.split("/")
        if gate != "majority" or int(budget) != max(cfg["budgets"][width]):
            continue
        for cell in cases[:TRAIN_RELEASES]:
            cached, world = tuple(cell["cached"]), tuple(cell["world"])
            risks = tuple(row["risk"] for row in cell["receipts"])
            plan = sim.Planner(cached, risks, study.threshold(gate, int(width)), cfg["fees"], prior, correlated=True)
            evidence = endpoint(plan, world, int(budget), partial(plan.typed, rule=published))
            logs[profile]["masked"].append((cached, risks, evidence))
            logs[profile]["all"].append((cached, risks, world))
    return logs


def replay(*, pooled=False):
    cfg = study.files.load(study.PROTOCOL)
    published = study.files.load(study.SUMMARY)
    logs = observed_histories(cfg, published)
    declared = cfg["common_events"]
    if pooled:
        estimates = {"pooled": fit([row for parts in logs.values() for row in parts["masked"]], declared)}
    else:
        estimates = {p: {kind: fit(history, declared) for kind, history in parts.items()} for p, parts in logs.items()}
    metrics, cache = {}, {}
    for key, cases in published["detail"].items():
        w, gate, profile, cap, _ = key.split("/")
        width, budget = int(w), int(cap)
        count = study.threshold(gate, width)
        arms = {"declared_shared": (declared, True), "declared_flat": (declared, False)}
        if pooled:
            arms["pooled_shared"] = estimates["pooled"], True
        else:
            arms.update(masked_shared=(estimates[profile]["masked"], True), masked_flat=(estimates[profile]["masked"], False),
                        full_shared=(estimates[profile]["all"], True))
        for row in cases[TRAIN_RELEASES:]:
            cached, world = tuple(row["cached"]), tuple(row["world"])
            risk = tuple(f["risk"] for f in row["receipts"])
            for label, (events, shared) in arms.items():
                token = (None if pooled else profile), label, cached, risk, count
                if token not in cache:
                    cache[token] = sim.Planner(cached, risk, count, cfg["fees"], events, correlated=shared)
                plan = cache[token]
                result = sim.execute(plan, world, budget, plan.exact)
                group = metrics.setdefault(key, {}).setdefault(label, Counter())
                group.update(jobs=1, verified=result["verified"], fees=result["fees"], objective=result["objective"],
                             negative_log_probability=-log(plan.prior[world]))
    binding = {p.name: study.files.sha(p.read_bytes()) for p in (study.SEAL, study.SUMMARY)}
    study.record(POOLED if pooled else SUMMARY,
                 dict(binding=binding, train_vintages=TRAIN_RELEASES, estimators=estimates, grouped=metrics,
                      logged_jobs={p: len(log["masked"]) for p, log in logs.items()}))
    print(f"Calibrated from {sum(len(log['masked']) for log in logs.values())} partially observed jobs", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pooled", action="store_true", help="Use one calibration without environment labels")
    replay(pooled=parser.parse_args().pooled)
