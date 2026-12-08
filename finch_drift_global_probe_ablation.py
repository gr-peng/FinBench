"""Isolate the exposure accounting improvement with identical point-probe access."""

import argparse
from collections import Counter
from itertools import product
import json

import finch_drift_renewal_experiment as experiment

e = experiment.engine
REPORT = experiment.history.RESULTS / "finch_drift_global_probe_ablation.json"


def replay(source, cap):
    ledger = e.Ledger(source.identity, source.open(), source.signatures)
    debt = 0
    active, spell_errors, maximum = None, 0, 0
    stats = Counter()

    def read(view, action, probe=None):
        nonlocal debt
        ticket = source.request(view, action, probe)
        _, _, known, _ = ledger.check(ticket)
        if len(ledger.state.compatible) == 1:
            debt = 0
        return known

    for i, family_group in enumerate(source.demands):
        ledger.start(i)
        if active != source.actual[i]:
            active, spell_errors = source.actual[i], 0
        preview = ledger.state.predicted(family_group)
        while preview is not None:
            exposures = ledger.state.increments(family_group, preview)
            at_risk = tuple(w for w, n in exposures.items() if debt + n > cap)
            if not at_risk:
                break
            probe = e.distinguishing_points(ledger.state, at_risk, source.point, source.bundle)
            if not probe:
                preview = None
                break
            read(i, "point", probe[0])
            preview = ledger.state.predicted(family_group)
        if preview is None:
            delivered = read(i, "bundle")
        else:
            debt += max(exposures.values(), default=0)
            delivered = ledger.reuse(family_group)
        true = source.corpus[active][i]
        misses = sum(delivered[f] != true[f] for f in family_group)
        stats.update(queries=len(family_group), wrong=misses)
        spell_errors += misses
        maximum = max(maximum, spell_errors)
    if maximum > cap:
        raise ValueError("Coarse budget overrun")
    return dict(stats, **source.meter, worst_spell=maximum)


def measure():
    if experiment.history.study.load(experiment.SEAL) != experiment.hashes():
        raise ValueError("The registered drift benchmark changed")
    config, _, signatures, corpus = experiment.facts()
    original = experiment.history.study.load(experiment.REPORT)["conditions"]
    horizon, cap = config["workbook_views"], 2
    table = {}
    loads = config["workloads"].items()
    schedules = config["schedules"].items()
    for (name, demand), (shift, events), price, addon in product(loads, schedules, config["prices"]["bundle"],
                                                                   config["prices"]["attachment"]):
        key = f"{name}/{shift}/{price}/{addon}"
        workload = experiment.group(demand, horizon)
        active = experiment.expand(events, horizon)
        aggregate, maximum = Counter(), 0
        for case, grid in corpus.items():
            simulator = e.Provider(f"{case}/{key}", signatures, workload, active, grid,
                                   price, config["prices"]["point"], addon)
            found = replay(simulator, cap)
            maximum = max(maximum, found.pop("worst_spell"))
            aggregate.update(found)
        directed = original[key]["directional/2"]
        table[key] = dict(global_with_points=dict(aggregate, worst_spell=maximum),
                          directional={k: directed[k] for k in ("ticks", "wrong", "worst_spell")})
    total = {label: {metric: sum(stat[label][metric] for stat in table.values()) for metric in ("ticks", "wrong")}
             for label in ("global_with_points", "directional")}
    return dict(cap=cap, gates=table, totals=total)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    data = measure()
    if args.record:
        experiment.study.save(REPORT, data)
    elif experiment.history.study.load(REPORT) != data:
        raise ValueError("The same-probe global budget ablation changed")
    print(json.dumps(data["totals"], indent=2))
