"""Leave-release-out sensitivity for acquisition from interval-valued invoices."""

import argparse
from collections import Counter
import json

import numpy as np

import vintage_queue_bucketed_invoice_experiment as study

bench, prior, base, cohort = study.bench, study.prior, study.base, study.cohort
REPORT = bench.SUMMARY.with_name("vintage_queue_bucketed_grouped_summary.json")
TRACE = bench.TRACE.with_name("vintage_queue_bucketed_grouped_traces.json.gz")


def resolved(rows, paths, refs, fees, width):
    by_ref = {ref: prefix for prefix in rows for ref in prefix["offers"]}
    counts = Counter()
    for ref in refs:
        prefix = by_ref[ref]
        side = prefix["side"]
        low = width * (prefix["paid"] // width)
        before = [None, None]
        before[side] = (low, low + width - 1)
        after = list(before)
        after[1 - side] = paths[ref]["invoice"][1 - side]
        model = np.asarray(paths[ref]["cells"])
        a = model[prior.method.compatible(model, before)]
        b = model[prior.method.compatible(model, after)]
        old, new = a[:, 8] - a[:, 9], b[:, 8] - b[:, 9]
        counts.update(queries=1, exact_after=len(set(new)) == 1)
        for fee in fees:
            counts.update(resolved=len(set(old > fee)) > 1 and len(set(new > fee)) == 1)
    return counts


def fit(rows, actual, cfg, width):
    logs, eligible = cohort.visible(rows, actual, width)
    known = {"factual": prior.method.fit(logs)}
    summary = {}
    policies = [("entropy", "entropy", 0), ("decision", "decision", 0)]
    policies.extend((f"random{seed}", "random", seed) for seed in cfg["random_seeds"])
    for name, rule, seed in policies:
        store = cohort.Archive(cfg["audit_quote_ticks"], cfg["budget_ticks"],
                               lambda ref, side: actual[ref]["invoice"][side])
        known[name] = cohort.acquire(logs, eligible, store, cfg["decision_fees"], rule, seed)
        stats = resolved(rows, actual, store.purchases, cfg["decision_fees"], width)
        summary[name] = dict(spent=store.spent, references=store.purchases, **stats)
    return known, summary


def measure():
    if study.hashes() != bench.files.load(study.SEAL):
        raise ValueError("Bucketed acquisition differed from the registered chronology")
    cfg = bench.files.load(base.PROTOCOL)
    observed = bench.files.load(base.stream.OUT)["prefixes"]
    actual = bench.files.load(prior.PATHS)
    contracts = bench.files.load(study.control.CFG)["contracts"]
    width = 8
    models, audit = {}, {}
    results, traces = {}, {}
    observed_groups = {row["group"] for row in observed}
    evaluated = set()
    for fixture in bench.fixtures():
        group = prior.cal.workflow(fixture.scope[2], fixture.scope[3])
        evaluated.add(group)
        training_key = group if group in observed_groups else ""
        if training_key not in models:
            training = [row for row in observed if row["group"] != group]
            models[training_key], audit[training_key] = fit(training, actual, cfg, width)
        exposed = {}
        for condition in ("middle", "price", "joint"):
            for tariff in fixture.fees:
                key = f"{fixture.index}/{condition}/{tariff}"
                rows = traces.setdefault(key, {})
                for name, theta in models[training_key].items():
                    session = fixture.session(contracts[condition], tariff, (key, name))
                    bench.play(session, lambda obs: prior.method.choose(session, obs, theta, "likelihood"))
                    row = fixture.grade(session, tariff, exposed)
                    rows[name] = dict(net=row["net"], paid=row["paid"], claim=row["claim"])
                    results.setdefault(condition, {}).setdefault(name, Counter()).update(rows=1, **row)
        if (fixture.index + 1) % 50 == 0:
            print(f"Grouped audited replay {fixture.index + 1}", flush=True)
    estimates = {}
    for group, agents in audit.items():
        for name, summary in agents.items():
            estimates.setdefault(name, Counter()).update(fits=1, spent=summary["spent"], resolved=summary["resolved"],
                                                          exact_after=summary["exact_after"], queries=summary["queries"])
    return dict(results=results, audit=estimates, group_width=width, release_fits=len(evaluated),
                distinct_training_fits=len(models)), traces


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    report, trail = json.loads(json.dumps(measure()))
    if args.record:
        bench.record(REPORT, report)
        bench.record(TRACE, trail)
    elif (report, trail) != (bench.files.load(REPORT), bench.files.load(TRACE)):
        raise ValueError("Grouped archive acquisition did not reproduce")
    print(json.dumps(report["audit"], indent=2))
