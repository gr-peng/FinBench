"""Stress-test active complement acquisition when the ordinary invoice is bucketed."""

import argparse
from collections import Counter
import json

import vintage_queue_active_invoice_experiment as base
import vintage_queue_bucketed_invoice as cohort

bench, prior, control = base.bench, base.prior, base.control
REPORT = bench.SUMMARY.with_name("vintage_queue_bucketed_invoice_summary.json")
TRACE = bench.TRACE.with_name("vintage_queue_bucketed_invoice_traces.json.gz")
SEAL = bench.TRACE.with_name("vintage_queue_bucketed_invoice_sha256.json")


def hashes():
    sources = (base.SEAL, bench.ROOT / "vintage_queue_bucketed_invoice.py",
               bench.ROOT / "vintage_queue_bucketed_invoice_experiment.py", REPORT, TRACE)
    return {str(path.relative_to(bench.ROOT)): bench.files.sha(path.read_bytes()) for path in sources}


def measure():
    if base.hashes() != bench.files.load(base.SEAL):
        raise ValueError("Exact-invoice reference changed")
    cfg = bench.files.load(base.PROTOCOL)
    actual = bench.files.load(prior.PATHS)
    observed = bench.files.load(base.stream.OUT)["prefixes"]
    boundary = tuple(bench.files.load(base.REPORT)["boundary"])
    train = [row for row in observed if control.period(row["release"]) < boundary]
    heldout = [row for row in actual if control.period(row["release"]) >= boundary]
    estimators, audits, support = {}, {}, {}
    for width in (4, 8):
        factual, options = cohort.visible(train, actual, width)
        laws = {"factual": prior.method.fit(factual)}
        policy = [("entropy", "entropy", 0), ("decision", "decision", 0)]
        policy.extend((f"random{seed}", "random", seed) for seed in cfg["random_seeds"])
        audit = {}
        for name, rule, seed in policy:
            tool = cohort.Archive(cfg["audit_quote_ticks"], cfg["budget_ticks"],
                                  lambda ref, side: actual[ref]["invoice"][side])
            laws[name] = cohort.acquire(factual, options, tool, cfg["decision_fees"], rule, seed)
            audit[name] = dict(spent=tool.spent, references=tool.purchases)
        estimators[width], audits[width] = laws, audit
        support[width] = dict(eligible_training=len(options), **cohort.census(
            observed, actual, width, cfg["decision_fees"]))

    results, traces = {}, {}
    contracts = bench.files.load(control.CFG)["contracts"]
    for fixture in bench.fixtures():
        if control.period(fixture.scope[2]) < boundary:
            continue
        exposed = {}
        for condition in cfg["contracts"]:
            for tariff in fixture.fees:
                for width, models in estimators.items():
                    key = f"{fixture.index}/{condition}/{tariff}/{width}"
                    row = traces.setdefault(key, {})
                    for name, theta in models.items():
                        session = fixture.session(contracts[condition], tariff, (key, name))
                        bench.play(session, lambda obs: prior.method.choose(session, obs, theta, "likelihood"))
                        value = fixture.grade(session, tariff, exposed)
                        results.setdefault(width, {}).setdefault(condition, {}).setdefault(name, Counter()).update(
                            rows=1, **value)
                        row[name] = dict(net=value["net"], claim=value["claim"])
    for width, outcomes in results.items():
        for condition in outcomes.values():
            for policy, counter in condition.items():
                counter["after_audit"] = counter["net"] - audits[width].get(policy, {}).get("spent", 0) / 16
    return dict(results=results, support=support, audits=audits,
                logged={width: base.predict_scores(heldout, models) for width, models in estimators.items()},
                boundary=boundary), traces


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    if not args.record and hashes() != bench.files.load(SEAL):
        raise ValueError("Bucketed invoice experiment inputs changed")
    summary, traces = json.loads(json.dumps(measure()))
    if args.record:
        bench.record(REPORT, summary)
        bench.record(TRACE, traces)
        bench.record(SEAL, hashes())
    elif (summary, traces) != (bench.files.load(REPORT), bench.files.load(TRACE)):
        raise ValueError("Bucketed price feedback did not reproduce")
    print(json.dumps(summary["support"], indent=2))
