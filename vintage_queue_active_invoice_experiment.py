"""Compare archive purchasing rules on held-out financial release periods."""

import argparse
from collections import Counter
import json

import numpy as np

import vintage_queue_active_invoice as active
import vintage_queue_censored_invoice_stream as stream
import vintage_queue_interactive_calibration_experiment as control

bench, prior, method = stream.bench, stream.prior, stream.method
NAME = "vintage_queue_active_invoice"
PROTOCOL = bench.PROTOCOL.with_name(f"{NAME}_protocol.json")
REPORT = bench.SUMMARY.with_name(f"{NAME}_summary.json")
TRACE = bench.TRACE.with_name(f"{NAME}_traces.json.gz")
SEAL = bench.SEAL.with_name(f"{NAME}_sha256.json")


def fit_policies(cfg, archive, train):
    factual, candidates = active.visible(train, archive)
    estimators, ledgers = {"prior": np.zeros(8), "factual": method.fit(factual)}, {}
    estimators["paired_reference"] = method.fit(
        [dict(row, invoice=archive[row["ref"]]["invoice"]) for row in factual])
    orders = [(f"random{seed}", "random", seed) for seed in cfg["random_seeds"]]
    orders += [("entropy", "entropy", 0), ("decision", "decision", 0)]
    for name, objective, seed in orders:
        ledger = active.Ledger(cfg["audit_quote_ticks"], cfg["budget_ticks"], lambda ref: archive[ref]["invoice"])
        estimators[name] = active.acquire(factual, candidates, ledger, cfg["decision_fees"], objective, seed)
        ledgers[name] = dict(paid_ticks=ledger.spent, references=ledger.purchases)
    return estimators, ledgers, len(candidates)


def predict_scores(records, estimators):
    output = {}
    for row in records:
        table = output.setdefault(row["contract"], {})
        for model, theta in estimators.items():
            value = method.estimate(row["cells"], theta)
            acquire = value > row["fee"] + prior.cal.bp.joint.EPS
            table.setdefault(model, Counter()).update(rows=1, absolute_ticks=abs(value - row["gross"]), buy=acquire,
                                                       paid_gain=row["next_gain"] if acquire else 0.)
    return output


def replay(cfg):
    if control.hashes() != bench.files.load(control.SEAL):
        raise ValueError("The registered complete-label controller changed")
    traces = bench.files.load(stream.OUT)
    if traces["source"] != bench.files.sha(prior.PATHS.read_bytes()):
        raise ValueError("Observed invoices are not paired to this archive")
    archive = bench.files.load(prior.PATHS)
    observed = traces["prefixes"]
    periods = sorted({control.period(row["release"]) for row in observed})
    boundary = periods[-cfg["test_release_periods"]]
    train = [row for row in observed if control.period(row["release"]) < boundary]
    estimators, audit, candidates = fit_policies(cfg, archive, train)
    initial = bench.files.load(control.CFG)["contracts"]
    regimes = {name: initial[name] for name in cfg["contracts"]}
    heldout = [row for row in archive if control.period(row["release"]) >= boundary]
    results, cases, groups = {}, {}, set()
    for fixture in bench.fixtures():
        if control.period(fixture.scope[2]) < boundary:
            continue
        groups.add(prior.cal.workflow(fixture.scope[2], fixture.scope[3]))
        exposed = {}
        for name, contract in regimes.items():
            for tariff in fixture.fees:
                key = f"{fixture.index}/{name}/{tariff}"
                record = {}
                for policy, theta in estimators.items():
                    session = fixture.session(contract, tariff, (key, policy))
                    bench.play(session, lambda obs: method.choose(session, obs, theta, "likelihood"))
                    score = fixture.grade(session, tariff, exposed)
                    record[policy] = {field: score[field] for field in ("net", "paid", "claim", "gross")}
                    results.setdefault(name, {}).setdefault(policy, Counter()).update(rows=1, **score)
                cases[key] = record
    for regime in results.values():
        for name, counts in regime.items():
            counts["net_after_training_audit"] = counts["net"] - audit.get(name, {}).get("paid_ticks", 0) / 16
    summary = dict(boundary=boundary, training_prefixes=len(train), training_groups=len({r["group"] for r in train}),
                   evaluation_groups=len(groups), candidates=candidates, audits=audit,
                   support=active.identify(observed, archive, cfg["decision_fees"]),
                   recorded=traces["counts"], logged=predict_scores(heldout, estimators), results=results,
                   fits={name: matrix.tolist() for name, matrix in estimators.items()})
    return summary, cases


def hashes():
    paths = (PROTOCOL, bench.SEAL, control.SEAL, stream.OUT, prior.PATHS,
             *(bench.ROOT / name for name in (
                 f"{NAME}.py", f"{NAME}_experiment.py", "vintage_queue_censored_invoice_stream.py",
                 "vintage_queue_interactive_path_likelihood.py")), REPORT, TRACE)
    return {str(path.relative_to(bench.ROOT)): bench.files.sha(path.read_bytes()) for path in paths}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    if not args.record and hashes() != bench.files.load(SEAL):
        raise ValueError("Counterfactual acquisition registration changed")
    report, trace = json.loads(json.dumps(replay(bench.files.load(PROTOCOL))))
    if args.record:
        bench.record(REPORT, report)
        bench.record(TRACE, trace)
        bench.record(SEAL, hashes())
    elif (report, trace) != (bench.files.load(REPORT), bench.files.load(TRACE)):
        raise ValueError("Active invoice comparison did not reproduce")
    print(json.dumps(report, indent=2))
