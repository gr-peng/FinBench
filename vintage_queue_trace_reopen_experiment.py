"""Select which receipts to reopen after a feature-contract refinement."""

import argparse
from collections import Counter
from dataclasses import dataclass
import json
from math import exp

import numpy as np

import vintage_queue_trace_capsule_experiment as baseline

capsule, study, bench = baseline.capsule, baseline.study, baseline.bench
BASE, FINE, KEY = baseline.BASE, baseline.POSITIONAL, baseline.FIXTURE_KEY
REPORT = bench.SUMMARY.with_name("vintage_queue_trace_reopen_summary.json")
TRACE = bench.TRACE.with_name("vintage_queue_trace_reopen_traces.json.gz")
SEAL = bench.TRACE.with_name("vintage_queue_trace_reopen_sha256.json")
BUDGETS = (4, 16, 32)


def hashes():
    paths = (baseline.SEAL, bench.ROOT / "vintage_queue_trace_reopen_experiment.py", REPORT, TRACE)
    return {str(path.relative_to(bench.ROOT)): bench.files.sha(path.read_bytes()) for path in paths}


@dataclass(frozen=True)
class Pending:
    receipt: capsule.Receipt
    public_before: Counter

    @property
    def event(self):
        return self.receipt.event

    @property
    def id(self):
        return self.event.stream, self.event.turn


def interval(item, theta):
    """Exact bounds on the position gradient at the old fit and zero new weight."""
    old = item.receipt
    weights = {feature: exp(float(theta @ feature)) for feature in old.before}
    z_prior = sum(weights[feature] * count for feature, count in old.before.items())
    z_seen = sum(weights[feature] * count for feature, count in old.after.items())
    prior, lower, upper = 0., 0., 0.
    for feature, weight in weights.items():
        available = item.public_before[(*feature, 1)]
        observed = old.after[feature]
        prior += weight * available
        lower += weight * max(0, observed - (old.before[feature] - available))
        upper += weight * min(available, observed)
    return prior / z_prior - upper / z_seen, prior / z_prior - lower / z_seen


def collect(cfg, plans, original, chain, tariffs, width=8):
    template = bench.files.load(bench.PROTOCOL)["conditions"]["train"]
    for plan in plans:
        with study.open_fixture(plan, original, chain, tariffs) as fixture:
            group = study.prior.cal.workflow(fixture.scope[2], fixture.scope[3])
            for j, tariff in enumerate(tariffs):
                fees = dict(template, fee=cfg["current_quotes"][j])
                session = fixture.session(fees, tariff, (plan[0], tariff, "trace", width))
                yield from baseline.collect(session, f"{plan[0]}/{tariff}/{width}", group, width)


def admit_training(rows):
    registry, recovered, pending = {}, {}, {}
    coarse_ledger = capsule.Ledger(KEY)
    for fine in rows:
        old = capsule.migrate(fine, BASE)
        coarse = coarse_ledger.admit(capsule.issue(KEY, old), old.event, BASE)
        exact, witness = capsule.refine(coarse, FINE, fine.before)
        item = Pending(coarse, fine.before)
        if witness is None:
            recovered[item.id] = exact
        else:
            registry[item.id] = capsule.issue(KEY, fine)
            pending[item.id] = item
    return registry, recovered, pending


def read_fit(order, recovered, pending, archive):
    ledger = capsule.Ledger(KEY)
    selected = recovered.copy()
    for identifier in order:
        expected = pending[identifier]
        fine = ledger.admit(archive[identifier], expected.event, FINE)
        if (capsule.prior_snapshot(FINE, fine.before) != expected.event.public_support
                or capsule.migrate(fine, BASE) != expected.receipt):
            raise ValueError("Reopened receipt contradicts admitted evidence")
        selected[identifier] = fine
    return baseline.positional_fit([selected[key] for key in sorted(selected)])


def run(cfg, early, later, original, chain, tariffs):
    previous = bench.files.load(baseline.REPORT)
    theta = np.asarray(previous["fits"]["8"]["coarse"])
    rows = list(collect(cfg, early, original, chain, tariffs))
    archive, recovered, pending = admit_training(rows)
    group_sizes = Counter(r.event.group for r in rows if r.before != r.after)
    bands = {key: interval(item, theta) for key, item in pending.items()}
    uncertainty = sorted(pending, key=lambda k: (-(bands[k][1] - bands[k][0]) / group_sizes[pending[k].event.group], k))
    random = sorted(pending, key=lambda k: capsule.commitment(["registered-permutation", k]))
    fits, queries = {}, {}
    routes = {"zero": [], "all_ambiguous": uncertainty}
    for name, rank in (("gradient_width", uncertainty), ("fixed_shuffle", random)):
        routes.update({f"{name}/{n}": rank[:n] for n in BUDGETS})
    for name, route in routes.items():
        fits[name] = read_fit(route, recovered, pending, archive)
        queries[name] = dict(reopened=len(route), spent_ticks=len(route),
                             interval_width_removed=sum((bands[k][1] - bands[k][0]) /
                                                        group_sizes[pending[k].event.group] for k in route))
    if not np.allclose(fits["all_ambiguous"], previous["fits"]["8"]["positional"], rtol=0, atol=1e-12):
        raise ValueError("Reopening ambiguity did not recover the full information fit")

    traces, totals = {}, {}
    source_actions = bench.files.load(baseline.TRACE)["deployment"]
    contracts = bench.files.load(study.control.CFG)["contracts"]
    for plan in later:
        with study.open_fixture(plan, original, chain, tariffs) as fixture:
            exposed = {}
            for regime in cfg["deployment_contracts"]:
                contract = contracts[regime]
                aggregate = totals.setdefault(regime, {})
                for tariff in tariffs:
                    key = f"{fixture.index}/{regime}/{tariff}"
                    reference = source_actions[key]["8/positional"]
                    outputs = traces.setdefault(key, {})
                    for name, fit in fits.items():
                        session = fixture.session(contract, tariff, key)
                        history = bench.play(session, lambda obs: baseline.select_positional(session, obs, fit))
                        score = fixture.grade(session, tariff, exposed)
                        path = capsule.commitment(history)
                        path_change = path != reference["path"]
                        if name == "all_ambiguous" and path_change:
                            raise ValueError("Reopening all ambiguity changed a held-out policy trace")
                        aggregate.setdefault(name, Counter()).update(rows=1, **score, path_changes=path_change)
                        outputs[name] = dict(net=score["net"], claim=score["claim"], path_change=path_change)
    return dict(candidates=len(pending), exact_without_read=len(recovered), queries=queries, deployment=totals,
                fitted_position={key: fit[-1] for key, fit in fits.items()}), dict(
                    deployment=traces, routes=routes)


def measure():
    if baseline.hashes() != bench.files.load(baseline.SEAL):
        raise ValueError("The capsule benchmark changed")
    cfg = bench.files.load(study.PROTOCOL)
    original, chain, tariffs, plans = study.catalogue()
    boundary = tuple(bench.files.load(study.ancestor.REPORT)["boundary"])
    early = [p for p in plans if study.control.period(p[1][2]) < boundary]
    later = [p for p in plans if study.control.period(p[1][2]) >= boundary]
    return run(cfg, early, later, original, chain, tariffs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    if not args.record and hashes() != bench.files.load(SEAL):
        raise ValueError("The targeted evidence replay registration changed")
    result, traces = json.loads(json.dumps(measure()))
    if args.record:
        bench.record(REPORT, result)
        bench.record(TRACE, traces)
        bench.record(SEAL, hashes())
    elif (result, traces) != (bench.files.load(REPORT), bench.files.load(TRACE)):
        raise ValueError("Targeted evidence replay did not reproduce")
    print(json.dumps(result["queries"], indent=2))
