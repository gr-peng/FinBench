"""Compare factual invoice feedback to the authenticated reads already in the trace."""

import argparse
from collections import Counter
from dataclasses import replace
import json

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

import vintage_queue_execution_learning_experiment as study

bench, learning, prior, control = study.bench, study.learning, study.prior, study.control
REPORT = bench.SUMMARY.with_name("vintage_queue_trace_feedback_summary.json")
TRACE = bench.TRACE.with_name("vintage_queue_trace_feedback_traces.json.gz")
SEAL = bench.TRACE.with_name("vintage_queue_trace_feedback_sha256.json")


def hashes():
    paths = (study.SEAL, bench.ROOT / "vintage_queue_trace_feedback_experiment.py", REPORT, TRACE)
    return {str(path.relative_to(bench.ROOT)): bench.files.sha(path.read_bytes()) for path in paths}


def features(pair, job, world):
    values = [0] * 8
    field = pair.slots[job].task
    for value, risk, cached in zip(pair.worlds[job][world], field.risk, field.cached, strict=True):
        if value == learning.cal.bp.codec.MATCH:
            continue
        i = 2 * bool(risk) + bool(cached)
        values[i] += 1
        values[4 + i] += value == learning.cal.bp.codec.YES
    return tuple(values)


def subset_likelihood(examples, shrink=3.):
    """The observation identifies a subset, possibly only part of one feature cell."""
    group_sizes = Counter(group for group, before, after in examples if before != after)
    inputs = []
    for group, before, after in examples:
        if before == after:
            continue
        if not after or after - before:
            raise ValueError("Trace evidence is not a nonempty subset of its pre-execution states")
        prior_x = np.asarray(list(before))
        seen_x = np.asarray(list(after))
        inputs.append((prior_x, np.log(list(before.values())),
                       seen_x, np.log(list(after.values())), 1 / group_sizes[group]))
    if not inputs:
        return np.zeros(8)

    def log_loss(theta):
        loss = shrink * float(theta @ theta) / 2
        gradient = shrink * theta
        for before, b_mass, after, a_mass, scale in inputs:
            raw, observed = before @ theta + b_mass, after @ theta + a_mass
            z, o = logsumexp(raw), logsumexp(observed)
            loss += scale * (z - o)
            gradient += scale * (np.exp(raw - z) @ before - np.exp(observed - o) @ after)
        return loss, gradient

    fit = minimize(log_loss, np.zeros(8), jac=True, method="L-BFGS-B")
    if not fit.success:
        raise ValueError(f"Receipt trace likelihood failed: {fit.message}")
    return fit.x


def selected_states(session, shadow, option, side):
    """Enumerate the executed plan's cost on states still possible before acting."""
    _, (job, _), _ = shadow
    before = session.state.support[job]
    costs = learning.cal.world_costs(session, shadow, session.state, session._mask)
    with_claim = None
    if option is not None:
        mask = session._mask | learning.cal.bp.bits(session.compiler, option["job"], option["fields"])
        next_state = replace(session.state, paid=session.state.paid + option["fee"] / session.clock)
        with_claim = learning.cal.world_costs(session, shadow, next_state, mask)
    return job, before, (with_claim if side else costs), costs, with_claim


def collect(session, group, width, fees, capture=None):
    theta = np.zeros(8)
    builder = session.planner.pair
    samples = {name: [] for name in ("invoice", "offer_trace", "all_trace")}
    counters = Counter()
    while not session.done:
        obs = session.observe()
        default, task = learning.cal.first_paid(session, obs)
        if task is None:
            session.step(default)
            continue
        task_shape = next(a for a in obs["actions"] if a["id"] == default)
        action = learning.candidate(session, obs, task, theta)
        option = action[2] if action is not None else None
        side = int(action is not None and action[0] > 1e-9)
        job, support, charged, costs, with_claim = selected_states(session, task, option, side)
        start = session.state.paid
        if side:
            revised = session.step(option["id"])["observation"]
            selected = learning.paired.find(revised["actions"], task_shape)
            if selected is None:
                raise ValueError("Trace collection lost the selected shadow")
            session.step(selected["id"])
        else:
            session.step(default)
        observed = round((session.state.paid - start) * session.clock) - (option["fee"] if side else 0)
        low = learning.bucket(observed, width)
        possible = [w for w in support if low <= charged[w] < low + width]
        retained = set(session.state.support[job])
        witnessed = [w for w in possible if w in retained]
        log = (group, Counter(features(builder, job, w) for w in support),
               Counter(features(builder, job, w) for w in witnessed))
        if not witnessed or not retained <= set(support):
            raise ValueError("The actual bill and verified receipts have incompatible support")
        samples["all_trace"].append(log)
        counters.update(full_trace_opportunities=1, narrowed=len(witnessed) < len(possible))
        if option is not None:
            samples["offer_trace"].append(log)
            samples["invoice"].append((group, log[1], Counter(features(builder, job, w) for w in possible)))
            gross = {w: costs[w] - with_claim[w] for w in support}
            counters.update(offers=1)
            for fee in fees:
                indefinite = len({gross[w] > fee for w in support}) > 1
                counters.update(invoice_resolved=indefinite and len({gross[w] > fee for w in possible}) == 1,
                                trace_resolved=indefinite and len({gross[w] > fee for w in witnessed}) == 1)
                if capture is not None and len({gross[w] > fee for w in possible}) > 1:
                    exact = {gross[w] > fee for w in witnessed}
                    if len(exact) == 1:
                        capture(dict(group=group, price=fee, invoice=sorted({gross[w] for w in possible}),
                                     trace=sorted({gross[w] for w in witnessed})))
    return samples, counters


def measure():
    if study.hashes() != bench.files.load(study.SEAL):
        raise ValueError("The execution-learning environment changed")
    cfg = bench.files.load(study.PROTOCOL)
    original, chain, tariffs, plans = study.catalogue()
    boundary = tuple(bench.files.load(study.ancestor.REPORT)["boundary"])
    early = [p for p in plans if control.period(p[1][2]) < boundary]
    later = [p for p in plans if control.period(p[1][2]) >= boundary]
    template = bench.files.load(bench.PROTOCOL)["conditions"]["train"]
    data = {width: {key: [] for key in ("invoice", "offer_trace", "all_trace")} for width in cfg["billing_widths"]}
    tracking = {width: Counter() for width in cfg["billing_widths"]}
    for plan in early:
        with study.open_fixture(plan, original, chain, tariffs) as fixture:
            group = prior.cal.workflow(fixture.scope[2], fixture.scope[3])
            exposed = {}
            for j, tariff in enumerate(tariffs):
                fees = dict(template, fee=cfg["current_quotes"][j])
                for width, log in data.items():
                    session = fixture.session(fees, tariff, (plan[0], tariff, "trace", width))
                    observed, counts = collect(session, group, width, cfg["future_quotes"])
                    score = fixture.grade(session, tariff, exposed)
                    tracking[width].update(rows=1, net=score["net"], **counts)
                    for name, entries in observed.items():
                        log[name].extend(entries)
    fits = {width: {name: subset_likelihood(entries) for name, entries in on_width.items()}
            for width, on_width in data.items()}
    results, traces = {}, {}
    contracts = bench.files.load(control.CFG)["contracts"]
    for plan in later:
        with study.open_fixture(plan, original, chain, tariffs) as fixture:
            exposed = {}
            for cond in cfg["deployment_contracts"]:
                for tariff in tariffs:
                    key = f"{fixture.index}/{cond}/{tariff}"
                    choices = traces.setdefault(key, {})
                    for width, variants in fits.items():
                        for mode, theta in variants.items():
                            label = f"{width}/{mode}"
                            session = fixture.session(contracts[cond], tariff, (key, label))
                            bench.play(session, lambda obs: prior.method.choose(session, obs, theta, "likelihood"))
                            row = fixture.grade(session, tariff, exposed)
                            results.setdefault(cond, {}).setdefault(label, Counter()).update(rows=1, **row)
                            choices[label] = dict(net=row["net"], claim=row["claim"])
    return dict(learning=tracking, results=results,
                fits={width: {name: law.tolist() for name, law in variants.items()} for width, variants in fits.items()}), traces


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    if not args.record and hashes() != bench.files.load(SEAL):
        raise ValueError("Registered trace feedback changed")
    result, traces = json.loads(json.dumps(measure()))
    if args.record:
        bench.record(REPORT, result)
        bench.record(TRACE, traces)
        bench.record(SEAL, hashes())
    elif (result, traces) != (bench.files.load(REPORT), bench.files.load(TRACE)):
        raise ValueError("Trace feedback comparison did not reproduce")
    print(json.dumps(result["learning"], indent=2))
