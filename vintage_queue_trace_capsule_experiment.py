"""Replay attested learning receipts before and after a feature-contract change."""

import argparse
from collections import Counter
from dataclasses import asdict
from gzip import compress
import json

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

import vintage_queue_trace_capsule as capsule
import vintage_queue_trace_feedback_experiment as feedback

study, bench, prior, learning = feedback.study, feedback.bench, feedback.prior, feedback.learning
BASE, REORDERED, POSITIONAL = capsule.CONTRACTS
REPORT = bench.SUMMARY.with_name("vintage_queue_trace_capsule_summary.json")
TRACE = bench.TRACE.with_name("vintage_queue_trace_capsule_traces.json.gz")
SEAL = bench.TRACE.with_name("vintage_queue_trace_capsule_sha256.json")
FIXTURE_KEY = b"financial-harness-deterministic-replay-capsules"


def hashes():
    paths = (feedback.SEAL, bench.ROOT / "vintage_queue_trace_capsule.py",
             bench.ROOT / "vintage_queue_trace_capsule_experiment.py", REPORT, TRACE)
    return {str(path.relative_to(bench.ROOT)): bench.files.sha(path.read_bytes()) for path in paths}


def vector(pair, job, world):
    positive = pair.worlds[job][world][0] == learning.cal.bp.codec.YES
    return (*feedback.features(pair, job, world), int(positive))


def collect(session, stream, group, width):
    """Capture coarse and fine views of the same previously authorized actions."""
    pair = session.planner.pair
    theta = np.zeros(8)
    while not session.done:
        obs = session.observe()
        default, task = learning.cal.first_paid(session, obs)
        if task is None:
            session.step(default)
            continue
        task_shape = next(a for a in obs["actions"] if a["id"] == default)
        action = learning.candidate(session, obs, task, theta)
        option = action[2] if action is not None else None
        take = action is not None and action[0] > 1e-9
        job, support, charged, _, _ = feedback.selected_states(session, task, option, take)
        start = session.state.paid
        event_receipts = []
        selected = task_shape
        if take:
            reply = session.step(option["id"])
            event_receipts.extend(reply["receipt"])
            selected = learning.paired.find(reply["observation"]["actions"], task_shape)
            if selected is None:
                raise ValueError("Trace collection lost the selected shadow")
        event_receipts.extend(session.step(selected["id"])["receipt"])
        observed = round((session.state.paid - start) * session.clock) - (option["fee"] if take else 0)
        low = learning.bucket(observed, width)
        retained = set(session.state.support[job])
        if not retained <= set(support):
            raise ValueError("Execution expanded the pre-action support")
        before, after = Counter(), Counter()
        for world in support:
            feature = vector(pair, job, world)
            before[feature] += 1
            if low <= charged[world] < low + width and world in retained:
                after[feature] += 1
        source = capsule.commitment([selected["id"], observed, event_receipts])
        event = capsule.Event(stream, obs["revision"], group, source, capsule.prior_snapshot(POSITIONAL, before))
        yield capsule.Receipt(event, POSITIONAL, before, after)


def positional_fit(examples):
    """The same conditional likelihood under the augmented feature contract."""
    sizes = Counter(a.event.group for a in examples if a.before != a.after)
    inputs = [(np.asarray(list(a.before)), np.log(list(a.before.values())),
               np.asarray(list(a.after)), np.log(list(a.after.values())), 1 / sizes[a.event.group])
              for a in examples if a.before != a.after]

    def objective(theta):
        loss = 3. * float(theta @ theta) / 2
        gradient = 3. * theta
        for before, b_mass, after, a_mass, scale in inputs:
            raw, observed = before @ theta + b_mass, after @ theta + a_mass
            z, o = logsumexp(raw), logsumexp(observed)
            loss += scale * (z - o)
            gradient += scale * (np.exp(raw - z) @ before - np.exp(observed - o) @ after)
        return loss, gradient

    fit = minimize(objective, np.zeros(len(capsule.CONTRACTS[POSITIONAL])), jac=True, method="L-BFGS-B")
    if not fit.success:
        raise ValueError(f"Positional likelihood fitting failed: {fit.message}")
    return fit.x


def select_positional(session, public, theta):
    fallback, task = learning.cal.first_paid(session, public)
    if task is None:
        return fallback
    before = learning.cal.world_costs(session, task, session.state, session._mask)
    _, (job, _), _ = task
    pair = session.planner.pair
    choices = []
    for offer in public["actions"]:
        if offer["kind"] != "claim" or not offer["new_proof"]:
            continue
        _, support, _, costs, with_claim = feedback.selected_states(session, task, offer, True)
        if offer["mean_after"] is None or costs is None or with_claim is None or before is None:
            continue
        log_mass = np.asarray([vector(pair, job, world) for world in support]) @ theta
        probability = np.exp(log_mass - logsumexp(log_mass))
        value = float(probability @ np.asarray([costs[world] - with_claim[world] for world in support]))
        choices.append((value - offer["fee"], offer["turn_issued"], offer["id"]))
    return max(choices)[2] if choices and max(choices)[0] > learning.cal.bp.joint.EPS else fallback


def impute(receipt, public_before):
    """Control that allocates ambiguous observed counts to low coordinates first."""
    remaining = receipt.after.copy()
    after = Counter()
    for feature, mass in sorted(public_before.items()):
        coarse = feature[:-1]
        observed = min(mass, remaining[coarse])
        if observed:
            after[feature] = observed
            remaining[coarse] -= observed
    return capsule.Receipt(receipt.event, POSITIONAL, public_before, after)


def bytes_used(rows):
    return dict(jsonl=sum(len(row) + 1 for row in rows),
                gzip=len(compress(b"\n".join(rows) + b"\n", mtime=0)))


def calculate(training):
    base, restored, recovered, assigned = [], [], [], []
    ledger, reorder_ledger = capsule.Ledger(FIXTURE_KEY), capsule.Ledger(FIXTURE_KEY)
    raw, compact, sidecars = [], [], []
    ambiguity = []
    stats = Counter()
    first_witness = None
    for fine in training:
        old = capsule.migrate(fine, BASE)
        exported = capsule.issue(FIXTURE_KEY, old)
        compact.append(exported)
        admitted = ledger.admit(exported, old.event, BASE)
        base.append((admitted.event.group, admitted.before, admitted.after))
        body = [BASE, asdict(old.event), list(old.before.elements()), list(old.after.elements())]
        raw.append(capsule.encode([body, capsule.sign(FIXTURE_KEY, body)]))
        reordered = capsule.migrate(old, REORDERED)
        rolled = reorder_ledger.admit(capsule.issue(FIXTURE_KEY, reordered), old.event, REORDERED)
        back = capsule.migrate(rolled, BASE)
        restored.append((back.event.group, back.before, back.after))
        # Snapshot rows are public pre-action support. Observed rows stay on the old capsule.
        sidecars.append(capsule.encode(capsule.cells(fine.before, Counter())))
        upgraded, witness = capsule.refine(admitted, POSITIONAL, fine.before)
        guess = impute(admitted, fine.before)
        assigned.append(guess)
        stats.update(receipts=1, prior_worlds=old.before.total(), observed_worlds=old.after.total(),
                     feature_cells=len(old.before), informative=old.before != old.after,
                     changed_by_guess=guess.after != fine.after)
        if upgraded is None:
            feature, left, right = witness
            if not left <= fine.after[feature] <= right:
                raise ValueError("Refinement certificate excludes the actual feature count")
            row = dict(stream=old.event.stream, turn=old.event.turn, feature=feature, min=left, max=right,
                       actual=fine.after[feature])
            ambiguity.append(row)
            if first_witness is None:
                first_witness = dict(row, old_counts=capsule.cells(old.before, old.after),
                                     public_before=capsule.cells(fine.before, Counter()))
            stats.update(reopen=1, informative_reopen=old.before != old.after)
        elif upgraded != fine:
            raise ValueError("A unique recovery failed to reproduce original receipt")
        else:
            recovered.append(upgraded)
    base_theta = feedback.subset_likelihood(base)
    restored_theta = feedback.subset_likelihood(restored)
    archive = dict(raw=bytes_used(raw), capsule=bytes_used(compact), public_sidecar=bytes_used(sidecars),
                   plus_public_sidecar=bytes_used([left + b" " + right for left, right in zip(compact, sidecars)]))
    fits = dict(coarse=base_theta, reordered=restored_theta, positional=positional_fit(training),
                recovered_only=positional_fit(recovered), guessed=positional_fit(assigned))
    if not np.allclose(base_theta, restored_theta, rtol=0, atol=1e-12):
        raise ValueError("Reordered feature coordinates changed the historical fit")
    return fits, dict(receipts=stats, bytes=archive, witness=first_witness), ambiguity


def deployment(fits, cfg, plans, original, chain, tariffs):
    aggregates, traces, comparisons = {}, {}, {}
    registered = bench.files.load(feedback.TRACE)
    contracts = bench.files.load(study.control.CFG)["contracts"]
    for plan in plans:
        with study.open_fixture(plan, original, chain, tariffs) as fixture:
            exposed = {}
            for contract in cfg["deployment_contracts"]:
                for tariff in tariffs:
                    key = f"{fixture.index}/{contract}/{tariff}"
                    results = traces.setdefault(key, {})
                    scores = aggregates.setdefault(contract, {})
                    deltas = comparisons.setdefault(contract, Counter())
                    for width, laws in fits.items():
                        for variant, theta in laws.items():
                            label = f"{width}/{variant}"
                            # Use one session identifier so action/receipt digest comparisons are meaningful.
                            session = fixture.session(contracts[contract], tariff, key)

                            def choose(obs):
                                if variant in ("coarse", "reordered"):
                                    return prior.method.choose(session, obs, theta, "likelihood")
                                return select_positional(session, obs, theta)

                            actions = bench.play(session, choose)
                            row = fixture.grade(session, tariff, exposed)
                            result = dict(net=row["net"], claim=row["claim"], path=capsule.commitment(actions))
                            results[label] = result
                            scores.setdefault(label, Counter()).update(rows=1, **row)
                            if variant in ("coarse", "reordered"):
                                expected = registered[key][f"{width}/all_trace"]
                                if any(result[field] != expected[field] for field in expected):
                                    raise ValueError("Historical deployment changed after compression")
                                if result != results[f"{width}/coarse"]:
                                    raise ValueError("Reordering the coordinates changed execution")
                            else:
                                reference = results[f"{width}/positional"]
                                deltas.update({f"{label}/path_changes": reference["path"] != result["path"],
                                               f"{label}/net_to_positional": result["net"] - reference["net"],
                                               f"{label}/claim_changes": result["claim"] != reference["claim"]})
    return aggregates, traces, comparisons


def measure():
    if feedback.hashes() != bench.files.load(feedback.SEAL):
        raise ValueError("The trace-feedback environment changed")
    cfg = bench.files.load(study.PROTOCOL)
    original, chain, tariffs, plans = study.catalogue()
    boundary = tuple(bench.files.load(study.ancestor.REPORT)["boundary"])
    early = [p for p in plans if study.control.period(p[1][2]) < boundary]
    later = [p for p in plans if study.control.period(p[1][2]) >= boundary]
    template = bench.files.load(bench.PROTOCOL)["conditions"]["train"]
    training = {width: [] for width in cfg["billing_widths"]}
    for plan in early:
        with study.open_fixture(plan, original, chain, tariffs) as fixture:
            group = prior.cal.workflow(fixture.scope[2], fixture.scope[3])
            for j, tariff in enumerate(tariffs):
                fees = dict(template, fee=cfg["current_quotes"][j])
                for width in training:
                    session = fixture.session(fees, tariff, (plan[0], tariff, "trace", width))
                    stream = f"{plan[0]}/{tariff}/{width}"
                    training[width].extend(collect(session, stream, group, width))
    fits, storage, ambiguity = {}, {}, {}
    baseline = bench.files.load(feedback.REPORT)
    for width, rows in training.items():
        fits[width], storage[width], ambiguity[width] = calculate(rows)
        registered = baseline["fits"][str(width)]["all_trace"]
        if len(rows) != baseline["learning"][str(width)]["full_trace_opportunities"]:
            raise ValueError("Historical trace count changed")
        if not np.allclose(registered, fits[width]["coarse"], rtol=0, atol=1e-12):
            raise ValueError("Historical all-trace fit changed after compression")
    results, actions, comparisons = deployment(fits, cfg, later, original, chain, tariffs)
    return dict(storage=storage, deployment=results, comparisons=comparisons,
                fits={width: {name: theta.tolist() for name, theta in laws.items()} for width, laws in fits.items()}), dict(
                    ambiguity=ambiguity, deployment=actions)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    if not args.record and hashes() != bench.files.load(SEAL):
        raise ValueError("Evidence capsule registration changed")
    result, traces = json.loads(json.dumps(measure()))
    if args.record:
        bench.record(REPORT, result)
        bench.record(TRACE, traces)
        bench.record(SEAL, hashes())
    elif (result, traces) != (bench.files.load(REPORT), bench.files.load(TRACE)):
        raise ValueError("Evidence capsule comparison did not reproduce")
    print(json.dumps({width: values["receipts"] for width, values in result["storage"].items()}, indent=2))
