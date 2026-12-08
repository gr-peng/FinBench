"""Fit on identified successor costs and evaluate later deployment under source and interface shift."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import product

import vintage_active_feedback_experiment as active
import vintage_delayed_feedback as delayed
import vintage_lifecycle_engine as life
import vintage_lifecycle_experiment as cohort

writers = cohort.writers
PROTOCOL = writers.PROTOCOL.with_name("vintage_delayed_feedback_protocol.json")
OUT = writers.OUT / "vintage_delayed_feedback.json.gz"
SUMMARY = writers.OUT / "vintage_delayed_feedback_summary.json"
FROZEN = writers.OUT / "vintage_delayed_feedback_frozen.json"
SEAL = writers.OUT / "vintage_delayed_feedback_sha256.json"
ARMS = ("passive/0", *(f"{method}/{fee}" for method, fee in product(("random", "frequency", "improvement"), (8, 16))))


def learn(policies):
    tables = defaultdict(lambda: defaultdict(active.Score))
    costs = defaultdict(Counter)
    parent = policies["incumbent"]
    for key, world in cohort.cases(False):
        context = delayed.Portfolio(world, parent)
        public = world.public(0, world.start, "hidden")
        action = {name: life.normalize(fn(public), world.phases[0])[0] for name, fn in policies.items()}
        seed = int.from_bytes(sha256(key.encode()).digest()[:8], "big")
        gold = context.reference()
        fictitious = {a: delayed.TwoReleaseCost(y, y) for a, y in gold.items()}
        for arm in (*ARMS, "full_source"):
            meter = costs[arm]
            meter["cases"] += 1
            if arm == "full_source":
                verified = fictitious
            else:
                method, budget = arm.split("/")
                verified, fee, probes = delayed.DelayedInterview(context, int(budget)).collect(method, seed)
                meter["paid"] += fee
                meter["purchases"] += len(probes)
                meter["successor_purchases"] += sum(i == 1 for i, _ in probes)
                meter.update("paid_" + p.tool for _, p in probes)
            for a, r in verified.items():
                if not r.lower <= gold[a] <= r.upper:
                    raise ValueError("Observed evidence excluded the true paired cost")
                meter["actions"] += 1
                meter["exact"] += r.cost_known
                meter["cheaper_proven"] += r.upper < context.baseline
                meter["cheaper_exists"] += gold[a] < context.baseline
                meter["bound_eliminates"] += r.lower >= context.baseline
                if r.blocker:
                    meter[f"blocked_at_{r.blocker[0] + 1}"] += 1
            for name, a in action.items():
                tables[arm][name].update(verified[a], context.baseline, a != context.initial)
    output = {}
    for arm, table in tables.items():
        safe, exact = active.rank(table)
        output[arm] = {"pessimistic": safe, "complete_case": exact, "stats": costs[arm],
                           "promoted_bounds": table[safe].json(),
                           "differences": {k: v.json() for k, v in table.items()}}
    data = {"results": output, "protocol_sha256": writers.files.sha(PROTOCOL.read_bytes())}
    if FROZEN.exists() and writers.files.load(FROZEN) != data:
        raise ValueError("Two-release development no longer selects its recorded policies")
    writers.files.save(FROZEN, data)
    return output


def deploy(world, first, parent, regime, repeat):
    raw = world.start
    cost = invalid = masked = 0
    result = {}
    for i, phase in enumerate(world.phases):
        proposal = (first if repeat or i == 0 else parent)(world.public(i, raw, "hidden"))
        choice, error = life.normalize(proposal, phase)
        if choice not in active.valid_choices(phase, i, regime):
            choice, masked = 0, masked + 1
        transition = world.transition(i, raw, choice)
        cost += transition.cash
        invalid += error
        raw = transition.observed
        result[i + 1] = {"cost": cost, "invalid": invalid, "fallback": masked}
    return result


def receiver(policies, selection):
    ops = {"parent": "incumbent"}
    for key, values in selection.items():
        for criterion in ("pessimistic", "complete_case"):
            ops[f"{key}/{criterion}"] = values[criterion]
    local = writers.files.load(active.FROZEN)["treatments"]
    ops["one_release_oracle/pessimistic"] = local["full_source"]["pessimistic"]
    totals = defaultdict(Counter)
    paths = {}
    parent = policies["incumbent"]
    for case, world in cohort.cases(True):
        store = {}
        for regime, repeats in product(("ordinary", "limited_index"), (False, True)):
            key = f"{regime}/{'repeated' if repeats else 'opening_only'}"
            observed = {name: deploy(world, policies[name], parent, regime, repeats) for name in sorted(set(ops.values()))}
            oracle = active.benchmark_oracle(world, regime)
            for label, name in ops.items():
                for n, result in observed[name].items():
                    if result["cost"] < oracle[n]:
                        raise ValueError("Receiver path escaped its registered action menu")
                    counter = totals[f"{key}/{n}/{label}"]
                    counter.update(result)
                    parent_cost = observed["incumbent"][n]["cost"]
                    counter["wins"] += result["cost"] < parent_cost
                    counter["losses"] += result["cost"] > parent_cost
                    counter["cases"] += 1
                    counter["oracle"] += oracle[n]
            store[key] = {"observed": observed, "oracle": oracle}
        paths[case] = store
    return {"totals": totals, "paths": paths, "selected": ops}


def fingerprints():
    files = [OUT, SUMMARY, FROZEN, PROTOCOL, active.SEAL,
             writers.ROOT / "vintage_delayed_feedback.py", writers.ROOT / "vintage_delayed_feedback_experiment.py"]
    return {str(p.relative_to(writers.ROOT)): writers.files.sha(p.read_bytes()) for p in files}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--record", action="store_true")
    args = p.parse_args()
    policies, model = active.deck(writers.files.load(cohort.FROZEN))
    try:
        fit = learn(policies)
        scores = receiver(policies, fit)
    finally:
        for author in model.values():
            author.close()
    writers.files.save(OUT, dict(development=fit, **scores))
    summary = {k: {tag: value for tag, value in row.items() if tag != "differences"} for k, row in fit.items()}
    writers.files.save(SUMMARY, {"development": summary, "totals": scores["totals"], "selected": scores["selected"]})
    result = fingerprints()
    if args.record:
        if SEAL.exists():
            raise ValueError("Two-release feedback reference already exists")
        writers.files.save(SEAL, result)
    elif SEAL.exists() and writers.files.load(SEAL) != result:
        raise ValueError("Two-release feedback replay differs")
    print(f"Verified paired learning costs and {len(scores['paths'])} held release lifecycles")
