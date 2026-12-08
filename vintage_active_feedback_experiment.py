"""Compare evidence directions, partial policy labels, and the costs of real later deployments."""

import argparse
from collections import Counter, defaultdict
from fractions import Fraction
from functools import cache
from hashlib import sha256
from itertools import product

import vintage_active_feedback as audit
import vintage_lifecycle_engine as life
import vintage_lifecycle_experiment as cohort

writers = cohort.writers
PROTOCOL = writers.PROTOCOL.with_name("vintage_active_feedback_protocol.json")
OUT = writers.OUT / "vintage_active_feedback.json.gz"
SUMMARY = writers.OUT / "vintage_active_feedback_summary.json"
FROZEN = writers.OUT / "vintage_active_feedback_frozen.json"
SEAL = writers.OUT / "vintage_active_feedback_sha256.json"
CAPS = (4, 8, 16)
METHODS = ("random", "frequency", "coverage", "improvement")
MENUS = ("off", "on")


def during(policy, guard, choice):
    return lambda p: choice if guard(p) else policy(p)


def deck(frozen):
    policies = dict(cohort.candidates())
    policies["incumbent"] = policies[frozen["fitted"]]
    a = policies["incumbent"]
    guards = (
        ("price16", lambda s: s["price"] == 16),
        ("cached40", lambda s: s["price"] >= 64 and s["retained"] * 100 >= s["available"] * 40),
        ("cached70", lambda s: s["price"] >= 64 and s["retained"] * 100 >= s["available"] * 70),
        ("narrow", lambda s: s["first_span"] <= 5 and s["prior_distinct"] <= 16),
        ("no_snapshot", lambda s: not s["price"]),
    )
    for (name, pred), action in product(guards, range(4)):
        policies[f"patch/{name}/{life.POLICIES[action]}"] = during(a, pred, action)
    proposed = writers.files.load(cohort.author.FROZEN)["proposals"]
    llms = {k: cohort.SqlPolicy(v["source"]) for k, v in proposed.items()}
    policies.update({"model/" + name: p for name, p in llms.items() if p.error is None})
    return policies, llms


def episodes(parent):
    for sample, world in cohort.cases(False):
        earlier = world.initial
        for i, phase in enumerate(world.phases):
            public = world.public(i, frozenset(earlier.raw), "hidden")
            baseline, err = life.normalize(parent(public), phase)
            if err:
                raise ValueError("The incumbent failed its ordinary release guard")
            cost, cache, tape = audit.initial_log(phase, earlier, baseline)
            key = f"{sample}/{i + 1}"
            yield key, world, i, public, baseline, earlier, tape, cost
            earlier = cohort.data.Earlier(cache, {}, 0, 0, 0)


def collect_and_verify(world, i, earlier, tape, baseline, cost, method, cap, menu, seed, gold):
    cached = frozenset(earlier.raw)
    meta = world.phases[i]
    visible, paid, history = audit.collect(meta, earlier, tape, baseline, cost, cap, menu == "on", method, seed)
    checks = Counter(attempts=len(visible), spend=paid, purchases=len(history), release_cases=1)
    for choice, proof in visible.items():
        complete = gold[choice]
        if not proof.lower <= complete.cash <= proof.upper:
            raise ValueError("Paid feedback excluded an actual operational cost")
        if proof.outgoing is not None and (proof.outgoing != complete.observed or proof.lower != complete.cash):
            raise ValueError("Paid feedback changed a deterministic runtime path")
        checks["cost_identified"] += proof.cost_known
        checks["cache_identified"] += proof.outgoing is not None
        checks["cheaper_possible"] += complete.cash < cost
        checks["cheaper_verified"] += proof.upper < cost
        checks["ruled_out"] += proof.lower >= cost
    count = Counter(x.tool for x in history)
    checks.update({f"paid_{tool}": n for tool, n in count.items()})
    if paid > cap or cached != frozenset(earlier.raw):
        raise ValueError("Budget error or late evidence changed the deployed starting cache")
    return visible, checks


class Score:
    def __init__(self):
        self.lower = Fraction(0)
        self.upper = Fraction(0)
        self.exact = Fraction(0)
        self.known = 0
        self.different = 0

    def update(self, proof, base, different):
        weight = max(1, base)
        self.lower += Fraction(proof.lower - base, weight)
        self.upper += Fraction(proof.upper - base, weight)
        self.different += different
        if proof.cost_known:
            self.exact += Fraction(proof.lower - base, weight)
            self.known += 1

    def json(self):
        return {"lower": str(self.lower), "upper": str(self.upper), "exact": str(self.exact),
                    "known": self.known, "changes": self.different}


def rank(scores):
    # Give the incumbent ties. Coverage itself never counts as a lower cost.
    permit = [k for k, s in scores.items() if s.upper < 0 and s.different]
    cautious = min(permit, key=lambda k: (scores[k].upper, k), default="incumbent")
    complete = [k for k, s in scores.items() if s.exact < 0 and s.known and s.different]
    optimistic = min(complete, key=lambda k: (scores[k].exact / scores[k].known, k), default="incumbent")
    return cautious, optimistic


def train(policies):
    treatments = [(f"{m}/passive/0", m, "passive", 0) for m in MENUS]
    treatments.extend((f"{menu}/{method}/{cap}", menu, method, cap)
                      for menu, method, cap in product(MENUS, METHODS, CAPS))
    scores = defaultdict(lambda: defaultdict(Score))
    metrics = defaultdict(Counter)
    for key, world, i, public, baseline, earlier, tape, cost in episodes(policies["incumbent"]):
        phase = world.phases[i]
        selected = {name: life.normalize(rule(public), phase)[0] for name, rule in policies.items()}
        exact_states = {action: world.transition(i, frozenset(earlier.raw), action) for action in life.legal(phase)}
        oracle = {action: audit.Alternative(x.cash, x.cash, outgoing=x.observed) for action, x in exact_states.items()}
        for name, action in selected.items():
            scores["full_source"][name].update(oracle[action], cost, action != baseline)
        seed = int.from_bytes(sha256(key.encode()).digest()[:8], "big")
        for treatment, menu, rule, cap in treatments:
            available, stats = collect_and_verify(world, i, earlier, tape, baseline, cost,
                                                  rule, cap, menu, seed, exact_states)
            metrics[treatment].update(stats)
            for name, action in selected.items():
                scores[treatment][name].update(available[action], cost, action != baseline)
    output = {}
    for tag, results in scores.items():
        yes, exact_only = rank(results)
        output[tag] = {"pessimistic": yes, "complete_case": exact_only,
                           "normalized_differences": {name: x.json() for name, x in results.items()},
                           "paid_metrics": metrics.get(tag, {})}
    result = {"treatments": output, "protocol_sha256": writers.files.sha(PROTOCOL.read_bytes())}
    if FROZEN.exists() and writers.files.load(FROZEN) != result:
        raise ValueError("Active-feedback promotion differs from the recorded development pass")
    writers.files.save(FROZEN, result)
    return output


def valid_choices(phase, i, regime):
    return tuple(a for a in life.legal(phase) if not (a == 1 and regime == "limited_index" and i % 2))


def causal_run(world, choose, regime):
    current = world.start
    cumulative = swaps = invalids = 0
    result = {}
    for i, phase in enumerate(world.phases):
        context = world.public(i, current, "hidden")
        proposal = choose(context)
        action, issue = life.normalize(proposal, phase)
        rejects = action not in valid_choices(phase, i, regime)
        if rejects:
            action = 0
        observed = world.transition(i, current, action)
        current = observed.observed
        cumulative += observed.cash
        swaps += rejects
        invalids += issue
        result[i + 1] = {"cost": cumulative, "masked": swaps, "invalid": invalids}
    return result


def benchmark_oracle(world, regime):
    @cache
    def recurse(i, n, observed):
        if i == n:
            return 0
        best = []
        for a in valid_choices(world.phases[i], i, regime):
            outcome = world.transition(i, observed, a)
            best.append(outcome.cash + recurse(i + 1, n, outcome.observed))
        return min(best)
    return {n: recurse(0, n, world.start) for n in range(1, len(world.phases) + 1)}


def held(policies, fits):
    targets = {"parent": "incumbent"}
    for arm, registered in fits.items():
        for criterion in ("pessimistic", "complete_case"):
            targets[f"{arm}/{criterion}"] = registered[criterion]
    summaries = defaultdict(Counter)
    sequences = {}
    for key, world in cohort.cases(True):
        orig = key.split("/")[0]
        phases = {}
        for regime in ("ordinary", "limited_index"):
            gold = benchmark_oracle(world, regime)
            if regime == "ordinary" and gold != {n: result[0] for n, result in world.solve().items()}:
                raise ValueError("Original benchmark oracle drifted")
            execution = {p: causal_run(world, policies[p], regime) for p in sorted(set(targets.values()))}
            phases[regime] = {"policies": execution, "optimum": gold}
            for label, name in targets.items():
                for prefix, end in execution[name].items():
                    if end["cost"] < gold[prefix]:
                        raise ValueError("Learned policy escaped the held action menu")
                    for label_ in (f"{regime}/{prefix}/{label}", f"{orig}/{regime}/{prefix}/{label}"):
                        s = summaries[label_]
                        s["cost"] += end["cost"]
                        s["oracle"] += gold[prefix]
                        s["mask_fallbacks"] += end["masked"]
                        s["invalid"] += end["invalid"]
                        s["paths"] += 1
                        parent = execution["incumbent"][prefix]["cost"]
                        s["beats_parent"] += end["cost"] < parent
                        s["loses_to_parent"] += end["cost"] > parent
        sequences[key] = phases
    return {"targets": targets, "summary": summaries, "replay": sequences}


def fingerprints():
    paths = [PROTOCOL, OUT, SUMMARY, FROZEN, cohort.SEAL, audit.shadow.SEAL,
             writers.ROOT / "vintage_active_feedback.py", writers.ROOT / "vintage_active_feedback_experiment.py"]
    return {str(p.relative_to(writers.ROOT)): writers.files.sha(p.read_bytes()) for p in paths}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    policies, model = deck(writers.files.load(cohort.FROZEN))
    try:
        training = train(policies)
        result = held(policies, training)
    finally:
        for source in model.values():
            source.close()
    writers.files.save(OUT, dict(development=training, **result))
    writers.files.save(SUMMARY, {"development": {
        k: {metric: v for metric, v in x.items() if metric != "normalized_differences"}
        for k, x in training.items()}, "targets": result["targets"], "totals": result["summary"]})
    state = fingerprints()
    if args.record:
        if SEAL.exists():
            raise ValueError("Active feedback experiment already recorded")
        writers.files.save(SEAL, state)
    elif SEAL.exists() and writers.files.load(SEAL) != state:
        raise ValueError("Active feedback experiment replay differs")
    print(f"Verified {len(result['replay'])} held lifecycles and {len(training)} feedback strategies")
