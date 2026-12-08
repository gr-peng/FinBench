"""Measure the effect of replaying known cache membership before reading unused values."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import product

import vintage_active_feedback_experiment as active
import vintage_delayed_feedback as delayed
import vintage_delayed_feedback_experiment as previous
import vintage_lazy_feedback as lazy
import vintage_lifecycle_engine as life
import vintage_lifecycle_experiment as cohort

files = cohort.writers.files
PROTOCOL = cohort.writers.PROTOCOL.with_name("vintage_lazy_feedback_protocol.json")
FROZEN = cohort.writers.OUT / "vintage_lazy_feedback_frozen.json"
OUT = cohort.writers.OUT / "vintage_lazy_feedback.json.gz"
SUMMARY = cohort.writers.OUT / "vintage_lazy_feedback_summary.json"
SEAL = cohort.writers.OUT / "vintage_lazy_feedback_sha256.json"
RUNTIMES = {"eager": delayed.DelayedInterview, "lazy": lazy.LazyInterview}


def train(policies, protocol):
    arms = [(kind, "passive", 0) for kind in protocol["runtimes"]]
    arms += list(product(protocol["runtimes"], protocol["methods"], protocol["budget_per_two_releases"]))
    results = defaultdict(lambda: defaultdict(active.Score))
    counts = defaultdict(Counter)
    parent = policies["incumbent"]
    for case, world in cohort.cases(False):
        context = delayed.Portfolio(world, parent)
        observation = world.public(0, world.start, "hidden")
        options = {name: life.normalize(fn(observation), context.opening)[0] for name, fn in policies.items()}
        seed = int.from_bytes(sha256(case.encode()).digest()[:8], "big")
        for runtime, method, budget in arms:
            choices, paid, trace = RUNTIMES[runtime](context, budget).collect(method, seed)
            key = f"{runtime}/{method}/{budget}"
            counter = counts[key]
            counter.update(cases=1, paid=paid, purchases=len(trace), total_labels=len(choices),
                           successor_purchases=sum(i == 1 for i, _ in trace))
            for action, c in choices.items():
                counter["exact"] += c.cost_known
                counter["proven_cheaper"] += c.upper < context.baseline
                if action == 2:
                    counter.update(snapshot_labels=1, snapshot_exact=int(c.cost_known),
                                   snapshot_cheaper=int(c.upper < context.baseline))
                if c.blocker:
                    counter[f"blocked_at_{c.blocker[0] + 1}"] += 1
            for name, action in options.items():
                results[key][name].update(choices[action], context.baseline, action != context.initial)
            # Compare labels to independent exact execution after this arm has used its budget.
            for a, cost in context.reference().items():
                if not choices[a].lower <= cost <= choices[a].upper:
                    raise ValueError("A replay excluded the exact two-release cost")
    fit = {}
    for key, candidates in results.items():
        pessimistic, complete_case = active.rank(candidates)
        fit[key] = {"pessimistic": pessimistic, "complete_case": complete_case, "stats": counts[key],
                    "interval": candidates[pessimistic].json()}
    report = {"results": fit, "protocol": files.sha(PROTOCOL.read_bytes())}
    if FROZEN.exists() and report != files.load(FROZEN):
        raise ValueError("Frozen replay comparison differs")
    if not FROZEN.exists():
        files.save(FROZEN, report)
    return fit


def fingerprints():
    paths = [PROTOCOL, FROZEN, OUT, SUMMARY, previous.SEAL,
             *(cohort.writers.ROOT / f for f in ("vintage_lazy_feedback.py", "vintage_lazy_feedback_experiment.py"))]
    return {str(p.relative_to(cohort.writers.ROOT)): files.sha(p.read_bytes()) for p in paths}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    deck, models = active.deck(files.load(cohort.FROZEN))
    try:
        fit_result = train(deck, files.load(PROTOCOL)["arms"])
        scored = previous.receiver(deck, fit_result)
    finally:
        for model in models.values():
            model.close()
    files.save(OUT, {"development": fit_result, **scored})
    files.save(SUMMARY, {"development": fit_result, "totals": scored["totals"], "selected": scored["selected"]})
    signatures = fingerprints()
    if args.record and not SEAL.exists():
        files.save(SEAL, signatures)
    elif files.load(SEAL) != signatures:
        raise ValueError("Lazy feedback experiment replay differs")
    print(f"Verified {len(fit_result)} replay and acquisition combinations on {len(scored['paths'])} receiver lifecycles")
