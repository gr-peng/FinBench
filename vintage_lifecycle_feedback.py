"""Adapt the use of forecasts from their later observed prices in a versioned workload."""

import argparse
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import combinations, product

import vintage_lifecycle_engine as runtime
import vintage_lifecycle_experiment as study

writers = study.writers
PROTOCOL = writers.PROTOCOL.with_name("vintage_lifecycle_feedback_protocol.json")
OUT = writers.OUT / "vintage_lifecycle_feedback.json"
SEAL = writers.OUT / "vintage_lifecycle_feedback_sha256.json"
PATTERNS = ("truthful", "false", "deteriorates", "recovers", "alternates")
RULES = ("always", "ignore", "stop_after_error", "last_two_correct")


def signal_is_true(pattern, i):
    return {"truthful": True, "false": False, "deteriorates": i < 2,
            "recovers": i >= 2, "alternates": i % 2 == 0}[pattern]


def use_advice(rule, matured):
    if rule == "always":
        return True
    if rule == "ignore":
        return False
    if rule == "stop_after_error":
        return all(matured)
    if rule == "last_two_correct":
        return len(matured) >= 2 and all(matured[-2:])
    raise ValueError("Unknown online forecast setting")


def play(world, policy, pattern, rule):
    observed = world.start
    previous = None
    matured = []
    ledger = Counter()
    results = {}
    for i, phase in enumerate(world.phases):
        if previous is not None:
            matured.append(previous == phase.price)
        honest = signal_is_true(pattern, i)
        quote = world.public(i, observed, "announced" if honest else "misleading")
        previous = quote["next_price"]
        accepted = use_advice(rule, matured)
        if accepted:
            ledger["uses_advice"] += 1
            true_next_price = world.phases[i + 1].price if i + 1 < len(world.phases) else world.open_if_extended
            ledger["incorrect_advice_used"] += int(previous != true_next_price)
        else:
            quote["next_price"] = -1
        decision, invalid = runtime.normalize(policy(quote), phase)
        transition = world.transition(i, observed, decision)
        observed = transition.observed
        ledger["cost"] += transition.cash
        ledger["invalid"] += invalid
        ledger["forecast_errors_seen"] = len(matured) - sum(matured)
        ledger["snapshots"] += transition.metrics.get("snapshot", 0)
        results[i + 1] = dict(ledger)
    return results


def mixed_fork_bound(branches):
    a, b = branches["restrict"], branches["relief"]
    gaps = {k: (cost - a["optimum"], b["costs"][k] - b["optimum"]) for k, cost in a["costs"].items()}
    choices = [(Fraction(max(x)), ((k, Fraction(1)),)) for k, x in gaps.items()]
    for (i, x), (j, y) in combinations(gaps.items(), 2):
        gap1, gap2 = x[0] - x[1], y[0] - y[1]
        if gap1 != gap2:
            blend = Fraction(-gap2, gap1 - gap2)
            if 0 < blend < 1:
                cost = max(blend * ax + (1 - blend) * by for ax, by in zip(x, y))
                choices.append((cost, ((i, blend), (j, 1 - blend))))
    worst, mixing = min(choices)
    return dict(worst_case_excess=str(worst), optimal_mix={k: str(p) for k, p in mixing})


def run():
    selected = writers.files.load(study.FROZEN)
    fitted = dict(study.candidates())[selected["fitted"]]
    content = writers.files.load(study.author.FROZEN)["proposals"]
    promoted = study.SqlPolicy(content[selected["selected_model"]]["source"])
    out = {}
    totals = defaultdict(Counter)
    try:
        for case, world in study.cases(True):
            totals_case = {}
            oracle = world.solve()
            for name, pattern, gate in product(("fitted", "promoted"), PATTERNS, RULES):
                use = fitted if name == "fitted" else promoted
                details = play(world, use, pattern, gate)
                totals_case[f"{name}/{pattern}/{gate}"] = details
                for n, result in details.items():
                    if result["cost"] < oracle[n][0]:
                        raise ValueError("Feedback dispatch went outside the compared oracle menu")
                    k = f"{name}/{pattern}/{gate}/{n}"
                    totals[k].update(result)
                    totals[k]["lifecycles"] += 1
            out[case] = totals_case
    finally:
        promoted.close()
    primary = writers.files.load(study.SUMMARY)["causal_forks"]
    lower = {k: mixed_fork_bound(v["forked"]) for k, v in primary.items()}
    writers.files.save(OUT, dict(treatments=totals, paths=out, randomized_fork_bounds=lower))
    return len(out)


def signatures():
    paths = [OUT, PROTOCOL, study.SEAL, writers.ROOT / "vintage_lifecycle_feedback.py"]
    return {str(p.relative_to(writers.ROOT)): writers.files.sha(p.read_bytes()) for p in paths}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--record", action="store_true")
    args = p.parse_args()
    n = run()
    sig = signatures()
    if args.record:
        if SEAL.exists():
            raise ValueError("Lifecycle feedback reference already exists")
        writers.files.save(SEAL, sig)
    elif SEAL.exists() and writers.files.load(SEAL) != sig:
        raise ValueError("Lifecycle feedback replay differs")
    print(f"Verified announcement feedback on {n} held lifecycles")
