"""Value release forecasts and coverage credit against a distribution-aware causal oracle."""

import argparse
from collections import Counter, defaultdict
from fractions import Fraction

from financial_choice_release_coverage import NATIVE, credit_floor, suite
from financial_choice_release_frontier import encode
from financial_choice_release_option_native import layouts
from financial_choice_release_policy_learning import ABSTAIN, tape, weights
from financial_choice_route_transfer import save_or_check
from financial_choice_rpc_experiment import ROOT
from sqlite_financial_contract_transfer import billing

OUT = ROOT / "financial_choice_release_coverage_oracle.json"


def optimize(steps, target):
    """Solve the known-law problem with immediate feedback and no future draws."""
    p, q = target.numerator, target.denominator
    values = [0.0] * (q * len(steps) + 1)
    policy = []
    for turn in reversed(range(len(steps))):
        wallet, baseline, options = steps[turn]
        required = {action: -credit_floor(action, baseline, wallet, p) for action in options}
        choices, current = [], []
        for credit in range(q * turn + 1):
            possible = (action for action, minimum in required.items() if credit >= minimum)
            ranked = []
            for action in possible:
                absolute = 0.0
                for (delta, utility), probability in options[action].items():
                    if credit + delta < 0:
                        raise ValueError("Distribution contains a result below the conservative floor")
                    absolute += probability * (utility + values[credit + delta])
                ranked.append((absolute, -action))
            value, action = max(ranked)
            current.append(value)
            choices.append(-action)
        values = current
        policy.append(tuple(choices))
    return values[0], tuple(reversed(policy))


def evaluate(signed, cases):
    totals, rows = defaultdict(Counter), {}
    for layout in cases:
        terms, evidence, reference, _ = suite(layout, ())
        observations = tuple(tape(layout, signed["profile"], 0, signed["length"]))
        for target in (Fraction(9, 10), Fraction(19, 20)):
            p, q = target.numerator, target.denominator
            steps, realized = [], []
            for segment, wallet, actual_label in observations:
                baseline = reference.decide("announced", wallet)
                distribution = weights(signed["profile"], segment)
                total = sum(distribution.values())
                options = {a: Counter() for a in range(ABSTAIN + 1)}
                for label, mass in distribution.items():
                    products = terms[label][2]
                    baseline_settled, _ = evidence.charge(products, wallet, baseline)
                    for action in options:
                        outcome, bill = evidence.charge(products, wallet, action)
                        delta = q * int(outcome.settled) - p * int(baseline_settled.settled)
                        options[action][delta, wallet.value * outcome.settled - bill] += mass
                probabilities = {action: {key: mass / total for key, mass in outcome.items()}
                                 for action, outcome in options.items()}
                steps.append((wallet, baseline, probabilities))
                realized.append(terms[actual_label][2])
            expected, policy = optimize(steps, target)
            result = {"expected_optimal_net": round(expected, 6), "baseline_settled": 0}
            for method in ("optimal", "greedy"):
                credit, measured = 0, Counter()
                for t, (wallet, baseline, probabilities) in enumerate(steps):
                    if method == "optimal":
                        action = policy[t][credit]
                    else:
                        acts = [a for a in probabilities if credit + credit_floor(a, baseline, wallet, p) >= 0]
                        action = max(acts, key=lambda a: (sum(utility * mass for (_, utility), mass
                                                            in probabilities[a].items()), -a))
                    trial, fee = evidence.charge(realized[t], wallet, action)
                    shadow, _ = evidence.charge(realized[t], wallet, baseline)
                    credit += q * int(trial.settled) - p * int(shadow.settled)
                    if credit < 0:
                        raise ValueError("An information-matched oracle breached the prefix floor")
                    measured.update(settled=trial.settled, fee=fee, net=wallet.value * trial.settled - fee)
                    if method == "optimal":
                        result["baseline_settled"] += shadow.settled
                result.update({f"{method}_{key}": value for key, value in measured.items()})
            percent = 100 * p // q
            rows[f"{layout.case.name}/{percent}"] = result
            totals[percent].update(result)
    for counts in totals.values():
        counts["expected_optimal_net"] = round(counts["expected_optimal_net"], 6)
    return {"cases": signed["cases"], "profile": signed["profile"], "length": signed["length"],
            "results": rows, "summary": totals}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    signed = billing.load(NATIVE)
    by_name = {layout.case.name: layout for layout in layouts()}
    report = evaluate(signed, tuple(by_name[name] for name in signed["cases"]))
    save_or_check(OUT, report, args.record)
    print(encode(report["summary"]))
