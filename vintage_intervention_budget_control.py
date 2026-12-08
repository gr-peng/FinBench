"""Compare shared evidence buyers at the observed fee of the first billing-only promotion."""

import argparse
from collections import Counter
from itertools import product

import vintage_intervention as warm
import vintage_intervention_experiment as study
import vintage_intervention_receipts_experiment as trace_study
from vintage_intervention_receipts import BillingInterview

OUT = study.cohort.writers.OUT / "vintage_intervention_budget_control.json"
SEAL = study.cohort.writers.OUT / "vintage_intervention_budget_control_sha256.json"


def evaluate():
    files = study.files
    fitted = files.load(study.FROZEN)
    parent = dict(study.cohort.candidates())[files.load(study.cohort.FROZEN)["fitted"]]
    protocol = files.load(study.PROTOCOL)["training"]
    cases = list(warm.examples(study.cohort.cases(True), parent, protocol["start_indices"]))
    allowed = warm.admissible(cases, protocol["minimum_changes"], protocol["minimum_sources"])
    # This analysis fixes the cap to the observed shared-decision spend from the prior sweep.
    bill = files.load(trace_study.FROZEN)["results"]["decision/576/shared"]["paid"]
    arms = [(method, 12022026) for method in ("decision", "coverage", "improvement")]
    arms += [("random", 12022026 + offset) for offset in range(8)]
    result = {}
    # Follow-up after the hard 439 cap changed the ranking of complementary purchases.
    # Both modes charge at most 439. The latter considers bundles up to the original planning horizon.
    horizons = {"cash_horizon": bill, "extended_horizon": 576}
    for (method, seed), (horizon_name, horizon) in product(arms, horizons.items()):
        labels, purchases = warm.collect(cases, allowed, method, bill, seed, interview_type=BillingInterview,
                                         share=True, stop_on_promotion=True, planning_cap=horizon)
        stats = Counter()
        choices = warm.selected(warm.envelopes(cases, allowed, labels))
        for sample, row in zip(cases, labels, strict=True):
            exact = sample.context.reference()
            for a, cost in row.items():
                if not cost.lower <= exact[a] <= cost.upper:
                    raise ValueError("Matched-budget feedback incorrectly excluded the real cost")
                stats["exact"] += cost.cost_known
                stats["verified_savings"] += cost.upper < sample.context.baseline
        key = f"{horizon_name}/{method}/{seed}"
        result[key] = {"actual_spend": sum(entry[-1] for entry in purchases), "labels": dict(stats),
                       "edits": {group: a for group, a in choices.items() if a != warm.KEEP}}
    # Score those decisions with the same prospective anchors and otherwise the true incumbent.
    receiver = files.load(study.PROTOCOL)["receiver"]
    worlds = list(study.receiver_cases(receiver))
    for model in result.values():
        totals = Counter()

        def rule(view, model=model):
            return model["edits"].get(warm.scope(view), warm.KEEP)

        for _, world in worlds:
            chosen = study.deploy(world, rule, parent, "ordinary", receiver["deploy"]["registered"])
            correct = study.deploy(world, lambda _: warm.KEEP, parent, "ordinary", receiver["deploy"]["registered"])
            totals["deployment"] += sum(rec["cost"] for rec in chosen)
            totals["incumbent"] += sum(rec["cost"] for rec in correct)
            totals["changes"] += sum(rec["changed"] for rec in chosen)
        totals["net"] = totals["incumbent"] - totals["deployment"] - model["actual_spend"]
        model["receiver"] = dict(totals)
    return {"budget": bill, "planning_horizons": horizons, "treatments": result,
            "training_fit": fitted["training_archive_sha256"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    comparison = evaluate()
    study.scope.recorded(OUT, comparison)
    root = study.cohort.writers.ROOT
    inputs = [OUT, trace_study.SEAL, root / "vintage_intervention_budget_control.py"]
    checks = {str(p.relative_to(root)): study.files.sha(p.read_bytes()) for p in inputs}
    if args.record:
        study.scope.recorded(SEAL, checks)
    elif study.files.load(SEAL) != checks:
        raise ValueError("Matched-budget treatment replay differs")
    print(f"Verified {len(comparison['treatments'])} shared acquisition controls at budget {comparison['budget']}", flush=True)
