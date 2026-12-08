"""Hold the deployment targets fixed and vary only which clients actually run the edit."""

import argparse
from collections import Counter, defaultdict
from itertools import combinations, product

import vintage_intervention_experiment as interventions
import vintage_online_rollback as controller
import vintage_online_rollback_experiment as study
import vintage_online_rollback_review as review
from vintage_intervention import Window

files = study.files
OUT = interventions.cohort.writers.OUT / "vintage_online_rollback_identifiability.json"
SEAL = interventions.cohort.writers.OUT / "vintage_online_rollback_identifiability_sha256.json"


def candidates(paths, parent, index, regime):
    eligible = defaultdict(list)
    frozen = study.fixed()
    for key, world in paths.items():
        prior = world.initial.raw
        for j in range(index):
            a, _, _ = interventions.parent_action(world, j, frozenset(prior), parent, regime)
            prior = controller.run_step(world, j, prior, a).raw
        before, valid, view = interventions.parent_action(world, index, frozenset(prior), parent, regime)
        group, patch = controller.group_for(view, frozen)
        if patch in valid and before != patch:
            eligible[group].append((key, world, prior, before, patch))
    return {group: sorted(rows, key=lambda row: controller.deployment_order(row[0], index))
            for group, rows in eligible.items()}


def use_assignment(rows, n, index, group, parent, regime):
    recorded = []
    for seq, (key, world, raw, before, patch) in enumerate(rows):
        action = patch if seq < n else before
        first = controller.run_step(world, index, raw, action)
        after, _, _ = interventions.parent_action(world, index + 1, frozenset(first.raw), parent, regime)
        successor = controller.run_step(world, index + 1, first.raw, after)
        window = Window(world, index, frozenset(raw))
        context = controller.SettledPair(window, parent, regime, first, successor)
        recorded.append(controller.Ticket(key, group, index, context, before, patch))
    return recorded


def certify(observed, mode, group):
    proof, _ = controller.audit(observed, controller.Arm("scoped", mode), 0)
    lo, hi = controller.paired_bounds(observed, proof, False)[group]
    truth = sum(t.context.exact(t.patch) - t.context.exact(t.incumbent) for t in observed)
    if not lo <= truth <= hi:
        raise ValueError("Assignment lost coverage of the same fixed true patch effect")
    return lo, hi, truth


def all_assignments(sample, idx, group, parent, regime, expected):
    result = {}
    for n in range(len(sample) + 1):
        counts = {mode: Counter() for mode in ("billing", "full")}
        for chosen in combinations(range(len(sample)), n):
            ordered = [sample[j] for j in chosen] + [row for j, row in enumerate(sample) if j not in chosen]
            observed = use_assignment(ordered, n, idx, group, parent, regime)
            for mode, statuses in counts.items():
                lo, hi, truth = certify(observed, mode, group)
                if truth != expected:
                    raise ValueError("The treatment subset changed the target counterfactual")
                statuses[controller.signed((lo, hi))] += 1
        result[str(n)] = {mode: dict(count) for mode, count in counts.items()}
    return result


def evaluate():
    spec = files.load(study.PROTOCOL)
    pools = dict(study.lifecycles(study.setup(spec), "stable"))
    parent = dict(interventions.cohort.candidates())[files.load(interventions.cohort.FROZEN)["fitted"]]
    idx = spec["runtime"]["anchors"][0]
    cap = spec["runtime"]["audit_examples"]
    all_rows, choices_by_subset = {}, {}
    for regime in ("ordinary", "limited_index"):
        for group, rows in candidates(pools, parent, idx, regime).items():
            sample = rows[:cap]
            exacts = set()
            label = f"{regime}/{group}"
            all_rows[label] = choices = {}
            for n, mode in product(range(len(sample) + 1), ("billing", "full")):
                observed = use_assignment(sample, n, idx, group, parent, regime)
                lower, upper, truth = certify(observed, mode, group)
                exacts.add(truth)
                paid = sum(t.context.baseline - t.context.exact(t.incumbent) for t in observed)
                snapshot_floor = (sum(t.context.opening.price - t.context.baseline for t in observed)
                                  if n == 0 and group == "snapshot" else None)
                choices[f"{n}/{mode}"] = {"tested": len(sample), "true_effect": truth, "sample_excess_cost": paid,
                                           "interval": [lower, upper], "decision": controller.signed((lower, upper)),
                                           "snapshot_floor": snapshot_floor}
            if len(exacts) != 1:
                raise ValueError("The live assignment changed the estimation target")
            if group == "snapshot":
                choices_by_subset[label] = all_assignments(sample, idx, group, parent, regime, next(iter(exacts)))
    return {"design": "Follow-up on first-wave clients from the registered stable receiver. Same entering state and two releases; change factual assignments and retained evidence only. No paid audits.",
            "results": all_rows, "snapshot_all_assignments": choices_by_subset}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    out = evaluate()
    interventions.scope.recorded(OUT, out)
    root = interventions.cohort.writers.ROOT
    paths = [OUT, study.SEAL, review.SEAL, root / "vintage_online_rollback_identifiability.py"]
    checks = {str(p.relative_to(root)): files.sha(p.read_bytes()) for p in paths}
    if args.record:
        interventions.scope.recorded(SEAL, checks)
    elif files.load(SEAL) != checks:
        raise ValueError("Observation-policy sensitivity differs from the pinned result")
    print(f"Verified paid-risk and identifiability in {len(out['results'])} fixed-target cohorts", flush=True)
