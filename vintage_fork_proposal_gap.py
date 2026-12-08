"""Separate unavailable future evidence from rule capacity and candidate selection."""

import argparse
from collections import Counter, defaultdict
from functools import cache
from itertools import product

import vintage_fork_proposal as proposal

files = proposal.files
OUT = proposal.OUT.with_name("vintage_fork_proposal_gap.json")
SEAL = proposal.SEAL.with_name("vintage_fork_proposal_gap_sha256.json")


def observational_limits(rows, fields):
    groups = defaultdict(list)
    for item in rows:
        inputs = tuple(item["fields"][f] for f in fields)
        groups[inputs].append(item["delta"])
    return dict(
        signatures=len(groups),
        ambiguous_signatures=sum(min(d) < 0 < max(d) for d in groups.values()),
        cases_in_ambiguous_signatures=sum(len(d) for d in groups.values() if min(d) < 0 < max(d)),
        instance_oracle=sum(max(0, -item["delta"]) for item in rows),
        observable_oracle=sum(max(0, -sum(d)) for d in groups.values()),
        safe_observable_oracle=sum(-sum(d) for d in groups.values() if max(d) <= 0),
    )


def exact_tree(rows, fields, max_depth, forbid_losses):
    """Retrospective depth constraint, with an optional zero-harm feasibility condition."""
    @cache
    def choose(indices, depth):
        cost = sum(rows[i]["delta"] for i in indices)
        feasible = not forbid_losses or not any(rows[i]["delta"] > 0 for i in indices)
        best = (cost, 0, 1) if feasible and cost < 0 else (0, 0, 0)
        if not depth:
            return best
        for field in fields:
            values = sorted({rows[i]["fields"][field] for i in indices})
            for cutoff in values[:-1]:
                left = tuple(i for i in indices if rows[i]["fields"][field] <= cutoff)
                right = tuple(i for i in indices if rows[i]["fields"][field] > cutoff)
                l_cost, l_splits, l_tree = choose(left, depth - 1)
                r_cost, r_splits, r_tree = choose(right, depth - 1)
                rank = l_cost + r_cost, l_splits + r_splits + 1
                if rank < best[:2]:
                    best = (*rank, {"field": field, "cutoff": cutoff, "le": l_tree, "gt": r_tree})
        return best

    expense, _, tree = choose(tuple(range(len(rows))), max_depth)
    effect = [item["delta"] * proposal.study.learner.act(tree, item["fields"]) for item in rows]
    if sum(effect) != expense or (forbid_losses and any(value > 0 for value in effect)):
        raise ValueError("Retrospective tree objective did not match execution")
    return dict(net_before_training=-expense, harm=sum(value > 0 for value in effect), tree=tree)


def paid_notice_limit(rows, fields, signals, fee):
    """Oracle value of binding public-contract receipts, after charging on each branch."""
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row["fields"][f] for f in fields)].append(row)

    def minimize(bucket, available):
        blind = min(0, sum(item["delta"] for item in bucket))
        best = blind, 0
        for signal in available:
            false, true = ([r for r in bucket if r["fields"][signal] == value] for value in (0, 1))
            if not false or not true:
                continue
            left, right = (minimize(part, tuple(s for s in available if s != signal)) for part in (false, true))
            best = min(best, (left[0] + right[0] + len(bucket) * fee, left[1] + right[1] + len(bucket)))
        return best

    blind = sum(min(0, sum(r["delta"] for r in group)) for group in groups.values())
    bills = [minimize(group, signals) for group in groups.values()]
    return dict(value_after_fees=blind - sum(cost for cost, _ in bills), purchased=sum(count for _, count in bills))


def compare_receivers(report, fit):
    before = report["cases"]["ordinary"]
    after = report["cases"]["higher_regional_tariff"]
    matched = sorted(set(before) & set(after))
    result = {"ordinary": len(before), "higher_regional_tariff": len(after), "matched": len(matched),
              "prefix_changed": sum(before[i]["fields"] != after[i]["fields"] for i in matched),
              "preferred_action_changed": sum((before[i]["delta"] < 0) != (after[i]["delta"] < 0) for i in matched),
              "identical_prefix_opposite_action": sum(before[i]["fields"] == after[i]["fields"] and before[i]["delta"] * after[i]["delta"] < 0 for i in matched)}
    portfolio = {}
    for k, arm in fit["groups"].items():
        chosen = arm["certified_selection"]["choice"]
        selected = arm["trees"].get(chosen, 0)
        changes = Counter()
        for key in matched:
            b, a = before[key], after[key]
            old_choice = proposal.study.learner.act(selected, b["fields"])
            new_choice = proposal.study.learner.act(selected, a["fields"])
            # First change exposure to the tool tariff under the original decision, then change the decision.
            changes.update(changed_actions=int(old_choice != new_choice),
                           cost_from_exposure=old_choice * (a["delta"] - b["delta"]),
                           cost_from_changed_choices=(new_choice - old_choice) * a["delta"])
        portfolio[k] = dict(changes)
    return {**result, "certified_policy_changes": portfolio}


def evaluate():
    report = files.load(proposal.OUT)
    fit = files.load(proposal.FIT)
    fields = tuple(proposal.DEFINITIONS)
    groups = {k: list(rows.values()) for k, rows in report["cases"].items()}
    tariffs = files.load(proposal.PROTOCOL)["receivers"]
    pooled = []
    for regime, items in report["cases"].items():
        for key, item in items.items():
            successor = key.split("/")[0]
            pooled.append({**item, "fields": {**item["fields"], "regional_tariff": tariffs[regime],
                                              "successor_contract": successor, "next_snapshot": int(successor == "cheap"),
                                              "prolonged_outage": int(successor == "prolonged")}})
    result = {}
    for regime, rows in groups.items():
        result[regime] = {
            **observational_limits(rows, fields),
            **{f"depth2_{label}": exact_tree(rows, fields, 2, guard) for label, guard in (("return", False), ("zero_harm", True))},
        }
    pairs = {"live": fields, "tariff": (*fields, "regional_tariff"),
             "hindsight_future": (*fields, "regional_tariff", "successor_contract")}
    pooled_limits = {name: observational_limits(pooled, surface) for name, surface in pairs.items()}
    for mode, guard in product(("live", "tariff"), (False, True)):
        pooled_limits[f"{mode}/depth2/{'zero_harm' if guard else 'return'}"] = exact_tree(pooled, pairs[mode], 2, guard)
    alerts = {}
    for name, signals in {"next_snapshot": ("next_snapshot",), "outage_duration": ("prolonged_outage",),
                          "both_available": ("next_snapshot", "prolonged_outage")}.items():
        alerts[name] = paid_notice_limit(pooled, pairs["tariff"], signals, fee=4)
    revisions = {}
    for group, arm in fit["groups"].items():
        if "/revision_" not in group:
            continue
        baseline = fit["groups"][group.split("/", 1)[0] + "/lifetime"]
        revisions[group] = dict(same_programs=baseline["trees"] == arm["trees"],
                                charged_again=arm["revision_fee"],
                                added_total_review=arm["revision_fee"] + arm["certified_selection"]["paid"] - baseline["certified_selection"]["paid"])
    return {"per_contract": result, "pooled_limits": pooled_limits, "paid_notice_bounds": alerts,
            "matched_tariff_change": compare_receivers(report, fit),
            "revision_comparison": revisions}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    result = evaluate()
    files.save(OUT, result)
    paths = (OUT, proposal.SEAL, proposal.ROOT / "vintage_fork_proposal_gap.py")
    checks = {str(p.relative_to(proposal.ROOT)): files.sha(p.read_bytes()) for p in paths}
    if args.record:
        proposal.study.valuation.interventions.scope.recorded(SEAL, checks)
    elif checks != files.load(SEAL):
        raise ValueError("The proposal gap analysis failed reproducibility checks")
    print("Verified retrospective information and rule-class bounds", flush=True)
