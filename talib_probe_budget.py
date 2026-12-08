"""Measure cost-limited verification of previously calibrated TA-Lib bindings."""

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import probe_decision as planner
import talib_probe_fixture as fixture
import talib_state_replay as native
from campus_api import Campus, FLASH
from native_route_bench import OUT as RESULTS
from scope_evidence_discovery import decode_payload
from scope_experiment import FlashBank
from talib_binding_revalidation import PRIOR_VERSION

OUT = RESULTS / "talib_probe_budget.json"
ARCHIVE = RESULTS / "talib_probe_responses.jsonl"
METHODS = (
    ("closed", "exact"),
    ("envelope", "exact"),
    ("boundary_controls", "exact"),
    ("guarded", "exact"),
    ("guarded", "entropy"),
    ("guarded", "greedy"),
    ("guarded", "fixed"),
    ("guarded", "audit_first"),
)
BUDGETS = (1, 2, 4, 5, 6, 7, 8)


def costs_for(view, audit_cost):
    costs = {f"{view}:{target}": 1 for target in native.CALLS}
    if view == "support":
        costs.update(
            {panel: len(members) for panel, members in fixture.BINARY_PANELS.items()}
        )
    if audit_cost is not None:
        costs[planner.AUDIT] = audit_cost
    return costs


def get_problems(data, view, audit_cost, allow=1, deny=1):
    training = data["versions"][PRIOR_VERSION]["training"]
    costs = costs_for(view, audit_cost)
    configured = {}
    for requested, legacy in data["legacy_destinations"].items():
        models = [
            {**row, "decision": fixture.state_label(row["profile"], requested, legacy)}
            for row in training
        ]
        approvals = {
            row["observations"][planner.AUDIT]: row["decision"]
            for row in models
            if row["decision"] in fixture.APPROVED
        }
        for variant in ("closed", "envelope", "boundary_controls", "guarded"):
            selected = models
            if variant == "closed":
                selected = [
                    row for row in models if row["decision"] in fixture.APPROVED
                ]
            if variant == "boundary_controls":
                amount = native.CALIBRATION_AMOUNT
                both = {requested: amount, legacy: amount}
                selected = [
                    row
                    for row in models
                    if row["decision"] in fixture.APPROVED
                    or row["profile"] in ({}, both)
                ]
            weights = (
                [1] * len(selected)
                if variant == "closed"
                else planner.class_weights(selected, allow, deny)
            )
            configured[requested, variant] = planner.DecisionProblem(
                selected,
                costs,
                approvals,
                weights,
                require_audit=variant in ("boundary_controls", "guarded"),
            )
    return configured


def accumulate(result, actual, counts):
    decision = result["declaration"]
    correct = decision == actual
    approved = actual != planner.HOLD
    counts.update(
        cases=1,
        correct=correct,
        spent=result["spent"],
        audits=result["audit"],
        approved_cases=approved,
        correct_authorizations=approved and correct,
        false_authorizations=decision != planner.HOLD and not correct,
        true_withholds=not approved and correct,
        evidenced_withholds=not approved
        and correct
        and (result["audit"] or not result["viable_approvals"]),
        abstained_known=approved and decision == planner.HOLD,
    )


def certified_score(problem, world, budget, choose):
    return problem.play(world, budget, choose)


def exact_benchmark(data, view, audit_cost, budgets, variants=METHODS, allow=1, deny=1):
    problems = get_problems(data, view, audit_cost, allow, deny)
    summary = {}
    examples = []
    for budget in budgets:
        for variant, method in variants:
            for release, table in data["versions"].items():
                for trial in table["trials"]:
                    asked = trial["requested"]
                    legacy = data["legacy_destinations"][asked]
                    problem = problems[asked, variant]
                    prescribed = tuple(f"{view}:{target}" for target in (asked, legacy))
                    result = certified_score(
                        problem,
                        trial,
                        budget,
                        lambda s, b, o: problem.step(method, s, b, o, prescribed),
                    )
                    for stratum in grouped(trial):
                        key = f"{budget}/{variant}/{method}/{stratum}"
                        accumulate(
                            result,
                            trial["decision"],
                            summary.setdefault(key, Counter()),
                        )
                    if (
                        release == "0.8.3"
                        and trial["instrument"] == "MSFT"
                        and asked == "RSI"
                    ):
                        examples.append(
                            {
                                "budget": budget,
                                "guard": variant,
                                "selector": method,
                                "kind": trial["kind"],
                                "expected": trial["decision"],
                                **result,
                            }
                        )
    training = {}
    for (asked, variant), problem in problems.items():
        training[f"{asked}/{variant}"] = {
            str(budget): {
                "correct_weight": outcome[0],
                "cost_weight": outcome[1],
                "first": outcome[2],
                "total_weight": problem.mass(problem.initial),
            }
            for budget in budgets
            if (outcome := problem.optimal(problem.initial, budget))
        }
    return {"summary": summary, "examples": examples, "training_optimum": training}


def grouped(world):
    yield "all"
    if world["kind"] == "upstream":
        yield "upstream"
    elif world["kind"].startswith("unseen"):
        yield "new_profile"
    else:
        yield "represented_controls"
    if world["kind"].startswith("unseen_extra"):
        yield "unseen_extra"


def observational_limits(data):
    matched = []
    for release, bundle in data["versions"].items():
        index = {
            (row["instrument"], row["requested"], row["kind"]): row
            for row in bundle["trials"]
        }
        for row in bundle["trials"]:
            if row["kind"] != "upstream":
                continue
            extra = index[
                row["instrument"],
                row["requested"],
                f"unseen_extra_on_{row['decision']}",
            ]
            differences = [
                probe
                for probe, value in row["observations"].items()
                if value != extra["observations"][probe]
            ]
            matched.append(
                {
                    "version": release,
                    "instrument": row["instrument"],
                    "requested": row["requested"],
                    "approved": row["profile"],
                    "extra_write": extra["profile"],
                    "distinguishing_probes": differences,
                }
            )
    return {
        "pairs": len(matched),
        "identical_public_surfaces": sum(
            set(row["distinguishing_probes"]) <= {planner.AUDIT} for row in matched
        ),
        "distinguished_by_audit": sum(
            planner.AUDIT in row["distinguishing_probes"] for row in matched
        ),
        "tracks": matched,
    }


def release_scope(data):
    """Compare authorization of an entire write with reuse of one declared series."""
    catalog = json.loads(native.OUT.read_text())[PRIOR_VERSION]["training"]["AAPL"]
    report = {}
    for bundle in data["versions"].values():
        for trial in bundle["trials"]:
            requested = trial["requested"]
            actual = trial["observations"][f"series:{requested}"]
            admissible = actual == trial["expected_target_series"]
            profile = trial["profile"]
            wanted = {requested: native.CALIBRATION_AMOUNT}
            projections = {
                "scoped_read": catalog["scope"][requested],
                "latest_learned_scope": catalog["latest_scope"][requested],
            }
            outcomes = {"full_read": (profile == wanted, bundle["audit_field_count"])}
            for method, keys in projections.items():
                accepted = all(
                    profile.get(key, 0) == wanted.get(key, 0) for key in keys
                )
                outcomes[method] = (accepted, len(keys))
            for method, (accepted, field_count) in outcomes.items():
                for stratum in grouped(trial):
                    key = f"{method}/{stratum}"
                    report.setdefault(key, Counter()).update(
                        cases=1,
                        eligible=admissible,
                        authorized=accepted,
                        correct=accepted and admissible,
                        false_authorizations=accepted and not admissible,
                        missed_reuses=admissible and not accepted,
                        total_state_fields=field_count,
                    )
    return report


def choice_prompt(problem, requested, legacy, states, balance, obs, mode):
    allowed = {
        name: cost
        for name, cost in problem.costs.items()
        if cost <= balance and name not in obs
    }
    state = {
        "requested_setting": requested,
        "old_misdirected_setting": legacy,
        "configured_amount": native.CALIBRATION_AMOUNT,
        "remaining_cost_units": balance,
        "observed": obs,
        "affordable_probes": allowed,
    }
    if mode != "raw":
        rows = {}
        for probe in problem.informative_probes(states, balance):
            rows[probe] = {
                "positive_candidates": sum(
                    problem.models[n]["decision"] != planner.HOLD for n in states
                ),
                "possible_outcome_counts": sorted(
                    len(group) for group in problem.partitions(states, probe).values()
                ),
                "branches_excluding_every_approved_write": sum(
                    all(problem.models[i]["decision"] == planner.HOLD for i in group)
                    for group in problem.partitions(states, probe).values()
                ),
            }
        state["prior_outcome_partitions"] = rows
    if mode == "reserve":
        state["spendable_while_preserving_audit"] = (
            balance - problem.costs[planner.AUDIT]
        )
        state["budget_note"] = (
            "If a cheap probe costs more than this amount, a positive authorization "
            "will become unaffordable even if it remains plausible."
        )
    return (
        "You choose a diagnostic for a versioned financial library after a write. "
        "A support probe compares the same indicator on the same prices before and "
        "after the write and reports whether its valid output interval changed. A panel "
        "does this for several indicators. audit-c is the authenticated complete C "
        "settings read; a positive authorization requires that audit. A cheap observation "
        "can avoid an audit if it rules out both approved writes. Spend as little as "
        "possible while obtaining a correct current/legacy authorization or holding an "
        "unrecognized write. Probe cost is in the table. Return exactly "
        '{"probe":"one allowed name"} or {"stop":true}.\n'
        + json.dumps(state, sort_keys=True)
    )


def enforce_audit_reserve(costs, balance, proposed):
    """Keep the independent read affordable while an approved binding remains possible."""
    audit_cost = costs[planner.AUDIT]
    if balance < audit_cost:
        return None
    if not isinstance(proposed, str) or proposed not in costs:
        return planner.AUDIT
    if proposed != planner.AUDIT and costs[proposed] > balance - audit_cost:
        return planner.AUDIT
    return proposed


def model_episode(bank, problem, trial, legacy, budget, mode):
    billing = []
    forced = []

    def select(states, balance, observed):
        enforce = mode == "enforced_reserve"
        audit_cost = problem.costs[planner.AUDIT]
        if enforce and balance == audit_cost:
            forced.append("exact_reserve")
            return planner.AUDIT
        prompt = choice_prompt(
            problem,
            trial["requested"],
            legacy,
            states,
            balance,
            observed,
            "raw" if enforce else mode,
        )
        packet = bank.get(prompt)
        billing.append(packet["billing_id"])
        proposed = decode_payload(packet["text"]).get("probe")
        if enforce:
            if isinstance(proposed, str) and proposed in observed:
                proposed = None
            selected = enforce_audit_reserve(problem.costs, balance, proposed)
            if selected == planner.AUDIT and selected != proposed:
                forced.append("would_spend_reserve")
            return selected
        return proposed

    return certified_score(problem, trial, budget, select) | {
        "billing": billing,
        "forced_audits": forced,
    }


def call_models(data, live):
    problems = get_problems(data, "support", 5)
    bank = FlashBank(
        Campus(FLASH) if live else None,
        cache_path=ARCHIVE,
        label="talib_probe_budget",
        ordinary_limit=140,
    )
    selected = (
        "upstream",
        "no_write",
        "extra_visible_write",
        "unseen_extra_on_current",
    )
    jobs = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        for release in ("0.7.1", "0.8.3"):
            for trial in data["versions"][release]["trials"]:
                if trial["instrument"] != "MSFT" or trial["kind"] not in selected:
                    continue
                asked = trial["requested"]
                for budget in (5, 7):
                    for mode in (
                        "raw",
                        "partition_summary",
                        "reserve",
                        "enforced_reserve",
                    ):
                        job = pool.submit(
                            model_episode,
                            bank,
                            problems[asked, "guarded"],
                            trial,
                            data["legacy_destinations"][asked],
                            budget,
                            mode,
                        )
                        jobs.append((release, trial, budget, mode, job))
    tracks, summary = [], {}
    for release, trial, budget, route, job in jobs:
        output = job.result()
        tracks.append(
            {
                "release": release,
                "requested": trial["requested"],
                "kind": trial["kind"],
                "budget": budget,
                "method": route,
                "expected": trial["decision"],
                **output,
            }
        )
        for stratum in grouped(trial):
            key = f"{budget}/{route}/{stratum}"
            counts = summary.setdefault(key, Counter())
            accumulate(output, trial["decision"], counts)
            counts.update(
                model_calls=len(output["billing"]),
                forced_audits=len(output["forced_audits"]),
            )
    return {
        "summary": summary,
        "tracks": tracks,
        "unique_responses": len({rid for track in tracks for rid in track["billing"]}),
    }


def run(live=False, with_model=True):
    data = json.loads(fixture.OUT.read_text())
    limited = (("guarded", "exact"), ("guarded", "audit_first"))
    findings = {
        "observational_limits": observational_limits(data),
        "release_scope": release_scope(data),
        "support": exact_benchmark(data, "support", 5, BUDGETS),
        "latest": exact_benchmark(data, "latest", 5, (2, 5, 7), limited),
        "audit_cost": {
            str(cost): exact_benchmark(data, "support", cost, (cost, cost + 2), limited)
            for cost in (3, 7)
        },
        "higher_approved_prevalence": exact_benchmark(
            data,
            "support",
            5,
            (5, 7),
            limited,
            allow=3,
            deny=1,
        ),
        "lower_approved_prevalence": exact_benchmark(
            data, "support", 5, (5, 6, 7, 8), METHODS, allow=1, deny=7
        ),
        "no_independent_audit": exact_benchmark(
            data,
            "support",
            None,
            (2, 6, 10, 20),
            (("closed", "exact"), ("envelope", "exact"), ("guarded", "exact")),
        ),
    }
    if with_model:
        findings["model"] = call_models(data, live)
    OUT.write_text(json.dumps(findings, sort_keys=True, indent=2) + "\n")
    print("Completed cost-bounded TA-Lib probe comparisons", flush=True)
    return findings


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--deterministic-only", action="store_true")
    args = parser.parse_args()
    run(live=args.live, with_model=not args.deterministic_only)
