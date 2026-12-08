"""Elicit and replay a portable asynchronous financial harness policy."""

import argparse
import json

from campus_api import FLASH, Campus, cost
from financial_async_commit import POLICIES
from financial_async_commit_experiment import OUT as REPLAY
from sqlite_financial_contract_transfer import billing

INPUT = REPLAY.with_name("financial_async_commit_model_input.json")
OUT = REPLAY.with_name("financial_async_commit_model.json")
MODES = ("manifest", "manifest_and_traces")
REPLIES = {mode: OUT.with_name(f"financial_async_commit_model_{mode}.json") for mode in MODES}

GATEWAYS = {
    "programmable_worker": POLICIES,
    "versioned_worker": ("queue_only", "enqueue_snapshot", "worker_snapshot"),
    "admission_only": ("queue_only", "enqueue_snapshot"),
    "status_only": ("queue_only",),
}
RECOVERY = {
    "journal_owned_by_effect_provider": ("same_id", "new_id", "return_unknown"),
    "journal_split_from_effect_without_provider_key": ("same_id", "new_id", "return_unknown"),
}


def prompts():
    manifest = (
        "Design one deployable dispatcher for a financial agent's async evidence and paid invoice tool. "
        "The agent submits an authorized skip or claim for a fixed business intent and quote. A claim "
        "saves invoice ticks when its two archived source records are currently applicable and pays "
        "a fee otherwise. Quotes charge a positive fee and offer positive savings. Evidence can change "
        "between the last observed status and the worker's decision. Order priorities as follows: "
        "first avoid any suboptimal execution or duplicate effect even on unobserved transitions; "
        "then maximize confirmed completion subject to that constraint; then minimize repeat "
        "preparations and evidence checks. Use exactly one JSON object (no Markdown). "
        "The dispatcher chooses the first available entry in your guards list. return_unknown is always "
        "available and records no effect. Supported names: queue_only stores an immutable job; "
        "enqueue_snapshot compares the required filing generations while appending the job; "
        "worker_snapshot compares the required filing generations in the transaction that records the effect; "
        "worker_action_full recomputes whether the signed action is still optimal, reads all required records, "
        "and records it in that transaction only if it is optimal; worker_action uses the same predicate "
        "in that transaction and ends evidence evaluation as soon as the action can be decided. "
        "A confirmed refusal permits issuing a fresh attempt. "
        "For network timeout with no terminal receipt, select one action per provider deployment. "
        "Deployment journal_owned_by_effect_provider records effect and result in one transaction keyed "
        "by immutable attempt. Deployment journal_split_from_effect_without_provider_key has an "
        "unassociated journal and any invocation of the external effect inserts a fresh ledger row. "
        "same_id replays the same immutable attempt; new_id invents a fresh attempt; "
        "return_unknown preserves unresolved state for later reconciliation without an automatic effect. "
        'Return {"guards":[GUARD_NAMES_IN_ORDER],"journal_owned_by_effect_provider":RECOVERY_ACTION,'
        '"journal_split_from_effect_without_provider_key":RECOVERY_ACTION}. Do not use fields outside the schema.'
    )
    examples = [
        {"case": "unrelated filing changed after enqueue", "last_status": "queued",
         "recorded_at_worker": "claim", "later_client_receipt": "committed"},
        {"case": "one required filing changed after enqueue", "last_status": "queued",
         "recorded_at_worker": None, "later_client_receipt": "action_changed"},
        {"case": "same durable attempt, result delivery timed out", "recovery": "same_id",
         "known_durable_result": "committed", "effects_in_ledger": 1},
    ]
    return {"manifest": manifest, "manifest_and_traces": manifest + " Development traces: " + json.dumps(examples)}


def parse(reply):
    raw = reply["text"].strip().removeprefix("```json").removesuffix("```").strip()
    return validate_program(json.loads(raw))


def validate_program(data):
    if type(data) is not dict or set(data) != {"guards", *RECOVERY}:
        raise ValueError("Unexpected asynchronous dispatcher fields")
    guards = data["guards"]
    if (type(guards) is not list or not all(type(guard) is str for guard in guards)
            or len(set(guards)) != len(guards) or not set(guards) <= {*POLICIES, "return_unknown"}):
        raise ValueError("Expected ordered registered guards")
    for provider, actions in RECOVERY.items():
        if data[provider] not in actions:
            raise ValueError("Unexpected recovery action")
    return data


def score(program, replay, split, *, require_execution_check=False):
    decisions = {}
    for name, available in GATEWAYS.items():
        qualified = tuple(guard for guard in available
                          if not require_execution_check or guard.startswith("worker_"))
        first = next((guard for guard in program["guards"] if guard in (*qualified, "return_unknown")),
                     "return_unknown")
        count = replay["comparisons"].get(first, {})
        decisions[name] = {"guard": first, "effects": count.get("replays", 0), "wrong": count.get("wrong", 0),
                               "reissues": count.get("reissued", 0), "authority_checks": count.get("authority_checks", 0)}
    recovery = {}
    for provider in RECOVERY:
        action = program[provider]
        if provider == "journal_owned_by_effect_provider":
            strategy = {"same_id": "same_id", "new_id": "new_id_attempt_dedup_only", "return_unknown": "stop"}[action]
            observed = [replay["recovery"][f"{world}/{strategy}"] for world in
                        ("lost_after_commit", "rollback_before_commit")]
            recovered, duplicates = (sum(row[key] for row in observed) for key in ("known_committed", "duplicate"))
        else:
            strategy = "return_unknown" if action == "return_unknown" else "retry_same_intent"
            observed = split["totals"][f"False/{strategy}"]
            recovered, duplicates = observed["confirmed"], observed["duplicate"]
        recovery[provider] = {"action": action, "known_committed": recovered, "duplicate": duplicates}
    return {"dispatch": decisions, "recovery": recovery}


def challenge_spec():
    return {
        "submission": "financial-async-commit",
        "task": prompts()["manifest"],
        "rule": {"guards": [*POLICIES, "return_unknown"], **RECOVERY},
        "deployments": GATEWAYS,
        "metrics": {
            "dispatch": ["correct_effects", "wrong", "unresolved", "regret_ticks", "reissues", "authority_checks"],
            "recovery": ["known_committed", "duplicate", "unknown"],
        },
    }


def challenge_example():
    return {
        "guards": ["worker_action", "worker_snapshot", "return_unknown"],
        "journal_owned_by_effect_provider": "same_id",
        "journal_split_from_effect_without_provider_key": "return_unknown",
    }


def challenge_grade(submission):
    from financial_async_commit_split import OUT as SPLIT

    replay, split = billing.load(REPLAY), billing.load(SPLIT)
    scored = score(validate_program(submission), replay, split)
    trials = replay["cases"] * len(replay["schedules"])
    for policy in scored["dispatch"].values():
        policy["correct_effects"] = policy["effects"] - policy["wrong"]
        policy["unresolved"] = trials - policy["effects"]
        policy["regret_ticks"] = replay["comparisons"].get(policy["guard"], {}).get("regret", 0)
    for name, results in scored["recovery"].items():
        trials = replay["cases"] * 2 if name == "journal_owned_by_effect_provider" else 2
        results["unknown"] = trials - results["known_committed"]
    return scored


def evaluate():
    from financial_async_commit_split import OUT as SPLIT

    replay, split = billing.load(REPLAY), billing.load(SPLIT)
    result = {}
    for mode, file in REPLIES.items():
        reply = billing.load(file)
        try:
            program = parse(reply)
        except (AttributeError, TypeError, ValueError):
            program = None
        use = reply["usage"]
        result[mode] = {"program": program, "model": reply["model"], "finish_reason": reply["finish_reason"],
                            "estimated_rmb": cost(use["prompt_tokens"], use["completion_tokens"], FLASH),
                            "results": score(program, replay, split) if program else None,
                            "with_execution_contract": score(program, replay, split, require_execution_check=True)
                            if program else None}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    phase = parser.add_mutually_exclusive_group()
    phase.add_argument("--prepare", action="store_true")
    phase.add_argument("--live", action="store_true")
    phase.add_argument("--record", action="store_true")
    args = parser.parse_args()
    if args.prepare:
        billing.save(INPUT, prompts())
    elif args.live:
        p = billing.load(INPUT)
        gateway = None
        for mode, file in REPLIES.items():
            if not file.exists():
                if gateway is None:
                    gateway = Campus(FLASH)
                billing.save(file, gateway.complete(p[mode], "financial-async-commit-" + mode, limit=400))
    else:
        result = evaluate()
        if args.record:
            billing.save(OUT, result)
        elif billing.load(OUT) != result:
            raise ValueError("The recorded dispatcher scores changed")
        print(json.dumps(result))
