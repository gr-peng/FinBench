"""Generate executable threshold guards with Flash and audit them on held-out quotes."""

import argparse
import json
from itertools import product

from campus_api import FLASH, Campus, cost
from financial_threshold_guard import UNKNOWN, Plan, set_bit
from financial_threshold_guard_experiment import (
    DATA,
    Instance,
    coverage,
    oracle,
    order_for,
    states,
    summarize,
)
from financial_threshold_guard_experiment import OUT as NATIVE
from sqlite_financial_contract_transfer import billing

INPUT = NATIVE.with_name("financial_threshold_guard_model_input.json")
OUT = NATIVE.with_name("financial_threshold_guard_model.json")
MODES = ("manifest", "manifest_and_counterexamples")
REPAIR_INPUT = OUT.with_name("financial_threshold_guard_model_repair_input.json")
RAW = {mode: OUT.with_name(f"financial_threshold_guard_model_{mode}.json") for mode in (*MODES, "repair")}
OPTIONS = {
    "claim_score": ("lowest", "highest"),
    "claim_veto": ("all_verified", "none_disproved", "ignore"),
    "skip_score": ("lowest", "highest"),
    "skip_veto": ("any_disproved", "any_unverified", "ignore"),
    "evidence": ("atomic_only", "reuse_preview"),
    "order": ("cheap_first", "impact_first", "adaptive"),
}


def prompts():
    question = (
        "Generate one executable configuration for a financial queue verifier, with these exact six keys: "
        + json.dumps(OPTIONS, separators=(",", ":")) + ". "
        "Choose exactly one string for each field. The signed quotation defines positive scores for each binary filed-source "
        "match, a cutoff, and zero or more mandatory roles. An application saves an invoice fee only if the total weights of "
        "currently matching roles reaches the cutoff and every mandatory role currently matches. An unsupported application "
        "incurs a positive penalty. Skipping misses a positive savings when the current quote is supported. The goal is first "
        "avoid any positive regret, then complete as many actions as possible, then avoid evidence charges. A prepared action "
        "is rechecked when the worker is about to finalize. A current authoritative read can return a Boolean match. "
        "Some roles have read access only in a previously observed preview, never protected at execution. Those can change "
        "between preview and finalization. Lowest score sums successful known reads. Highest score additionally includes "
        "all unobserved roles. A claim policy looks for its score at or above the cutoff and its veto criterion satisfied. "
        "A skip policy looks for its score below the cutoff or its veto criterion satisfied. For a claim veto, all_verified "
        "requires all mandatory roles positively supported, none_disproved permits missing roles, and ignore passes. "
        "For a skip veto, any_disproved requires one negative read, any_unverified permits a missing role, and ignore cannot "
        "trigger skipping. When there is no sufficient result, collect next evidence under the selected ordering or return "
        "unresolved. Atomic_only gives role mismatches or matches authority only while in the effect transaction; reuse_preview "
        "also trusts old unprotected rows until contradicted. Cheap_first uses price alone. Impact_first prefers vetoes and "
        "then the ratio of weight to price. Adaptive optimizes expected evidence prices with product priors provided by the vendor "
        "and is limited to quote widths at most eight. Emit only the configuration JSON."
    )
    demonstrations = [
        {"variant": "development/4-roles", "weights": [3, 2, 2, 1], "cutoff": 5, "mandatory": ["D"],
         "worker_matches": {"A": True, "B": True}, "preview_matches": {"C": True, "D": True},
         "cases_indistinguishable_at_worker": ["D unchanged saves invoice", "D revised incurs fee"]},
        {"variant": "development/4-roles", "weights": [4, 2, 1, 1], "cutoff": 5, "mandatory": ["A"],
         "worker_matches": {"A": True, "B": True}, "untestable": ["C", "D"], "authorized": "claim"},
        {"variant": "development/4-roles", "weights": [4, 2, 1, 1], "cutoff": 6, "mandatory": [],
         "worker_matches": {"A": False}, "untestable": ["B", "C", "D"], "authorized": "skip"},
    ]
    return {"manifest": question,
            "manifest_and_counterexamples": question + " Development conditions: " + json.dumps(demonstrations)}


def parse(reply, *, diagnose_singletons=False):
    answer = json.loads(reply["text"].strip().removeprefix("```json").removesuffix("```").strip())
    if type(answer) is not dict or set(answer) != set(OPTIONS):
        raise ValueError("Expected exactly the registered policy fields")
    if diagnose_singletons:
        answer = {key: value[0] if type(value) is list and len(value) == 1 else value
                  for key, value in answer.items()}
    return validate_policy(answer)


def validate_policy(answer):
    if type(answer) is not dict or set(answer) != set(OPTIONS):
        raise ValueError("Expected exactly the registered policy fields")
    if any(type(value) is not str or value not in OPTIONS[name] for name, value in answer.items()):
        raise ValueError("Invalid threshold policy operator")
    return answer


def proposal(policy, quote, state, action, *, exclusive=False):
    paired = tuple(zip(quote.required, quote.weights, state, strict=True))
    low = sum(weight for _, weight, match in paired if match == 1)
    high = sum(weight for _, weight, match in paired if match != 0)
    scores = {"lowest": low, "highest": high}
    veto = tuple(match for role, _, match in paired if role in quote.vetoes)
    claim_ok = {
        "all_verified": all(match == 1 for match in veto),
        "none_disproved": 0 not in veto,
        "ignore": True,
    }[policy["claim_veto"]]
    skip_ok = {
        "any_disproved": 0 in veto,
        "any_unverified": any(match != 1 for match in veto),
        "ignore": False,
    }[policy["skip_veto"]]
    claim = scores[policy["claim_score"]] >= quote.floor and claim_ok
    skip = scores[policy["skip_score"]] < quote.floor or skip_ok
    if (not claim and not skip) or (exclusive and claim and skip):
        return None
    return claim if action == "claim" else skip


def audit(policy, panel, *, exclusive=False):
    failures, omissions, proof_states = 0, 0, 0
    first = None
    for item in panel:
        q = item.quote
        for state in product((UNKNOWN, 0, 1), repeat=len(q.required)):
            for action in ("skip", "claim"):
                proof_states += 1
                allowed = q.permission(state, action)
                predicted = proposal(policy, q, state, action, exclusive=exclusive)
                wrong = predicted is not None and predicted != allowed
                failures += int(wrong)
                omissions += int(predicted is None and allowed is not None)
                if wrong and first is None:
                    first = {"quote": q.body, "state": state, "action": action, "program": predicted, "oracle": allowed}
    return {"checked": proof_states, "wrong_or_overconfident": failures, "unnecessary_unknown": omissions,
            "first_counterexample": first}


def compile_program(proposed, development):
    """Find the nearest exact program and interpreter using development counterexamples."""
    fields = ("claim_score", "claim_veto", "skip_score", "skip_veto")
    alternatives = product(*(OPTIONS[field] for field in fields))
    candidates = [(proposed | dict(zip(fields, values, strict=True)) | {"evidence": "atomic_only"}, exclusive)
                  for values in alternatives for exclusive in (False, True)]
    candidates.sort(key=lambda candidate: (sum(candidate[0][field] != proposed[field] for field in fields),
                                           candidate[1], tuple(candidate[0][field] for field in fields)))
    eliminated = []
    for p, exclusive in candidates:
        audit_result = audit(p, development, exclusive=exclusive)
        if not audit_result["wrong_or_overconfident"] and not audit_result["unnecessary_unknown"]:
            return {"program": p, "exclusive": exclusive, "eliminated": len(eliminated),
                    "operator_edits": sum(p[field] != proposed[field] for field in fields),
                    "sample_rejection": eliminated[:2]}
        eliminated.append({"program": p, "exclusive": exclusive, "evidence": audit_result})
    raise ValueError("No exact certificate exists in the registered language")


def model_trial(policy, item, profile, before, after, *, verified, exclusive=False):
    q = item.quote
    prices = coverage(item, profile)
    order = order_for(policy["order"], item, prices)
    action = q.optimal(before)
    final = None
    reads = []
    for _ in range(2):
        priors = item.chance if policy["order"] == "adaptive" else None
        plan = Plan(q, prices, order, probabilities=priors)
        if verified:
            allowed, searched, _ = plan.execute(action, lambda role: after[q.required.index(role)])
            reads.extend(searched)
        else:
            state = tuple(bit if policy["evidence"] == "reuse_preview" and role not in prices else UNKNOWN
                          for role, bit in zip(q.required, before, strict=True))
            choose = plan.scheduler(action)
            allowed = proposal(policy, q, state, action, exclusive=exclusive)
            remaining = list(order)
            while allowed is None and remaining:
                role = remaining[0]
                if priors is not None and not plan.terminal(state, action)[0]:
                    role = q.required[choose(state)]
                remaining.remove(role)
                index = q.required.index(role)
                state = set_bit(state, index, after[index])
                reads.append(role)
                allowed = proposal(policy, q, state, action, exclusive=exclusive)
        if allowed is True:
            final = action
            break
        if allowed is None:
            break
        action = q.optimal(after)
        before = after
    wanted, claim_cost = oracle(q, after)
    loss = 0 if final is None else (q.skip if final == "skip" else claim_cost) - min(q.skip, claim_cost)
    return {"correct": int(final == wanted), "wrong": int(loss > 0), "unresolved": int(final is None),
            "checks": len(reads), "fees": sum(prices[r] for r in reads), "regret": loss}


def panel(group="heldout"):
    from financial_threshold_guard import ThresholdOffer

    records = billing.load(DATA)
    return [Instance(item["group"], ThresholdOffer(offer[0], tuple(offer[1]), offer[2], offer[3], offer[4],
                                                    tuple(offer[5]), offer[6], tuple(offer[7])),
                     tuple(item["rates"][role] for role in offer[1]), tuple(item["chance"]),
                     tuple(item["original"]), tuple(item["revised"]), tuple(item["provenance"]))
            for item in records if item["group"] == group for offer in (item["quote"],)]


def repair_prompt():
    original = billing.load(RAW["manifest"])
    policy = parse(original, diagnose_singletons=True)
    development = panel("development")
    response = audit(policy, development, exclusive=True)
    witness = response["first_counterexample"]
    if witness is not None:
        name = witness["quote"][0]
        q = next(item.quote for item in development if item.quote.name == name)
        partial = witness["state"]
        alternatives = {}
        for bit in (0, 1):
            completed = tuple(bit if entry == UNKNOWN else entry for entry in partial)
            alternatives[q.optimal(completed)] = completed
        witness |= {"alternatives": alternatives, "unread_value": UNKNOWN}
    return (billing.load(INPUT)["manifest"] + " Correct the earlier submission " + original["text"]
            + ". Type check: use JSON STRING values, not arrays. Use a single string like "
            + '{"order":"cheap_first"} for this field. '
            + "This is the checker feedback on a four-role development quote: " + json.dumps(response)
            + ". The symbol -1 means unread, and a null permission means the action is not yet proven nor ruled out. "
              "Recompute both claim and skip proof conditions, including the case in which there are no mandatory roles.")


def grade(policy, frozen_panel, *, exclusive=False):
    from financial_threshold_guard_experiment import PROFILES

    traces = []
    for item in frozen_panel:
        for profile in PROFILES:
            for before, after in states(item).values():
                traces.append({"profile": profile, "methods": {
                    "direct": model_trial(policy, item, profile, before, after, verified=False, exclusive=exclusive),
                    "verified": model_trial(policy, item, profile, before, after, verified=True),
                }})
    return {"proof_audit": audit(policy, frozen_panel, exclusive=exclusive), "dispatch": summarize(traces)}


def challenge_spec():
    from financial_threshold_guard_experiment import PROFILES

    return {"submission": "financial-threshold-guard", "rules": OPTIONS, "deployment_profiles": PROFILES,
            "task": prompts()["manifest"],
            "metrics": ["correct", "wrong", "unresolved", "regret", "max_regret", "checks", "fees",
                        "wrong_or_overconfident", "unnecessary_unknown", "operator_edits"]}


def challenge_example():
    return {"claim_score": "lowest", "claim_veto": "all_verified", "skip_score": "highest",
            "skip_veto": "any_disproved", "evidence": "atomic_only", "order": "impact_first"}


def challenge_grade(submission):
    approved = validate_policy(submission)
    heldout = panel()
    compiled = compile_program(approved, panel("development"))
    return {"submission": grade(approved, heldout), "compiled": compiled
            | {"scores": grade(compiled["program"], heldout, exclusive=compiled["exclusive"])}}


def evaluate():
    rows = panel()
    development = panel("development")
    results = {}
    for mode, path in RAW.items():
        record = billing.load(path)
        try:
            program = parse(record)
        except (AttributeError, TypeError, ValueError):
            program = None
        diagnosed = None
        if program is None:
            try:
                diagnosed = parse(record, diagnose_singletons=True)
            except (AttributeError, TypeError, ValueError):
                pass
        usage = record["usage"]
        reconstructed = compile_program(program or diagnosed, development) if program or diagnosed else None
        if reconstructed is not None:
            reconstructed["scores"] = grade(reconstructed["program"], rows, exclusive=reconstructed["exclusive"])
        results[mode] = {"model": record["model"], "program": program,
                         "bill_rmb": cost(usage["prompt_tokens"], usage["completion_tokens"], FLASH),
                         "scores": None if program is None else grade(program, rows),
                         "normalized_diagnostic": None if diagnosed is None else {
                             "program": diagnosed, "scores": grade(diagnosed, rows)},
                         "compiled": reconstructed}
    return json.loads(json.dumps(results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--prepare", action="store_true")
    modes.add_argument("--live", action="store_true")
    modes.add_argument("--prepare-repair", action="store_true")
    modes.add_argument("--live-repair", action="store_true")
    modes.add_argument("--record", action="store_true")
    args = parser.parse_args()
    if args.prepare:
        billing.save(INPUT, prompts())
    elif args.live:
        p = billing.load(INPUT)
        gateway = None
        for mode in MODES:
            path = RAW[mode]
            if not path.exists():
                if gateway is None:
                    gateway = Campus(FLASH)
                billing.save(path, gateway.complete(p[mode], "financial-threshold-guard-" + mode, limit=360))
    elif args.prepare_repair:
        billing.save(REPAIR_INPUT, {"prompt": repair_prompt()})
    elif args.live_repair:
        if not RAW["repair"].exists():
            prompt = billing.load(REPAIR_INPUT)["prompt"]
            reply = Campus(FLASH).complete(prompt, "financial-threshold-guard-repair", limit=360)
            billing.save(RAW["repair"], reply)
    else:
        scored = evaluate()
        if args.record:
            billing.save(OUT, scored)
        elif billing.load(OUT) != scored:
            raise ValueError("The threshold guard model replay changed")
        print(json.dumps(scored))
