"""Ask Flash to propose a fully specified repair using public catalogue terms."""

import argparse
import json
from collections import Counter

from campus_api import FLASH, Campus, cost
from financial_choice_branch_history import VERSIONS
from financial_choice_branch_transfer import OUT as FROZEN
from financial_choice_catalog_migration import historical_support, policy_support
from financial_choice_catalog_shocks import OUT as ORACLE
from financial_choice_catalog_shocks import SHOCKS, change, selected_offer
from financial_choice_proof import UNKNOWN
from financial_choice_route_transfer import compile_snapshot, save_or_check
from financial_choice_route_transfer_panel import holdout
from financial_choice_rpc_experiment import ROOT
from sqlite_financial_contract_transfer import billing

OUT = ROOT / "financial_choice_catalog_model.json"
INPUT = OUT.with_name(f"{OUT.stem}_input.json")
REPLIES = ROOT / f"{OUT.stem}_replies"
SAMPLE_ORDINALS = (0, 8)
CLASSES = ("none", "budget", "evidence", "policy_class")


def examples(ordinal_sample=SAMPLE_ORDINALS):
    original = billing.load(FROZEN)["layout_results"]
    for snapshot in holdout():
        if ordinal_sample is not None and int(snapshot.name.rsplit("-", 1)[1]) not in ordinal_sample:
            continue
        arms = original[snapshot.name]["arms"]
        policy = [arms[arm]["plan"] for arm in ("fixed", *VERSIONS)]
        focus = selected_offer(arms["complete"]["plan"], snapshot.offers)
        for shock in SHOCKS:
            live = change(snapshot, focus, shock)
            yield snapshot, shock, policy, live


def prompts():
    output = {}
    for snapshot, shock, policy, live in examples():
        data = {"original_catalogue": [p.body for p in snapshot.offers], "current_catalogue": [p.body for p in live],
                "paid_facts": {r: state for r, state in zip(snapshot.quote.required, snapshot.state, strict=True)
                               if state != UNKNOWN}, "caps": snapshot.caps, "quote": snapshot.quote.body,
                "authorized_actions": snapshot.actions, "historical_policies": policy}
        prompt = (
            "A financial agent buys information to certify (for every unseen binary assignment consistent with paid facts) "
            "an action tied for the cheapest total quote. Each alternative costs its cheapest qualifying tier price, "
            "otherwise skip price plus its fee. A tier qualifies when every mandatory role is 1 and the weighted sum "
            "reaches the floor. An aggregate discloses all of its role values and debits each of three caps by its fee. "
            "The historical policies use the original catalogue and define the required set of compatible worlds where "
            "at least one historical policy can prove a cheapest authorized action. Find a policy over the CURRENT catalogue "
            "that settles every such world. A policy may be two fixed purchases or may choose its second purchase by "
            "one binary role disclosed by the first purchase. Stop as soon as a cheapest authorized action is certified. "
            "If needed use the smallest equal top-up to all three caps. Classify as none (no extra ticks), budget "
            "(some extra ticks can restore success), evidence (even all current roles are insufficient), or policy_class "
            "(all roles suffice but two purchases cannot preserve all old successes). Reply in one JSON object only, "
            "with keys barrier, top_up, policy. For evidence/policy_class set top_up and policy to null. For none/budget "
            'give integer top_up and policy as {"fixed":[PRODUCT,...]} or '
            '{"first":PRODUCT,"condition":ROLE,"no":PRODUCT_OR_NULL,"yes":PRODUCT_OR_NULL}. '
            "In the quote, tier weights follow required role order. Input: " + json.dumps(data, separators=(",", ":"))
        )
        output[f"{snapshot.name}-{shock}"] = prompt
    return output


def judge(snapshot, shock, history, live, reply, oracle):
    try:
        proposed = json.loads(reply)
    except (ValueError, TypeError):
        return {"status": "format"}
    if not isinstance(proposed, dict) or proposed.get("barrier") not in CLASSES:
        return {"status": "format"}
    kind = proposed["barrier"]
    correct = kind == oracle["barrier"]
    result = {"status": "diagnosis", "diagnosis": kind, "correct_barrier": correct,
              "exact_barrier": oracle["barrier"], "exact_top_up": oracle["additional_limit"]}
    if kind not in ("none", "budget"):
        return result
    delta, plan = proposed.get("top_up"), proposed.get("policy")
    if type(delta) is not int or not 0 <= delta <= 16 or (delta == 0) != (kind == "none"):
        return dict(result, status="invalid_budget")
    planner = compile_snapshot(snapshot)
    prefix = tuple(r for r, bit in zip(snapshot.quote.required, snapshot.state, strict=True) if bit != UNKNOWN)
    protected = historical_support(planner, snapshot.offers, history, min(snapshot.caps), prefix)
    try:
        support = policy_support(planner, plan, {p.name: p for p in live}, min(snapshot.caps) + delta)
    except ValueError:
        return dict(result, status="invalid_policy")
    missing = planner.count(planner.diagram.intersect(protected, planner.diagram.negate(support)))
    return dict(result, status="certified" if missing == 0 else "regression", proposed_top_up=delta,
                minimum=correct and delta == (oracle["additional_limit"] or 0), covered=planner.count(support),
                historical_loss=missing)


def evaluate():
    frozen = billing.load(INPUT)
    if frozen != prompts():
        raise ValueError("The frozen model inputs changed")
    oracle = billing.load(ORACLE)["layouts"]
    rows, total = {}, Counter()
    amount = 0.0
    for snapshot, shock, history, live in examples():
        name = f"{snapshot.name}-{shock}"
        response = billing.load(REPLIES / f"{name}.json")
        use = response["usage"]
        amount += cost(use["prompt_tokens"], use["completion_tokens"], FLASH)
        result = judge(snapshot, shock, history, live, response["text"], oracle[snapshot.name][shock])
        rows[name] = result
        total[result["status"]] += 1
        total.update(cases=1, correct_barrier=bool(result.get("correct_barrier")),
                     minimum_and_certified=result["status"] == "certified" and result["minimum"])
    return {"summary": total, "cases": rows, "estimated_rmb": amount}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--prepare", action="store_true")
    group.add_argument("--live", action="store_true")
    group.add_argument("--record", action="store_true")
    args = parser.parse_args()
    if args.prepare:
        save_or_check(INPUT, prompts(), True)
    elif args.live:
        REPLIES.mkdir(exist_ok=True)
        model = None
        for name, prompt in billing.load(INPUT).items():
            path = REPLIES / f"{name}.json"
            if not path.exists():
                if model is None:
                    model = Campus(FLASH)
                billing.save(path, model.complete(prompt, f"catalogue-shock-{name}", limit=360))
    else:
        report = evaluate()
        save_or_check(OUT, report, args.record)
        print(json.dumps(report["summary"]))
