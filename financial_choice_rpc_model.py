"""Elicit a portable alternative-quote harness policy and execute it over JSON-RPC."""

import argparse
import json

from campus_api import FLASH, Campus, cost
from financial_choice_proof import UNKNOWN, Certificate, endpoints, interval_permission
from financial_choice_rpc_experiment import OUT as REPLAY
from financial_choice_rpc_experiment import panels, run
from financial_choice_rpc_recovery import OUT as RECOVERY
from sqlite_financial_contract_transfer import billing

OUT = REPLAY.with_name("financial_choice_rpc_model.json")
INPUT = OUT.with_name("financial_choice_rpc_model_input.json")
MODES = ("manifest", "paired_traces")
REPLIES = {mode: OUT.with_name(f"financial_choice_rpc_model_{mode}.json") for mode in MODES}
OPTIONS = {
    "confirmation": ("joint", "interval", "corners", "complete_scope"),
    "read_order": ("impact", "cheap", "listed"),
    "lost_reply": ("same_attempt", "leave_unknown"),
    "schema_changed": ("reacquire_signed_mapping", "reuse_old_mapping"),
}


def development():
    verified = panels()["development"]
    result = []
    for bundle in (verified[0], verified[1]):
        quote = bundle.quote
        state = (1,) + (UNKNOWN,) * (len(quote.required) - 1)
        mixed = (1, 0, 1, 1) + (0,) * (len(quote.required) - 4)
        lower, upper = endpoints(quote, state)
        result.append({"terms": quote.body, "known": state, "low": lower, "high": upper,
                       "mixed_world": mixed, "mixed_prices": quote.prices(mixed),
                       "selected_action": "fund_a", "marginal_interval_resolved":
                       interval_permission(quote, "fund_a", state),
                       "maximum_extra_invoice": Certificate(quote).worst_regret("fund_a", state)})
    return result


def prompts():
    base = (
        "Return one compact JSON object specifying a reusable harness for two independent quote-tool processes. "
        "One logs invoice states with string names, the other uses numerical allocation states, and a provider can restart "
        "with a new dialect under the same pinned key and durable pending job. Eligible discount tiers can overlap across "
        "offers. A claim uses the lowest qualifying price among its tiers; if none qualify, the tool charges its failure fee "
        "plus the no-action price. The read interface is certified only for named roles inside the effect transaction. "
        "An unprotected role may change after the last preview. A stage acknowledgement is not an effect. Score first on "
        "avoiding any positive extra invoice and repeated effect, then on number of correct confirmed effects, then charges. "
        "Choose confirmation joint to compare all prices on each same completion of the unknown roles, interval to compare "
        "their separately bounded ranges, corners to compare only the all-unknown-false and all-unknown-true prices, or "
        "complete_scope to require a current read for every quoted role before dispatch. Read order impact prefers a signed "
        "role's tier involvement per price, cheap prioritizes price, listed preserves field order. After transport loss "
        "same_attempt retries the original opaque signed ticket and polls its durable result. leave_unknown refrains. "
        "When the wire dialect changes, reacquire_signed_mapping obtains an authenticated method and effect-state map bound "
        "to the quote. reuse_old_mapping sends the old methods and parses the old response codes. Use exactly the listed "
        "fields with one JSON string value each. Allowed fields and values: " + json.dumps(OPTIONS, separators=(",", ":"))
    )
    return {"manifest": base, "paired_traces": base + " Distinct four-role development examples: "
            + json.dumps(development(), separators=(",", ":"))}


def validate(answer):
    if type(answer) is not dict or set(answer) != set(OPTIONS) or any(
        type(value) is not str or value not in OPTIONS[name] for name, value in answer.items()
    ):
        raise ValueError("Unexpected harness policy")
    return answer


def parse(reply):
    value = reply["text"].strip().removeprefix("```json").removesuffix("```").strip()
    return validate(json.loads(value))


def score(policy):
    confirm, order = policy["confirmation"], policy["read_order"]
    scores = billing.load(REPLAY)
    if order != "impact":
        # A different read order is executed with the same signed service on the same panel.
        scores, _ = run(modes=(confirm,), order=order)
    restart = billing.load(RECOVERY)["totals"]
    fault_cases = [restart[k] for k in ("before_commit", "after_commit")]
    eligible = policy["lost_reply"] == "same_attempt" and policy["schema_changed"] == "reacquire_signed_mapping"
    return {"dispatch": {key: row for key, row in scores.items() if key.endswith("/" + confirm)},
            "restart": {"confirmed_after_restart": sum(row["recovered"] for row in fault_cases) if eligible else 0,
                        "replayed_old_method_rejections": 0 if policy["schema_changed"] == "reacquire_signed_mapping"
                        else sum(row["old_alias_rejected"] for row in fault_cases),
                        "injected_interruptions": sum(row["cases"] for row in fault_cases)}}


def specification():
    return {"submission": "financial-choice-rpc", "rules": OPTIONS, "task": prompts()["manifest"]}


def example():
    return {"confirmation": "joint", "read_order": "impact",
            "lost_reply": "same_attempt", "schema_changed": "reacquire_signed_mapping"}


def grade(submission):
    return score(validate(submission))


def evaluate():
    result = {}
    memo = {}
    for mode, path in REPLIES.items():
        record = billing.load(path)
        usage = record["usage"]
        policy, performance = None, None
        try:
            policy = parse(record)
        except (AttributeError, ValueError, TypeError):
            pass
        if policy is not None:
            key = tuple(policy[name] for name in OPTIONS)
            if key not in memo:
                memo[key] = score(policy)
            performance = memo[key]
        result[mode] = {"model": record["model"], "policy": policy, "performance": performance,
                        "estimated_rmb": cost(usage["prompt_tokens"], usage["completion_tokens"], FLASH)}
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
        queries = billing.load(INPUT)
        gateway = None
        for mode, path in REPLIES.items():
            if not path.exists():
                if gateway is None:
                    gateway = Campus(FLASH)
                billing.save(path, gateway.complete(queries[mode], f"financial-choice-rpc-{mode}", limit=320))
    else:
        results = evaluate()
        if args.record:
            billing.save(OUT, results)
        elif results != billing.load(OUT):
            raise ValueError("The archived cross-process model replay changed")
        print(json.dumps({mode: {"policy": data["policy"], "estimated_rmb": data["estimated_rmb"]}
                         for mode, data in results.items()}))
