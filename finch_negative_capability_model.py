"""Check if the model can apply the registered negative receipt and purchase semantics."""

import argparse
import json

from campus_api import Campus, FLASH, cost
import finch_negative_capability_experiment as study

INPUT = study.study.study.RESULTS / "finch_negative_model_cases.json"
REPLY = study.study.study.RESULTS / "finch_negative_model_reply.json"
REPORT = study.study.study.RESULTS / "finch_negative_model_report.json"
REPAIR = study.study.study.RESULTS / "finch_negative_model_repair_reply.json"
REPAIR_REPORT = study.study.study.RESULTS / "finch_negative_model_repair_report.json"


def prepare():
    cfg, epochs, *_ = study.preparations()
    original = dict(provider="calc", epoch=epochs["calc"], adapter="xlsx", family="sheet_here")
    alternate = dict(provider="hyperformula", epoch=epochs["hyperformula"], adapter="gpl", family="filename")

    def request(scope, step, receipt="unimplemented", **delta):
        return dict(receipt=dict(scope, kind=receipt, issued=4, expires_before=12),
                    current=dict(scope, step=step) | delta)

    decisions = {
        "a": request(original, 9),
        "b": request(original, 9, adapter="native"),
        "c": request(original, 12),
        "d": request(alternate, 4),
        "e": request(alternate, 5, receipt="transport_timeout"),
        "f": request(original, 10, epoch=epochs["hyperformula"]),
        "g": request(alternate, 9, provider="calc"),
        "h": request(original, 6, family="filename"),
    }
    purchases = {}
    specs = {}
    for name, horizon in (("long", 8), ("short", 2)):
        candidates = {key: cfg["pricing"]["extended_quote"] for key in ("x", "y", "z")}
        groups = [dict(reason=["x"], total_bundle_cost=horizon),
                  dict(reason=["y", "z"], total_bundle_cost=horizon)]
        purchases[name] = dict(quotes=candidates, track=groups)
        specs[name] = [study.purchase.Demand(str(i), frozenset(g["reason"]), g["total_bundle_cost"])
                       for i, g in enumerate(groups)]
    prompt = (
        'Start with "{". Return only JSON with keys "serve" and "buy", each an object keyed by case. '
        'For serve, return true only for a verified authoritative unimplemented receipt whose provider, epoch, '
        'adapter, and formula match the current request and whose issue time <= step < expires_before. '
        'Transport timeout is not an unimplemented capability. Assume listed receipt signatures were verified. '
        'For buy, return an array of quote IDs that maximizes net savings. Each bundle group is still billed '
        'in full unless ALL of its listed blockers are covered by purchased capability quotes. '
        'Subtract the cost of every purchased quote. Buy fewer quotes on a tie. '
        'Current requests: ' + json.dumps(decisions) + '. Warm portfolio quotes: ' + json.dumps(purchases)
    )
    expected = {}
    for case, x in decisions.items():
        got, wanted = x["receipt"], x["current"]
        expected[case] = (got["kind"] == "unimplemented" and got["issued"] <= wanted["step"] < got["expires_before"]
                          and all(got[field] == wanted[field] for field in ("provider", "epoch", "adapter", "family")))
    plans = {name: sorted(study.purchase.maximum_closure(purchases[name]["quotes"], specs[name])) for name in specs}
    study.study.study.save(INPUT, dict(prompt=prompt, expected=dict(serve=expected, buy=plans)))


def live():
    if not REPLY.exists():
        inputs = study.study.load(INPUT)
        result = Campus(FLASH).complete(inputs["prompt"], "finch-negative-receipt-and-package-policy", limit=384)
        study.study.study.save(REPLY, dict(inputs=inputs, response=result))


def repair_case():
    inputs = study.study.load(INPUT)
    previous = study.study.load(REPLY)
    if previous["inputs"] != inputs:
        raise ValueError("The original model reply has different stimuli")
    prices = {"a": 3, "b": 4, "c": 2, "d": 4, "e": 1}
    demands = [
        {"requires": ["a", "b"], "value": 5},
        {"requires": ["b", "c"], "value": 6},
        {"requires": ["a", "b", "c"], "value": 2},
        {"requires": ["c", "d"], "value": 2},
        {"requires": ["e"], "value": 2},
    ]
    graph = [study.purchase.Demand(str(i), frozenset(m["requires"]), m["value"]) for i, m in enumerate(demands)]
    expected = dict(serve=inputs["expected"]["serve"],
                    buy=dict(inputs["expected"]["buy"], overlap=sorted(study.purchase.maximum_closure(prices, graph))))
    prompt = (
        'Start with "{". Repair the JSON answer to the following original request. '
        'Verifier feedback: your "buy" answer must be a JSON object offering a separate list for each scenario, '
        'not one array for all scenarios. In each scenario independently, count a group saving only after all its '
        'required quotes are bought and count a purchased quote once even when it covers several groups. '
        'Keep the original "serve" task. For "buy", give the three keys "long", "short", and "overlap". '
        'The overlap scenario uses these quotes: ' + json.dumps(prices) + ' and these groups: ' + json.dumps(demands)
        + '. The old answer was: ' + (previous["response"]["text"] or "") + '. Original request: ' + inputs["prompt"]
    )
    return dict(prompt=prompt, expected=expected)


def repair_live():
    if not REPAIR.exists():
        inputs = repair_case()
        result = Campus(FLASH).complete(inputs["prompt"], "finch-negative-procurement-feedback", limit=470)
        study.study.study.save(REPAIR, dict(inputs=inputs, response=result))


def measure(repair=False):
    inputs = repair_case() if repair else study.study.load(INPUT)
    archived = study.study.load(REPAIR if repair else REPLY)
    if archived["inputs"] != inputs:
        raise ValueError("Model input changed")
    reply = archived["response"]
    try:
        candidate = json.loads(reply["text"].strip().removeprefix("```json").removesuffix("```"))
    except (TypeError, ValueError, AttributeError):
        candidate = {}
    if not isinstance(candidate, dict):
        candidate = {}
    decisions, actions = candidate.get("serve"), candidate.get("buy")
    target = inputs["expected"]
    yes = sum(type(decisions.get(k)) is bool and decisions[k] == v for k, v in target["serve"].items()) if isinstance(
        decisions, dict) else 0
    buys = sum(type(actions.get(k)) is list and all(type(y) is str for y in actions[k])
               and sorted(actions[k]) == v for k, v in target["buy"].items()) if isinstance(actions, dict) else 0
    return dict(expected=target, proposed=candidate, receipt_correct=yes, procurement_correct=buys,
                cost=cost(reply["usage"]["prompt_tokens"], reply["usage"]["completion_tokens"], FLASH))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--prepare", action="store_true")
    modes.add_argument("--live", action="store_true")
    modes.add_argument("--record", action="store_true")
    modes.add_argument("--repair-live", action="store_true")
    modes.add_argument("--repair-record", action="store_true")
    modes.add_argument("--repair", action="store_true")
    args = parser.parse_args()
    if args.prepare:
        prepare()
    elif args.live:
        live()
    elif args.repair_live:
        repair_live()
    else:
        repair = args.repair or args.repair_record
        report = REPAIR_REPORT if repair else REPORT
        result = measure(repair)
        if args.record or args.repair_record:
            study.study.study.save(report, result)
        elif result != study.study.load(report):
            raise ValueError("Model benchmark did not reproduce")
        print(json.dumps(result, indent=2))
