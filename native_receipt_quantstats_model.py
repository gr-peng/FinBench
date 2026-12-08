"""Test whether a model can use scoped rejection witnesses to choose the next check order."""

import argparse
from collections import Counter
import json

from campus_api import Campus, FLASH, cost
import native_receipt_quantstats as experiment


CASES = experiment.REPORT.with_name("quantstats_native_receipt_model_cases.json")
RESPONSES = {mode: CASES.with_name(f"quantstats_native_receipt_model_{mode}.json") for mode in ("verdict", "witness")}
REPORT = CASES.with_name("quantstats_native_receipt_model_report.json")
FIRST_OUTPUT = {mode: CASES.with_name(f"quantstats_native_receipt_model_first_{mode}.json") for mode in RESPONSES}
FIRST_REPORT = CASES.with_name("quantstats_native_receipt_model_first_report.json")


def prepare():
    dev, groups = experiment.datasets()
    atlas = experiment.captured(dev + [pair for rows in groups.values() for pair in rows])
    encode = dict(zip(experiment.FAMILIES, "ABCDEF"))
    efforts = {name: check.effort for name, check in experiment.checks(dev[0][1]).items()}
    historical = {name: [atlas[experiment.DEV_VERSION][case][name]["ok"] for case, _ in dev]
                  for name in experiment.FAMILIES}
    observations, gold = {}, {}
    for schedule in ("upgrade", "rollback"):
        for book_index, cases in enumerate(groups.values()):
            targets = (6, 11) if book_index in (0, 2) else (8,)
            for target in targets:
                story = []
                rank = experiment.Ranking(historical, efforts, "decay")
                for day in range(target - 5, target):
                    phase = min(2, 3 * day // len(cases))
                    package = experiment.SCHEDULES[schedule][phase][1]
                    values = atlas[package][cases[day][0]]
                    order = experiment.BUNDLES[day % len(experiment.BUNDLES)]
                    failure = next((name for name in order if not values[name]["ok"]), None)
                    reached = order if failure is None else order[:order.index(failure) + 1]
                    rank.update(tuple((name, name != failure) for name in reached))
                    story.append(dict(order="".join(encode[f] for f in order),
                                      passes=failure is None, first_failure=encode.get(failure)))
                phase = min(2, 3 * target // len(cases))
                package = experiment.SCHEDULES[schedule][phase][1]
                required = experiment.BUNDLES[target % len(experiment.BUNDLES)]
                truth = atlas[package][cases[target][0]]
                name = str(len(gold) + 1)
                observations[name] = dict(history=story, next_required="".join(encode[f] for f in required))
                gold[name] = dict(ok={encode[f]: truth[f]["ok"] for f in required},
                                  reference_order=observations[name]["next_required"],
                                  decay_order="".join(encode[f] for f in rank.order(required, target)))
    prices = {encode[f]: efforts[f] for f in experiment.FAMILIES}
    prior = {encode[f]: historical[f] for f in experiment.FAMILIES}
    prompts = {}
    for mode in RESPONSES:
        visible = {name: dict(next_required=entry["next_required"], history=[
            h if mode == "witness" else {k: h[k] for k in ("order", "passes")} for h in entry["history"]])
                   for name, entry in observations.items()}
        witness = (
            "A rejection names the first failed check. Every earlier check passed and later checks did not run. "
            if mode == "witness" else
            "A rejection means at least one check failed. The receipt does not name it. "
        )
        prompts[mode] = (
            "You plan low-cost audit check order after a silent financial library change. Each independent case gives "
            "five chronological decisions and the checks required for a sixth. All checks must pass to approve. "
            "They are executed in your order until the first failure, and every check is executed if all pass. "
            "Your goal is to minimize native calls. A successful prior batch establishes that every check in it passed. "
            + witness + "Prior results can become stale. Choose an order containing each required check exactly once. "
            'Return only one JSON object with every case ID and an order string, for example {"1":"BCAD"}. '
            f"Costs: {json.dumps(prices)}. "
            f"Old public calibration (true is pass): {json.dumps(prior)}. "
            f"Cases: {json.dumps(visible, separators=(',', ':'))}"
        )
    return dict(prices=prices, observations=observations, gold=gold, prompts=prompts)


def spend(order, costs, succeeds):
    total = 0
    for name in order:
        total += costs[name]
        if not succeeds[name]:
            break
    return total


def response_to_orders(text):
    if not isinstance(text, str):
        return {}
    try:
        value = json.loads(text.strip().removeprefix("```json").removesuffix("```"))
    except ValueError:
        return {}
    return value if isinstance(value, dict) else {}


def first_prompt(prompt):
    return prompt.replace(
        'Choose an order containing each required check exactly once. Return only one JSON object with every case ID and an order string, for example {"1":"BCAD"}.',
        'Choose only the FIRST check. It must be one character from next_required. The remaining checks run in their listed order. '
        'Return one JSON object with one character per case ID, for example {"1":"B"}.',
    )


def measure(sample, responses, *, choose_first=False):
    trials = {}
    totals = {m: Counter(orders=0, native_calls=0, optimal=0, excess=0)
              for m in (*RESPONSES, "fixed", "decay", "oracle")}
    proposals = {mode: response_to_orders(reply["text"]) for mode, reply in responses.items()}
    for key, spec in sample["gold"].items():
        answer = spec["ok"]
        costs = sample["prices"]
        fixed, decay = spec["reference_order"], spec["decay_order"]
        oracle = "".join(sorted(fixed, key=lambda f: (answer[f], costs[f])))
        choices = {mode: choice.get(key) for mode, choice in proposals.items()} | dict(fixed=fixed, decay=decay, oracle=oracle)
        trials[key] = {}
        minimum = spend(oracle, costs, answer)
        for mode, order in choices.items():
            if choose_first and mode in RESPONSES and isinstance(order, str) and len(order) == 1 and order in fixed:
                order += fixed.replace(order, "")
            elif choose_first and mode in RESPONSES:
                order = None
            valid = isinstance(order, str) and sorted(order) == sorted(fixed)
            paid = spend(order if valid else fixed, costs, answer)
            totals[mode].update(orders=valid, native_calls=paid, optimal=int(paid == minimum), excess=paid-minimum)
            trials[key][mode] = dict(valid=valid, proposed=order, native_calls=paid)
    billed = {m: cost(reply["usage"]["prompt_tokens"], reply["usage"]["completion_tokens"], FLASH)
              for m, reply in responses.items()}
    return dict(models={m: reply["model"] for m, reply in responses.items()}, cases=len(trials),
                totals={mode: dict(scores) for mode, scores in totals.items()}, trials=trials, cost_rmb=billed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    steps = parser.add_mutually_exclusive_group()
    steps.add_argument("--prepare", action="store_true")
    steps.add_argument("--live", action="store_true")
    steps.add_argument("--first-live", action="store_true")
    steps.add_argument("--first", action="store_true")
    args = parser.parse_args()
    if args.prepare:
        experiment.save(CASES, prepare())
    else:
        sample = experiment.load(CASES)
        choose_first = args.first or args.first_live
        output = FIRST_OUTPUT if choose_first else RESPONSES
        summary = FIRST_REPORT if choose_first else REPORT
        if (args.live or args.first_live) and any(not path.exists() for path in output.values()):
            gateway = Campus(FLASH)
            for mode, path in output.items():
                if not path.exists():
                    prompt = first_prompt(sample["prompts"][mode]) if choose_first else sample["prompts"][mode]
                    label = f"quantstats-native-receipt-{'first' if choose_first else 'order'}-{mode}"
                    reply = gateway.complete(prompt, label, limit=420)
                    experiment.save(path, reply)
        result = measure(sample, {mode: experiment.load(path) for mode, path in output.items()},
                         choose_first=choose_first)
        if args.live or args.first_live:
            experiment.save(summary, result)
        elif experiment.load(summary) != result:
            raise ValueError("The model receipt experiment changed")
        print(json.dumps({key: value for key, value in result.items() if key != "trials"}))
