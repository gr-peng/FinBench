"""Compare unaided diagnostic decisions with those given verified action quotes."""

import argparse
import json

from campus_api import Campus, FLASH, cost
import finch_capability_discovery_experiment as study
import finch_discovery_model as previous
from finch_discovery_action_quotes import first_quotes

INPUT = study.RESULTS / "finch_discovery_tool_prompt.json"
RESPONSE = study.RESULTS / "finch_discovery_tool_reply.json"
REPORT = study.RESULTS / "finch_discovery_tool_report.json"


def quote(rows, models, budget):
    tables = {}
    for name, node in rows.items():
        if node["lease"] == "none":
            tables[name] = {"bundle": float(node["bundle_price"] * len(node["business_groups"]))}
            continue
        direct = node["lease"] == "stable"
        group = tuple(tuple(x.split("+")) for x in node["business_groups"])
        worlds = tuple(node["remaining_profiles"])
        proved = tuple(sorted(node["directly_observed_failures"])) if direct else ()
        learner = study.learner.DiagnosticPlan(models, group, dict.fromkeys(models, 1), node["bundle_price"], 1,
                                               direct=direct)
        tables[name] = first_quotes(learner, 0, worlds, budget, proved)
    return tables


def prepare():
    protocol, _, signatures, _ = study.prepare()
    reference = study.study.load(previous.INPUT)
    models = {name: signatures[name] for name in protocol["registered_profiles"]}
    prices = quote(reference["cases"], models, protocol["maximum_probes_per_lease"])
    hints = {label: {key: round(v, 6) for key, v in item.items()} for label, item in prices.items()}
    original = reference["prompt"]
    prompt = (
        'Return only the JSON action mapping requested below. A deterministic policy tool has returned '
        'validated scope and total remaining cost estimates for each currently admissible first action. '
        'Use these tool replies to choose the minimum expected cost per case. '
        'If a case has equal-cost actions, prefer bundle. '
        'Tool replies: ' + json.dumps(hints) + '. Task: ' + original
    )
    study.study.study.save(INPUT, dict(prompt=prompt, action_values=prices))


def live():
    if not RESPONSE.exists():
        public = study.study.load(INPUT)
        reply = Campus(FLASH).complete(public["prompt"], "finch-authorized-diagnostic-value-tool", limit=384)
        study.study.study.save(RESPONSE, dict(input=public, response=reply))


def grade(action_quotes, actions):
    result = {}
    regret = 0.
    for tag, vals in action_quotes.items():
        preferred = actions.get(tag)
        if type(preferred) is not str or preferred not in vals:
            result[tag] = dict(admissible=False, best=False)
        else:
            loss = vals[preferred] - min(vals.values())
            regret += loss
            result[tag] = dict(admissible=True, best=abs(loss) < 1e-10, surplus_cost=loss)
    return dict(per_case=result, correct=sum(r["best"] for r in result.values()),
                admissible=sum(r["admissible"] for r in result.values()), regret=regret)


def measure():
    original = study.study.load(previous.REPORT)["proposed"]
    prompts, record = study.study.load(INPUT), study.study.load(RESPONSE)
    if record["input"] != prompts:
        raise ValueError("Tool quote stimuli changed")
    response = record["response"]
    try:
        candidate = json.loads(response["text"].strip().removeprefix("```json").removesuffix("```"))
    except (ValueError, AttributeError, TypeError):
        candidate = {}
    out = {tag: grade(prompts["action_values"], actions if isinstance(actions, dict) else {})
           for tag, actions in (("unaided", original), ("with_quote_tool", candidate))}
    out.update(proposed=candidate, cost=cost(response["usage"]["prompt_tokens"], response["usage"]["completion_tokens"], FLASH))
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--prepare", action="store_true")
    modes.add_argument("--live", action="store_true")
    modes.add_argument("--record", action="store_true")
    args = parser.parse_args()
    if args.prepare:
        prepare()
    elif args.live:
        live()
    else:
        result = measure()
        if args.record:
            study.study.study.save(REPORT, result)
        elif result != study.study.load(REPORT):
            raise ValueError("The discovery model tool test changed")
        print(json.dumps({k: v for k, v in result.items() if k != "proposed"}, indent=2))
