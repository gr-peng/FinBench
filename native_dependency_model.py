"""Have DeepSeek propose typed, testable dependencies rather than audit orders."""

import argparse
import json

from campus_api import Campus, FLASH, cost
import native_dependency_contracts as study


OUTPUT = study.receipts.REPORT.with_name("native_dependency_model.json")
PROMPTS = OUTPUT.with_name("native_dependency_model_cases.json")
RAW = {mode: OUTPUT.with_name(f"native_dependency_model_{mode}.json") for mode in ("verdict", "witness")}
REPAIR = {mode: OUTPUT.with_name(f"native_dependency_model_revision_{mode}.json") for mode in RAW}
REPAIR_INPUTS = OUTPUT.with_name("native_dependency_model_revision_cases.json")
SAVE, LOAD = study.receipts.save, study.receipts.load


def prompt(rows):
    return (
        'Start with { and return only a JSON object with drawdown, vector and table. '
        'Write an executable failure rule for each check of a deployed financial library. '
        'The value for each check is a list of zero to two conditions. A condition is a JSON object '
        'mapping one to three allowed flags to true or false. If any condition matches, that check fails, '
        'otherwise it passes. An empty list predicts that the check always passes. The list order is irrelevant. '
        'Example format only: {"drawdown":[{"missing":false}],"vector":[],"table":[]}. '
        'Know the meaning of the flags: legacy is an older registered implementation; low_level means the typed '
        'price path is below one after scaling, and missing means a price in the middle is absent. The drawdown '
        'reference is the worst decline from an earlier peak across observed prices. Vector and table are '
        'non-annualized sample volatility with different output representations. collision means the prior '
        'call used the same numerical values. prior_table and prior_vector identify the previous representation. '
        'different_label means a prior table used a different column name. A batch approves only if all checks pass. '
        'When a witness appears, observed lists only checks whose outcomes can be derived from the returned receipt. '
        'Unobserved checks have unknown status. Look for scoped interactions and preserve healthy contexts. '
        f'Allowed flags by check: {json.dumps(study.FIELDS)}. '
        f'Public historical receipts: {json.dumps(rows, separators=(",", ":"))}'
    )


def inputs():
    sources = study.corpus()
    facts = study.capture(sources)
    cases = {}
    for mode in RAW:
        evidence = study.training(facts, mode)
        checks = [{k: row[k] for k in ("flags", "order", "decision", "observed")} for row in evidence]
        cases[mode] = dict(receipts=evidence, prompt=prompt(checks))
    return study.canonical(cases)


def interpret(response):
    text = response["text"]
    if not isinstance(text, str):
        raise ValueError("The model did not return a patch")
    clean = text.strip().removeprefix("```json").removesuffix("```").strip()
    return study.parse_patch(json.loads(clean))


def refinement(sample, facts, held, raw):
    requests = {}
    for mode, answer in raw.items():
        try:
            patch = interpret(answer)
        except (ValueError, TypeError):
            patch = None
        masks = None if patch is None else {stage: study.patch_mask(stage, patch) for stage in study.STAGES}
        controlled = study.run(study.Method(mode, mode, 10, masks), facts, held)
        rows = [dict(stage=row["stage"], flags=study.BY_KEY[row["setting"]].atoms(), observed=row["observed"])
                for row in controlled["query_traces"]]
        data = dict(previous_patch=answer["text"], new_probe_calls=controlled["probe_calls"], observations=rows,
                    prompt=sample[mode]["prompt"] + " Revise your rule after these independently executed single "
                    "checks. Your previous response was " + json.dumps(answer["text"]) +
                    ". Paid new observations " + json.dumps(rows, separators=(",", ":")) +
                    '. Return a corrected JSON object starting with { and no explanation.')
        requests[mode] = data
    return study.canonical(requests)


def measure(facts, held, sample, proposals, updates):
    model_results = {}
    evidence_after_initial = refinement(sample, facts, held, proposals) if updates else {}
    if updates and LOAD(REPAIR_INPUTS) != evidence_after_initial:
        raise ValueError("The revision no longer matches the paid native observations")
    pure = study.assess(facts, held, lambda *_: None)
    results = {
        "native": pure,
        "symbolic_reference": [study.run(study.Method(mode, mode, amount), facts, held)
                              for mode in RAW for amount in (0, 4, 8, 10, 16, 24)],
    }
    for name, replies in (("initial", proposals), ("revision", updates)):
        if not replies:
            continue
        model_results[name] = {}
        for mode, answer in replies.items():
            quote = cost(answer["usage"]["prompt_tokens"], answer["usage"]["completion_tokens"], FLASH)
            result = dict(model=answer["model"], estimated_rmb=quote, finish_reason=answer["finish_reason"],
                          seed_calls=sum(row["native_calls"] for row in sample[mode]["receipts"]))
            try:
                parsed = interpret(answer)
            except (ValueError, TypeError):
                result["valid"] = False
            else:
                masks = {stage: study.patch_mask(stage, parsed) for stage in study.STAGES}
                observations = [dict(stage=stage, flags=row["flags"], observed=value)
                                for row in sample[mode]["receipts"] for stage, value in row["observed"].items()]
                if name == "revision":
                    observations.extend(evidence_after_initial[mode]["observations"])
                    result["revision_probe_calls"] = evidence_after_initial[mode]["new_probe_calls"]
                contradictions = [row for row in observations
                                  if study.accepts(parsed[row["stage"]], row["flags"]) != row["observed"]]
                result.update(valid=True, patch=parsed, contradictions=contradictions,
                              unguarded=study.assess(facts, held, lambda stage, setting: study.accepts(parsed[stage], setting.atoms())))
                if name == "initial":
                    result["guarded"] = [study.run(study.Method(f"{name}/{mode}", mode, amount, masks), facts, held)
                                         for amount in (4, 10, 24)]
            model_results[name][mode] = result
    return study.canonical(dict(results, models=model_results, held_sources=held,
                                observed_native_hash=study.receipts.r.commitment(facts),
                                space={stage: len(study.candidates(stage)) for stage in study.STAGES}))


def run_live(archive, sample, label):
    gateway = None
    for mode, path in archive.items():
        if not path.exists():
            if gateway is None:
                gateway = Campus(FLASH)
            answer = gateway.complete(sample[mode]["prompt"], f"native-dependency-{label}-{mode}", limit=420)
            SAVE(path, answer)


def main():
    args = argparse.ArgumentParser(description=__doc__)
    action = args.add_mutually_exclusive_group()
    action.add_argument("--prepare", action="store_true")
    action.add_argument("--live", action="store_true")
    action.add_argument("--revision", action="store_true")
    action.add_argument("--record", action="store_true")
    choice = args.parse_args()
    if choice.prepare:
        SAVE(PROMPTS, inputs())
        return
    sample = LOAD(PROMPTS)
    if choice.live:
        run_live(RAW, sample, "initial")
        return
    sources = study.corpus()
    facts = study.capture(sources)
    held = [name for name in sources if name not in study.DEV]
    if any(sample[mode]["receipts"] != study.canonical(study.training(facts, mode)) for mode in RAW):
        raise ValueError("Native execution no longer reproduces the published seed evidence")
    initial = {mode: LOAD(path) for mode, path in RAW.items()}
    if choice.revision:
        following = refinement(sample, facts, held, initial)
        SAVE(REPAIR_INPUTS, following)
        run_live(REPAIR, following, "revision")
        return
    updated = {mode: LOAD(path) for mode, path in REPAIR.items() if path.exists()}
    result = measure(facts, held, sample, initial, updated)
    if choice.record:
        SAVE(OUTPUT, result)
    elif LOAD(OUTPUT) != result:
        raise ValueError("The dependency-contract evaluation changed")
    for period, phases in result["models"].items():
        print(period, {k: (v["valid"], v.get("unguarded", {}).get("total", {})) for k, v in phases.items()})
    for row in result["symbolic_reference"]:
        print(row["name"], row["seed_calls"], row["probe_calls"], row["total"]["short_release_calls"],
              row["total"]["status_errors"], row["total"]["wrong_publish"])


if __name__ == "__main__":
    main()
