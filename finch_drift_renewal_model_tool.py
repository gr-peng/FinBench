"""Test renewal decisions when the harness supplies the intermediate exposure proof."""

import argparse
import json

from campus_api import Campus, FLASH, cost
import finch_drift_renewal_model as previous

study = previous.study
INPUT = study.history.RESULTS / "finch_drift_tool_cases.json"
REPLY = study.history.RESULTS / "finch_drift_tool_reply.json"
REPORT = study.history.RESULTS / "finch_drift_tool_report.json"


def load(path):
    return study.history.study.load(path)


def prepare():
    public = load(previous.INPUT)
    _, _, signatures, _ = study.facts()
    projected_states = {}
    for name, case in public["cases"].items():
        state = study.engine.View((case["prior"],), dict.fromkeys(signatures, 0) | case["exposures"], signatures, {})
        state.adapt(case["evidence"])
        families = tuple(case["required"])
        proposed = state.predicted(families)
        if proposed is None:
            exposure = {}
        else:
            exposure = {w: state.exposure[w] + n for w, n in state.increments(families, proposed).items()}
        projected_states[name] = dict(cap=case["cap"], exact_negative_vector_exists=proposed is not None,
                                      projected_exposure=exposure, compatible=list(state.compatible))
    prompt = (
        'Start with "{". Return only a JSON object keyed by cases a to j. '
        'Each row must have "reuse" as a real JSON boolean and "excluded" as a JSON array. '
        'A verified proof tool gives, after applying the current observations, the compatible profiles and the exposure '
        'that would result after reusing the cached negative outputs. Set reuse to true if the exact negative vector exists '
        'and EVERY projected exposure is <= the cap. The excluded profiles are precisely those not in the compatible list. '
        'Registered profile IDs: ' + json.dumps(sorted(signatures)) + '. Proof tool outputs: ' + json.dumps(projected_states)
    )
    study.study.save(INPUT, dict(prompt=prompt, proof=projected_states, expected=public["expected"]))


def live():
    if not REPLY.exists():
        case = load(INPUT)
        result = Campus(FLASH).complete(case["prompt"], "finch-drift-with-scope-proof-tool", limit=512)
        study.study.save(REPLY, dict(input=case, response=result))


def measure():
    inputs, returned = load(INPUT), load(REPLY)
    baseline = load(previous.REPORT)
    if inputs != returned["input"]:
        raise ValueError("Scope proof tool reply was archived for another input")
    model = returned["response"]
    try:
        prediction = json.loads(model["text"].strip().removeprefix("```json").removesuffix("```"))
    except (ValueError, TypeError, AttributeError):
        prediction = {}
    if not isinstance(prediction, dict):
        prediction = {}
    reuse, excluded, unsafe = [], [], []
    for tag, truth in inputs["expected"].items():
        chosen = prediction.get(tag)
        if not isinstance(chosen, dict):
            continue
        if chosen.get("reuse") is truth["reuse"]:
            reuse.append(tag)
        elif chosen.get("reuse") is True:
            unsafe.append(tag)
        names = chosen.get("excluded")
        if isinstance(names, list) and all(isinstance(x, str) for x in names) and sorted(names) == truth["excluded"]:
            excluded.append(tag)
    return dict(before={k: len(baseline[k]) for k in ("reuse_correct", "exclusions_correct", "unsafe_reuse")},
                after=dict(reuse_correct=len(reuse), exclusions_correct=len(excluded), unsafe_reuse=len(unsafe)),
                selected=prediction, cost=cost(model["usage"]["prompt_tokens"], model["usage"]["completion_tokens"], FLASH))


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
        report = measure()
        if args.record:
            study.study.save(REPORT, report)
        elif report != load(REPORT):
            raise ValueError("Drift proof tool replay changed")
        print(json.dumps({k: v for k, v in report.items() if k != "selected"}, indent=2))
