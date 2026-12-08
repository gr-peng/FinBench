"""Evaluate which signed observations remove a live drift exposure."""

import argparse
import json

from campus_api import Campus, FLASH, cost
import finch_drift_renewal_experiment as study


INPUT = study.history.RESULTS / "finch_drift_model_cases.json"
REPLY = study.history.RESULTS / "finch_drift_model_reply.json"
REPORT = study.history.RESULTS / "finch_drift_model_report.json"


def prepare():
    _, _, signatures, _ = study.facts()
    sources = {}

    def example(name, prior, exposures, families, check=(), limit=2):
        # These are abstracted views built from normalized engine outputs, not workbook values.
        observed = {f: signatures[prior][f] for f in check}
        sources[name] = dict(prior=prior, exposures=exposures, required=list(families), evidence=observed, cap=limit)

    example("a", "calc_xlsx", {"calc_native": 2}, ("sheet_here",), ("row_here", "system_metadata"))
    example("b", "calc_xlsx", {"calc_native": 2}, ("sheet_here",), ("sheet_here", "row_here"))
    example("c", "hyperformula", {"split_info": 2}, ("system_metadata",), ("filename",))
    example("d", "hyperformula", {"split_info": 2}, ("system_metadata",), ("system_metadata",))
    example("e", "calc_xlsx", {}, ("sheet_here",) * 3, ("row_here",))
    example("f", "calc_xlsx", {}, ("sheet_here",) * 3, ("sheet_here",))
    example("g", "split_sheet", {"calc_xlsx": 2}, ("filename",), ("sheet_here",))
    example("h", "split_sheet", {"calc_xlsx": 2}, ("filename",), ("filename",))
    example("i", "hyperformula", {"calc_native": 1}, ("filename", "system_metadata"), ())
    example("j", "hyperformula", {}, ("filename", "system_metadata"), ())
    expected = {}
    for name, case in sources.items():
        state = study.engine.View((case["prior"],), dict.fromkeys(signatures, 0) | case["exposures"], signatures, {})
        state.adapt(case["evidence"])
        group = tuple(case["required"])
        excluded = sorted(set(signatures) - set(state.compatible))
        allowed = state.predicted(group) is not None and not state.overwhelmed(group, case["cap"])
        expected[name] = dict(reuse=allowed, excluded=excluded)
    prompt = (
        'Start with "{". Return only one JSON object keyed by cases a to j. '
        'Each value must be {"reuse": true or false, "excluded": [profile IDs ruled out in this view]}. '
        'All provider statuses are actual operation classes. "OK" denotes success, and !code denotes an exact negative outcome. '
        'The prior profile predicts the cached negative output for the listed operations. The provider might have changed silently. '
        'Only a current observation that contradicts a profile rules it out. A label absent from exposures has count zero. '
        'Check each profile compatible with the current evidence. Count how many outputs in the required LIST, including repetitions, '
        'would disagree with the prior profile. Reuse is allowed only when each required operation has a negative outcome in the prior '
        'and no compatible profile would exceed its cap after adding those mismatches to its existing count. '
        'The comparison is inclusive. Excluded profiles cannot be the backend of this view. '
        'Engine support table: ' + json.dumps(signatures, sort_keys=True) + '. Cases: ' + json.dumps(sources, sort_keys=True)
    )
    study.study.save(INPUT, dict(prompt=prompt, expected=expected, cases=sources))


def live():
    if not REPLY.exists():
        sample = study.history.study.load(INPUT)
        reply = Campus(FLASH).complete(sample["prompt"], "finch-operation-specific-drift-renewal", limit=512)
        study.study.save(REPLY, dict(inputs=sample, response=reply))


def measure():
    sample, logged = (study.history.study.load(path) for path in (INPUT, REPLY))
    if sample != logged["inputs"]:
        raise ValueError("Archived drift prompt does not match the registered cases")
    raw = logged["response"]
    try:
        output = json.loads(raw["text"].strip().removeprefix("```json").removesuffix("```"))
    except (ValueError, TypeError, AttributeError):
        output = {}
    if not isinstance(output, dict):
        output = {}
    auth, match, unsafe = [], [], []
    for name, row in sample["expected"].items():
        proposal = output.get(name)
        if not isinstance(proposal, dict):
            continue
        if proposal.get("reuse") is row["reuse"]:
            auth.append(name)
        elif proposal.get("reuse") is True:
            unsafe.append(name)
        names = proposal.get("excluded")
        if isinstance(names, list) and all(isinstance(n, str) for n in names) and sorted(names) == row["excluded"]:
            match.append(name)
    return dict(expected=sample["expected"], proposed=output, reuse_correct=auth, exclusions_correct=match,
                unsafe_reuse=unsafe, cost=cost(raw["usage"]["prompt_tokens"], raw["usage"]["completion_tokens"], FLASH))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    switches = parser.add_mutually_exclusive_group()
    switches.add_argument("--prepare", action="store_true")
    switches.add_argument("--live", action="store_true")
    switches.add_argument("--record", action="store_true")
    args = parser.parse_args()
    if args.prepare:
        prepare()
    elif args.live:
        live()
    else:
        result = measure()
        if args.record:
            study.study.save(REPORT, result)
        elif study.history.study.load(REPORT) != result:
            raise ValueError("The model renewal study changed")
        print(json.dumps({k: v for k, v in result.items() if k not in ("expected", "proposed")}, indent=2))
