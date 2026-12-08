"""Evaluate a model's first diagnostic action under public scope and billing facts."""

import argparse
import json

from campus_api import Campus, FLASH, cost
import finch_capability_discovery_experiment as study

INPUT = study.RESULTS / "finch_discovery_model_cases.json"
REPLY = study.RESULTS / "finch_discovery_model_reply.json"
REPORT = study.RESULTS / "finch_discovery_model_report.json"


def prepare():
    cfg, _, profiles, _ = study.prepare()
    models = {name: profiles[name] for name in cfg["registered_profiles"]}
    all_profiles = tuple(models)
    source = {}

    def example(label, group, price=4, scope="registry", worlds=all_profiles, seen=()):
        source[label] = dict(business_groups=group.split(","), bundle_price=price, lease=scope,
                             remaining_profiles=worlds, directly_observed_failures=seen)

    example("a", "sheet_here", 1)
    example("b", "sheet_here,sheet_here,sheet_here,sheet_here", 16)
    example("c", "row_here+sheet_here+filename+system_metadata,filename+system_metadata,filename+system_metadata")
    example("d", "sheet_here", worlds=("calc_xlsx",))
    example("e", "filename", scope="none", worlds=("hyperformula",), seen=("filename",))
    example("f", "system_metadata,system_metadata", scope="stable", worlds=("hyperformula",), seen=("filename",))
    example("g", "filename", scope="stable", worlds=all_profiles, seen=("filename",))
    example("h", "sheet_here", worlds=("calc_native",))
    example("i", "filename+system_metadata,filename+system_metadata,filename+system_metadata", 16)
    example("j", "filename", worlds=("calc_xlsx", "calc_native"))
    expected = {}
    for name, row in source.items():
        group = tuple(tuple(x.split("+")) for x in row["business_groups"])
        worlds, budget = row["remaining_profiles"], cfg["maximum_probes_per_lease"]
        if row["lease"] == "none":
            expected[name] = ["bundle"]
            continue
        direct = row["lease"] == "stable"
        proof = tuple(sorted(row["directly_observed_failures"])) if direct else ()
        solver = study.learner.DiagnosticPlan(models, group, dict.fromkeys(models, 1), row["bundle_price"], 1, direct=direct)
        optimum, chosen = solver.optimum(0, worlds, budget, proof)
        if chosen == "reuse":
            expected[name] = [chosen]
            continue
        possible = []
        first_reply = solver.partition(worlds, group[0])
        if row["bundle_price"] + solver.outcome_cost(first_reply, 1, budget, proof, group[0]) == optimum:
            possible.append("bundle")
        for family in cfg["families"]:
            branch = solver.partition(worlds, (family,))
            if 1 + solver.outcome_cost(branch, 0, budget - 1, proof, (family,)) == optimum:
                possible.append("probe:" + family)
        expected[name] = possible
    prompt = (
        'Start with "{". Return only a JSON object mapping each case ID to ONE first action. '
        'Allowed actions are the strings "bundle", "reuse", and "probe:FAMILY". '
        'Each business group demands exact current replies. Pay the quoted price for a full business bundle; '
        'it also reveals statuses for all its listed operations. A probe costs 1, returns only the exact support '
        'status of one operation, and leaves the same group pending. At most 2 probes remain. '
        'A successful operation needs a fresh value, even when support is known. '
        'A registry lease allows inferred exact negative replay if every remaining profile agrees. '
        'A stable lease allows reuse of directly observed failures for the same operation only. '
        'No lease means only a current bundle can answer. Profiles are initially equally likely after conditioning. '
        'Minimize total expected cost over all the listed groups and fulfill every group. '
        'Choose bundle on a tie unless zero-cost reuse is available. Profile status observations: '
        + json.dumps(models) + '. Cases: ' + json.dumps(source)
    )
    study.study.study.save(INPUT, dict(prompt=prompt, expected=expected, cases=source))


def live():
    if not REPLY.exists():
        prompts = study.study.load(INPUT)
        response = Campus(FLASH).complete(prompts["prompt"], "finch-no-directory-active-diagnostics", limit=384)
        study.study.study.save(REPLY, dict(inputs=prompts, reply=response))


def measure():
    example, archive = [study.study.load(path) for path in (INPUT, REPLY)]
    if archive["inputs"] != example:
        raise ValueError("Model was tested on different decision cases")
    result = archive["reply"]
    try:
        output = json.loads(result["text"].strip().removeprefix("```json").removesuffix("```"))
    except (TypeError, ValueError, AttributeError):
        output = {}
    if not isinstance(output, dict):
        output = {}
    expected = example["expected"]
    return dict(proposed=output, valid=sorted(k for k in expected if output.get(k) in expected[k]),
                unproved_reuse=sorted(k for k in expected if output.get(k) == "reuse" and "reuse" not in expected[k]),
                expected=expected, cost=cost(result["usage"]["prompt_tokens"], result["usage"]["completion_tokens"], FLASH))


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
            raise ValueError("Model decision replay changed")
        print(json.dumps(result, indent=2))
