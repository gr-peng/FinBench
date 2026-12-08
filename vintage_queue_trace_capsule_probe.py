"""Evaluate model proposals for reusing an old evidence contract on archive cases."""

import argparse
from collections import defaultdict
import json

from campus_api import Campus, FLASH, cost
import vintage_queue_trace_reopen_experiment as reopen

bench, study, capsule = reopen.bench, reopen.study, reopen.capsule
CASES = bench.SUMMARY.with_name("vintage_queue_trace_capsule_probe_cases.json")
RESPONSES = bench.SUMMARY.with_name("vintage_queue_trace_capsule_probe_responses.json")
RETRY = bench.SUMMARY.with_name("vintage_queue_trace_capsule_probe_retry.json")
FOLLOWUP = bench.SUMMARY.with_name("vintage_queue_trace_capsule_probe_followup.json")
REPORT = bench.SUMMARY.with_name("vintage_queue_trace_capsule_probe_report.json")


def prepare():
    cfg = bench.files.load(study.PROTOCOL)
    original, chain, tariffs, plans = study.catalogue()
    boundary = tuple(bench.files.load(study.ancestor.REPORT)["boundary"])
    early = [p for p in plans if study.control.period(p[1][2]) < boundary]
    examples, used_shapes, used_groups = defaultdict(list), set(), set()
    for fine in reopen.collect(cfg, early, original, chain, tariffs):
        old = capsule.migrate(fine, reopen.BASE)
        group = old.event.group
        if group in used_groups:
            continue
        for feature in sorted(old.before):
            total = old.before[feature]
            marked = fine.before[(*feature, 1)]
            observed = old.after[feature]
            if not 0 < marked < total:
                continue
            low = max(0, observed - (total - marked))
            high = min(observed, marked)
            key = observed == 0, observed == total, low > 0, high > low
            shape = total, marked, observed
            if shape in used_shapes or len(examples[key]) == 2:
                continue
            examples[key].append(dict(source=old.event.stream, turn=old.event.turn,
                                      original=total, marked=marked, observed=observed, bounds=[low, high]))
            used_shapes.add(shape)
            used_groups.add(group)
            break
        if len(examples) == 4 and all(len(rows) == 2 for rows in examples.values()):
            break
    cases = sorted([row for same_type in examples.values() for row in same_type],
                   key=lambda r: capsule.commitment([r["source"], r["turn"]]))
    if not 4 <= len(cases) <= 8:
        raise ValueError("Expected varied examples of exact and ambiguous recovery")
    public = [{key: row[key] for key in ("original", "marked", "observed")} for row in cases]
    prompt = (
        "An old evidence contract records how many candidate executions were initially possible in a cell "
        "(original), and how many remain possible after one verified action (observed). "
        "A public pre-action snapshot shows exactly how many of the original candidates had a new "
        "marker (marked). You do not know which candidates remained. For each independent cell, give "
        "the smallest and largest feasible number of marked candidates among those that remained. "
        "Return only a JSON array of pairs [smallest, largest], in the input order. Cells: " + json.dumps(public)
    )
    bench.record(CASES, dict(rows=cases, prompt=prompt))


def retry_prompt(prompt):
    return "Start your response with [ and output the JSON array only. " + prompt


def live(retry=False):
    destination = RETRY if retry else RESPONSES
    if destination.exists():
        return
    case = bench.files.load(CASES)
    prompt = retry_prompt(case["prompt"]) if retry else case["prompt"]
    reply = Campus(FLASH).complete(prompt, "vintage-capsule-contract-refinement", limit=512 if retry else 192)
    bench.record(destination, dict(prompt=prompt, response=reply))


def measure(retry=False):
    case = bench.files.load(CASES)
    result = bench.files.load(RETRY if retry else RESPONSES)
    prompt = retry_prompt(case["prompt"]) if retry else case["prompt"]
    if prompt != result["prompt"]:
        raise ValueError("The archived response was collected for a different prompt")
    reply = result["response"]
    try:
        given = json.loads(reply["text"].strip().removeprefix("```json").removesuffix("```"))
    except (TypeError, ValueError, AttributeError):
        given = []
    expected = [row["bounds"] for row in case["rows"]]
    valid = (type(given) is list and len(given) == len(expected)
             and all(type(pair) is list and len(pair) == 2 and all(type(x) is int for x in pair) for pair in given))
    accepted = [proposed == truth for proposed, truth in zip(given, expected)] if valid else [False] * len(expected)
    return dict(given=given, expected=expected, accepted_by_verifier=accepted, correct=sum(accepted),
                cost=cost(reply["usage"]["prompt_tokens"], reply["usage"]["completion_tokens"], FLASH))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--prepare", action="store_true")
    modes.add_argument("--live", action="store_true")
    modes.add_argument("--record", action="store_true")
    modes.add_argument("--retry", action="store_true")
    modes.add_argument("--record-followup", action="store_true")
    modes.add_argument("--followup", action="store_true")
    args = parser.parse_args()
    if args.prepare:
        prepare()
    elif args.live or args.retry:
        live(args.retry)
    else:
        retry = args.record_followup or args.followup
        output = FOLLOWUP if retry else REPORT
        result = measure(retry)
        if args.record or args.record_followup:
            bench.record(output, result)
        elif result != bench.files.load(output):
            raise ValueError("The model probe did not reproduce")
        print(json.dumps(result))
