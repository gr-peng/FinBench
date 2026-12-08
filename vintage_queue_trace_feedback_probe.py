"""Check recognition of precisely bounded decisions from ordinary trace evidence."""

import argparse
from collections import Counter
import json

from campus_api import Campus, FLASH, cost
import vintage_queue_trace_feedback_experiment as experiment

bench, study = experiment.bench, experiment.study
BASE = bench.SUMMARY
REQUESTS = BASE.with_name("vintage_queue_trace_feedback_model_cases.json")
RESPONSES = BASE.with_name("vintage_queue_trace_feedback_model_responses.json")
REPORT = BASE.with_name("vintage_queue_trace_feedback_model_report.json")


def prepare():
    cfg = bench.files.load(study.PROTOCOL)
    original, chain, prices, plans = study.catalogue()
    contract = bench.files.load(bench.PROTOCOL)["conditions"]["train"]
    stop = tuple(bench.files.load(study.ancestor.REPORT)["boundary"])
    by_answer = Counter()
    selected, groups = [], set()

    def capture(row):
        answer = int(min(row["trace"]) > row["price"])
        if row["group"] not in groups and by_answer[answer] < 2:
            selected.append(row)
            by_answer[answer] += 1
            groups.add(row["group"])

    for plan in plans:
        if study.control.period(plan[1][2]) >= stop or len(selected) >= 4:
            break
        with study.open_fixture(plan, original, chain, prices) as fixture:
            group = study.prior.cal.workflow(fixture.scope[2], fixture.scope[3])
            session = fixture.session(contract, "product", (group, "probe"))
            experiment.collect(session, group, 8, cfg["future_quotes"], capture)
    if len(selected) != 4:
        raise ValueError(f"Expected 4 distinct public trace cases, found {by_answer}")
    queries = {}
    for mode in ("invoice", "trace"):
        data = [dict(price=row["price"], gross=row[mode]) for row in selected]
        prompt = ("Return only a JSON array of four integers. For each menu independently, gross lists all "
                  "possible gross savings of claiming; price is the known claim fee. Output 1 if every "
                  "possible saving exceeds price. Output 0 if every possible saving is at most price. "
                  "Output 2 if neither is certified. Menus: " + json.dumps(data))
        expected = [1 if min(a["gross"]) > a["price"] else 0 if max(a["gross"]) <= a["price"] else 2 for a in data]
        queries[mode] = dict(prompt=prompt, expected=expected, data=data)
    bench.record(REQUESTS, queries)


def live():
    results = bench.files.load(RESPONSES) if RESPONSES.exists() else {}
    api = Campus(FLASH)
    for mode, data in bench.files.load(REQUESTS).items():
        if mode not in results:
            reply = api.complete(data["prompt"], "vintage-trace-proof-recognition", limit=256)
            results[mode] = dict(prompt=data["prompt"], response=reply)
            bench.files.save(RESPONSES, results)
            print(f"Archived certified decision menu {mode}", flush=True)


def measure():
    outputs = {}
    answers = bench.files.load(RESPONSES)
    for mode, row in bench.files.load(REQUESTS).items():
        archived = answers[mode]
        if archived["prompt"] != row["prompt"]:
            raise ValueError("Certified trace inputs changed")
        reply = archived["response"]
        choice = None
        for line in reversed((reply["text"] or "").splitlines()):
            try:
                proposed = json.loads(line)
            except (TypeError, ValueError):
                continue
            if type(proposed) is list and len(proposed) == 4 and all(type(x) is int for x in proposed):
                choice = proposed
                break
        outputs[mode] = dict(expected=row["expected"], given=choice,
                             correct=sum(u == v for u, v in zip(row["expected"], choice or ())),
                             cost=cost(reply["usage"]["prompt_tokens"], reply["usage"]["completion_tokens"], FLASH))
    return outputs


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
            bench.record(REPORT, result)
        elif result != bench.files.load(REPORT):
            raise ValueError("Trace evidence model probe did not reproduce")
        print(json.dumps(result, indent=2))
