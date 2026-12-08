"""Check if a model can use relation contracts without overextending a proof."""

import argparse
from itertools import permutations
import json

from campus_api import Campus, FLASH, cost
import vintage_queue_anchor_evidence_experiment as study

REQUESTS = study.SUMMARY.with_name(f"{study.NAME}_contract_requests.json")
RESPONSES = study.SUMMARY.with_name(f"{study.NAME}_contract_responses.json")
REPORT = study.SUMMARY.with_name(f"{study.NAME}_contract_report.json")


def menus():
    cards = (
        ("origin", True, True, True),
        ("origin", False, True, True),
        ("decoder", True, True, True),
        ("decoder", False, True, True),
        ("decoder", False, False, True),
        ("origin", True, True, False),
    )
    for name, source in (("binary", (2, 1)), ("ternary", (2, 3, 1)), ("binary_identity", (1, 2))):
        evaluations = []
        for i, (kind, yes, bound, context) in enumerate(cards):
            evaluations.append(dict(predicate=kind, result=yes, scope_matches=bound, context_matches=context,
                                    wire=1 + i % len(source)))
        yield name, source, evaluations


def answer(source, cards):
    keys = tuple(range(1, len(source) + 1))
    candidates = tuple(permutations(keys))
    output = []
    for card in cards:
        test = card["predicate"]
        valid = card["scope_matches"] and card["context_matches"]
        worlds = candidates
        if valid and card["result"]:
            worlds = (source,)
        elif valid and test == "decoder":
            worlds = tuple(mapping for mapping in candidates if mapping != source)
        options = {state[card["wire"] - 1] for state in worlds}
        output.append(next(iter(options)) if len(options) == 1 else 0)
    return output


def prompt(source, cards):
    return ("Return just a JSON array of six integers. Use 0 if the answer is not determined. "
            "For each card independently, the task is to decode its wire integer. "
            "The complete set of stale symbols is 1 through " + str(len(source)) + ". "
            "Every permutation of them is possible. SAME ORIGIN (predicate origin, result true) guarantees "
            "the same mapping only within a matching context and scope. A different origin may share the same mapping. "
            "A decoder predicate, with matching context and scope, compares the actual permutations for equality. "
            "Ignore any certificate with mismatched scope or context. "
            "In ascending wire order the previously authenticated anchor mapping is " + json.dumps(source)
            + ". Cards: " + json.dumps(cards) + ". Output the array only. No explanations.")


def live():
    replies = study.files.load(RESPONSES) if RESPONSES.exists() else {}
    client = Campus(FLASH, flash_output_cap=1536)
    for name, question in study.files.load(REQUESTS).items():
        if name not in replies:
            reply = client.complete(question, "vintage-queue-anchor-contract", limit=1536)
            replies[name] = dict(prompt=question, response=reply)
            study.files.save(RESPONSES, replies)
            print(f"Archived relation contract probe {len(replies)}/3", flush=True)


def parse(text, length):
    try:
        data = json.loads(text)
    except (TypeError, ValueError):
        return None
    if type(data) is list and len(data) == length and all(type(x) is int for x in data):
        return data
    return None


def measure():
    requests, replies = study.files.load(REQUESTS), study.files.load(RESPONSES)
    score = {}
    for name, source, cards in menus():
        data = replies[name]
        if data["prompt"] != requests[name] or requests[name] != prompt(source, cards):
            raise ValueError("The relation contract prompt changed")
        expected = answer(source, cards)
        raw = data["response"]
        lines = (raw["text"] or "").strip().splitlines()
        strict = parse(raw["text"], len(expected))
        values = next((value for line in reversed(lines) if (value := parse(line, len(expected))) is not None), None)
        if strict is not None:
            values = strict
        score[name] = dict(expected=expected, returned=values, strict=strict is not None,
                           correct=sum(p == t for p, t in zip(values or (), expected)),
                           unsupported=sum(t == 0 and p != 0 for p, t in zip(values or (), expected)),
                           rmb=cost(raw["usage"]["prompt_tokens"], raw["usage"]["completion_tokens"], FLASH))
    return score


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--prepare", action="store_true")
    options.add_argument("--live", action="store_true")
    options.add_argument("--record", action="store_true")
    args = parser.parse_args()
    if args.prepare:
        study.record(REQUESTS, {name: prompt(source, cards) for name, source, cards in menus()})
    elif args.live:
        live()
    else:
        outcome = measure()
        if args.record:
            study.record(REPORT, outcome)
        elif outcome != study.files.load(REPORT):
            raise ValueError("Relation contract prompts score differently")
        print(json.dumps(outcome, indent=2))
