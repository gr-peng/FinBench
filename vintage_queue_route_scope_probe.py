"""Probe which receipt fields a model would retain in a reuse key."""

import argparse
from itertools import combinations, product
import json
import re

from campus_api import Campus, FLASH, cost
import vintage_queue_route_evidence_experiment as study

FIELDS = ("backend", "risk", "cached")
REQUESTS = study.SUMMARY.with_name(f"{study.NAME}_scope_requests.json")
REPLIES = study.SUMMARY.with_name(f"{study.NAME}_scope_responses.json")
REPORT = study.SUMMARY.with_name(f"{study.NAME}_scope_report.json")


def cases():
    designs = {
        "backend": (lambda b, r, c: b, lambda b, r, c: True),
        "backend_and_risk": (lambda b, r, c: b and r, lambda b, r, c: True),
        "backend_xor_cached": (lambda b, r, c: b ^ c, lambda b, r, c: True),
        "aliased_backend": (lambda b, r, c: b, lambda b, r, c: b == r),
        "aliased_xor": (lambda b, r, c: b ^ c, lambda b, r, c: b == c),
        "missed_joint_case": (lambda b, r, c: b and r, lambda b, r, c: not (b and r)),
    }
    for name, (truth, visible) in designs.items():
        full, observed = [], []
        for i, bits in enumerate(product((0, 1), repeat=3)):
            wire = 1 + i % 2
            row = {**dict(zip(FIELDS, bits, strict=True)), "wire": wire,
                   "canonical": 3 - wire if truth(*bits) else wire}
            full.append(row)
            if visible(*bits):
                observed.append(row)
        yield name, observed, full


def valid_key(rows, key):
    encodings = {}
    for row in rows:
        binding = tuple(row[field] for field in key)
        encodings.setdefault(binding, set()).add(row["wire"] != row["canonical"])
    return all(len(values) == 1 for values in encodings.values())


def minimum_keys(rows):
    valid = set()
    for width in range(len(FIELDS) + 1):
        for key in combinations(FIELDS, width):
            group = frozenset(key)
            if not any(previous < group for previous in valid) and valid_key(rows, key):
                valid.add(group)
    return valid


def query(rows):
    return ("A tool decodes stale wire values 1 and 2 by either keeping both as-is or swapping them. "
            "Within the observed rows, a reuse key is a subset of backend, risk, cached. Two rows with "
            "the same key values must agree on whether wire differs from canonical. An inclusion-minimal "
            "key is valid and no strict subset of it is valid. List ALL inclusion-minimal keys for "
            "the observed rows. The empty key is written [] inside keys. Return only JSON like "
            '{"keys":[["backend"],["risk"]]}. Do not predict unseen rows. Observed audits: ' + json.dumps(rows))


def parse(value):
    try:
        raw = json.loads(value)["keys"]
        if not isinstance(raw, list) or not raw:
            return None
        keys = []
        for key in raw:
            if (not isinstance(key, list) or any(field not in FIELDS for field in key)
                    or len(set(key)) != len(key)):
                return None
            keys.append(frozenset(key))
        return set(keys) if len(set(keys)) == len(keys) else None
    except (ValueError, TypeError, KeyError):
        return None


def ordered(keys):
    return sorted(sorted(key) for key in keys)


def reply_path(extended):
    return REPLIES.with_name(f"{REPLIES.stem}_extended.json") if extended else REPLIES


def probe(extended):
    prompts = study.files.load(REQUESTS)
    replies = study.files.load(reply_path(extended))
    if set(replies) != set(prompts):
        raise ValueError("Model probe responses are incomplete")
    board = {}
    for name, observed, full in cases():
        result = replies[name]
        if result["prompt"] != prompts[name] or prompts[name] != query(observed):
            raise ValueError("Model probe prompt changed")
        data = result["response"]
        text = data["text"] or ""
        strict = parse(text)
        fenced = re.findall(r"```(?:json)?\s*(\{[\s\S]*?\})\s*```", text)
        lines = text.strip().splitlines()
        final = fenced[-1] if fenced else lines[-1] if lines else ""
        selected = strict if strict is not None else parse(final)
        actual, observed_min = minimum_keys(full), minimum_keys(observed)
        board[name] = dict(visible=len(observed), expected=ordered(observed_min), held_out_valid=ordered(actual),
                           returned=ordered(selected) if selected is not None else None,
                           fit=selected == observed_min,
                           false_keys=ordered(k for k in (selected or ()) if not valid_key(full, k)),
                           false_empirical_keys=ordered(k for k in observed_min if not valid_key(full, k)),
                           cost=cost(data["usage"]["prompt_tokens"], data["usage"]["completion_tokens"], FLASH))
        if extended:
            board[name].update(strict_fit=strict == observed_min, finish_reason=data["finish_reason"])
    return board


def live(extended):
    path = reply_path(extended)
    replies = study.files.load(path) if path.exists() else {}
    limit = 2048 if extended else 256
    client = Campus(FLASH, flash_output_cap=limit)
    for name, prompt in study.files.load(REQUESTS).items():
        if name not in replies:
            result = client.complete(prompt, "vintage-queue-route-scope", limit=limit)
            replies[name] = dict(prompt=prompt, response=result)
            study.files.save(path, replies)
            print(f"Archived route-scope replies {len(replies)}/6", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--prepare", action="store_true")
    options.add_argument("--live", action="store_true")
    options.add_argument("--record", action="store_true")
    parser.add_argument("--extended", action="store_true")
    args = parser.parse_args()
    if args.prepare:
        study.record(REQUESTS, {name: query(rows) for name, rows, _ in cases()})
    elif args.live:
        live(args.extended)
    else:
        result = probe(args.extended)
        summary = REPORT.with_name(f"{REPORT.stem}_extended.json") if args.extended else REPORT
        if args.record:
            study.record(summary, result)
        elif result != study.files.load(summary):
            raise ValueError("Model scope probe did not reproduce")
        print(json.dumps(result, indent=2))
