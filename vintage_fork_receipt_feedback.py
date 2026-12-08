"""Repair a model's correct but expensive receipt policy using executable cost feedback."""

import argparse
from dataclasses import asdict
import json
from random import Random

from campus_api import Campus, FLASH, cost
import vintage_fork_receipt_repair as first

files, policy, ROOT = first.files, first.policy, first.ROOT
PROTOCOL = first.PROTOCOL.with_name("vintage_fork_receipt_feedback_protocol.json")
FIT = first.FIT.with_name("vintage_fork_receipt_feedback_fit.json")
RESPONSES = FIT.with_name("vintage_fork_receipt_feedback_responses.json")
OUT = first.OUT.with_name("vintage_fork_receipt_feedback.json.gz")
SUMMARY = first.SUMMARY.with_name("vintage_fork_receipt_feedback_summary.json")
SEAL = first.SEAL.with_name("vintage_fork_receipt_feedback_sha256.json")


def registration():
    paths = (PROTOCOL, first.FIT, *[ROOT / p for p in first.registration()], ROOT / "vintage_fork_receipt_feedback.py")
    return {str(p.relative_to(ROOT)): files.sha(p.read_bytes()) for p in paths}


def amount(row):
    return row["quote_fee"] + row["check_fee"]


def passed(suites, patch, goal, fee, stamp):
    values = policy.score_witnesses(suites, patch, fee, stamp)
    return {tag: all(values[tag][n] == 0 for n in ("wrong_scope", "stale", "wrong_bit")) and amount(values[tag]) <= amount(g)
            for tag, g in goal.items()}


def make_prompt(suites, parent, goal, fee, stamp, arm, seed):
    runtime = policy.score_witnesses(suites, parent, fee, stamp)
    records = []
    for k, events in sorted(suites.items()):
        seen = [asdict(v) for v in events]
        for v in seen:
            v.pop("regional_cost")
        if arm == "executable_cost_test":
            expected = {"assert_cost_at_most": amount(goal[k]), "assert_wrong_scope_stale_or_bad_bit": 0}
        else:
            expected = {"reference_cost": amount(goal[k]), "reference_wrong_scope_stale_or_bad_bit": 0}
        records.append({"trial": k, "visits": seen, "parent": runtime[k], **expected})
    Random(seed).shuffle(records)
    return (
        "Debug this already executable financial-agent cache patch. It assigns a separate list of key fields to each notice and a mode to each delivery channel. The input names are archive, successor, entitlement, horizon_end, client. Notice type is automatically namespaced."
        " A published revision is a free event. The actual revision and bit listed in examples were obtained by paid authoritative checkouts in isolated two-visit replays. A client may differ across two visits to the same contract."
        " Modes: reuse returns the cache hit; push evicts when the published revision increases; check pays 1 to compare versions then pays 4 if a new receipt is issued, and doesn't check scope; conditional verifies scope and version in one request, paying 1 only if current and 4 total to refresh. fresh pays 4 always. Misses cost 4."
        " Return one executable repaired JSON object with exactly keys and modes, in the same format as the parent. Goal: keep every action correct while reaching the reference expense in these tests. Fix the cause in the general rule."
        " Parent: " + json.dumps(parent, separators=(",", ":")) + ". Evidence: " + json.dumps(records, separators=(",", ":"))
    )


def final_patch(text):
    valid = policy.parse_reply(text)
    if valid is not None:
        return valid
    if text is None:
        return None
    decoder = json.JSONDecoder()
    for i, c in enumerate(text):
        if c != "{":
            continue
        try:
            decoded, end = decoder.raw_decode(text[i:])
            if text[i + end:].strip() in ("", "```"):
                return policy.parse(decoded)
        except (TypeError, ValueError):
            continue
    return None


def freeze(client=None):
    cfg = files.load(first.PROTOCOL)
    arms = files.load(PROTOCOL)["arms"]
    parent_programs = files.load(first.FIT)["programs"]
    suites = policy.witness_suites()
    fees = cfg["receipt_fee"], cfg["stamp_fee"]
    reference = first.references()["minimal_adaptive"]
    expected = policy.score_witnesses(suites, reference, *fees)
    replies = files.load(RESPONSES) if RESPONSES.exists() else {}
    programs = {k: parent_programs[k] for k in ("fresh", "minimal_atomic", "minimal_adaptive", "induced/paired")}
    tests, attempts = {}, {}
    for seed in cfg["seeds"]:
        parent = parent_programs[f"paired/{seed}"]
        programs[f"parent/{seed}"] = parent
        tests[f"parent/{seed}"] = passed(suites, parent, expected, *fees)
        for arm in arms:
            name = f"{arm}/{seed}"
            source = make_prompt(suites, parent, expected, *fees, arm, seed)
            if name not in replies:
                if client is None:
                    raise ValueError(f"Missing archived cost feedback response for {name}")
                if first.MANIFEST.exists():
                    raise ValueError("The follow-up must be frozen before receiver download")
                replies[name] = {"prompt": source, "response": client.complete(source, f"vintage-fork-receipt-feedback/{name}", limit=470)}
                files.save(RESPONSES, replies)
                print(f"Captured cost-aware receipt feedback: {name}", flush=True)
            row = replies[name]
            if row["prompt"] != source:
                raise ValueError("Cached feedback reply does not match the frozen trace")
            proposed = final_patch(row["response"]["text"])
            attempts[name] = {"first_finish": row["response"].get("finish_reason"), "retried": proposed is None}
            if proposed is None:
                retry = name + "/retry"
                retry_prompt = source + "\nReturn the complete JSON patch now. Put its opening brace first and do not include analysis."
                if retry not in replies:
                    if client is None:
                        raise ValueError(f"Missing one bounded retry for {name}")
                    response = client.complete(retry_prompt, f"vintage-fork-receipt-feedback/{retry}", limit=2400)
                    replies[retry] = {"prompt": retry_prompt, "response": response}
                    files.save(RESPONSES, replies)
                    print(f"Captured bounded receipt repair retry: {name}", flush=True)
                recovered = replies[retry]
                if recovered["prompt"] != retry_prompt:
                    raise ValueError("Archived retry does not match the frozen evidence")
                attempts[name]["retry_finish"] = recovered["response"].get("finish_reason")
                proposed = final_patch(recovered["response"]["text"])
            tests[name] = passed(suites, proposed, expected, *fees) if proposed else None
            if proposed:
                programs[name] = proposed
    frozen = dict(binding=registration(), programs=programs, tests=tests, attempts=attempts, authority_reads=sum(map(len, suites.values())),
                  transcript=files.sha(RESPONSES.read_bytes()))
    first.study.valuation.interventions.scope.recorded(FIT, frozen)
    return frozen


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    for mode in ("live", "fit", "record"):
        group.add_argument(f"--{mode}", action="store_true")
    args = parser.parse_args()
    if args.live or args.fit:
        freeze(Campus(FLASH, flash_output_cap=2400) if args.live else None)
        print("Cost-aware receipt patches frozen", flush=True)
    else:
        frozen = freeze()
        result = first.evaluate(files.load(first.PROTOCOL), frozen)
        result["api_rmb"] = {name: cost(row["response"]["usage"]["prompt_tokens"], row["response"]["usage"]["completion_tokens"], FLASH)
                             for name, row in files.load(RESPONSES).items()}
        result["tests"] = frozen["tests"]
        result["attempts"] = frozen["attempts"]
        compact = {k: {n: v for n, v in row.items() if n != "trace"} for k, row in result["summary"].items()}
        files.save(OUT, result)
        files.save(SUMMARY, {"summary": compact, "tests": result["tests"], "attempts": result["attempts"], "api_rmb": result["api_rmb"]})
        paths = (FIT, OUT, SUMMARY, RESPONSES, first.SEAL, *(ROOT / f for f in registration()))
        hashes = {str(p.relative_to(ROOT)): files.sha(p.read_bytes()) for p in paths}
        if args.record:
            first.study.valuation.interventions.scope.recorded(SEAL, hashes)
        elif hashes != files.load(SEAL):
            raise ValueError("Receipt cost feedback did not reproduce")
