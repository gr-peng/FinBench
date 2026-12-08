"""Compare persisted event edits with strong query-aware readers of the same histories."""

import argparse
import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor

import notice_scope_memory as mem
from notice_scope_evolution import corpus, decode, read, save

OUT = mem.RESULTS / "notice_history_readback.json"
RESPONSES = mem.RESULTS / "notice_readback_responses.jsonl"
PROTOCOL = mem.ROOT / "readback_protocol.json"
SIGNATURE = re.compile(r"\bSIGNATURES?\s+(?:Pursuant|In accordance)", re.I)
HISTORY = ("history_one_target", "history_batched")
HYBRID = "previous_edits_batched"
TASK = (
    "Maintain the set of named original statements or audit opinions under non-reliance in this "
    "one disclosure lineage. A later corrected statement does not automatically reinstate the original. "
    "For every supplied target give its membership immediately after each supplied notice, in order. "
    "1 means included, 0 means outside the set, ? means unknown. Follow references within the supplied "
    "text and inherit the existing scope when only a communication or an exhibit changes. Use the "
    "fiscal period end and distinguish annual and interim originals. Return only a JSON object mapping "
    "each exact target string to a string of membership digits. "
)


def passage(doc):
    span = mem.section(doc)
    end = SIGNATURE.search(span.text)
    return span.text[:end.start()] if end else span.text


def ask(bank, passages, targets, prior=None):
    count = len(passages)
    prompt = TASK + f"Return {count} digit(s) for each target."
    if prior is not None:
        prompt += (" The stored state immediately before this notice is supplied per target as "
                   "1, 0 or ?. It may contain errors.\nPrior state: " +
                   json.dumps({t: {True: "1", False: "0", None: "?"}[prior[t]] for t in targets}, sort_keys=True))
    prompt += "\nTargets: " + json.dumps(targets)
    for i, source in enumerate(passages, 1):
        prompt += f"\nBEGIN NOTICE {i}\n{source}\nEND NOTICE {i}\n"
    response = bank.get(prompt)
    parsed = decode(response)
    states = {}
    for target in targets:
        bits = parsed.get(target)
        states[target] = ([{"1": True, "0": False, "?": None}[b] for b in bits]
                          if isinstance(bits, str) and re.fullmatch(f"[01?]{{{count}}}", bits)
                          else [None] * count)
    return {"states": states, "key": response["key"], "prompt_tokens": response["usage"]["prompt_tokens"],
            "completion_tokens": response["usage"]["completion_tokens"]}


def report(spec, predictions, ingestion, replies):
    cases = []
    for chain, entry in sorted(spec.items()):
        for target, truth in entry["targets"].items():
            predicted = predictions[chain][target]
            for i in (0, 1):
                row = mem.grade(predicted[i], predicted[2], truth[i] == "1", truth[2] == "1")
                cases.append({"chain": chain, "target": target, "earlier_version": i, **row})
    totals = {k: sum(r[k] for r in cases) for k in (
        "action_correct", "both_states_correct", "unsafe_reuse", "unnecessary_refresh"
    )}
    costs = {key: sum(r[key] for r in [*ingestion, *replies]) for key in ("prompt_tokens", "completion_tokens")}
    return {"summary": {**totals, **costs, "n": len(cases), "defer": sum(r["action"] == "defer" for r in cases),
                        "ingest_calls": len(ingestion), "query_calls": len(replies)},
            "query_keys": [r["key"] for r in replies], "cases": cases}


def run(live=False):
    from campus_api import Campus, FLASH
    from scope_experiment import FlashBank

    _, docs = corpus()
    spec = read(mem.ROOT / "history.json")["chains"]
    programs = read(mem.LEDGER)
    bank = FlashBank(Campus(FLASH) if live else None, cache_path=RESPONSES,
                     label="notice_history_readback", ordinary_limit=260)
    compiled = {}
    inputs = {}
    for chain, entry in sorted(spec.items()):
        inputs[chain] = [passage(docs[a]) for a in entry["events"]]
        compiled[chain] = {}
        for target in entry["targets"]:
            history = []
            state = False
            for accession in entry["events"]:
                state = mem.membership(state, programs[accession], target, "event_updates")
                history.append(state)
            compiled[chain][target] = history
    jobs = []
    for chain, entry in sorted(spec.items()):
        targets = sorted(entry["targets"])
        jobs.extend((HISTORY[0], chain, [t], inputs[chain], None) for t in targets)
        jobs.append((HISTORY[1], chain, targets, inputs[chain], None))
        prior = {t: compiled[chain][t][1] for t in targets}
        jobs.append((HYBRID, chain, targets, inputs[chain][-1:], prior))

    def one(job):
        profile, chain, targets, sources, prior = job
        return profile, chain, ask(bank, sources, targets, prior)

    profiles = (*HISTORY, HYBRID)
    records = {p: [] for p in profiles}
    predictions = {p: {c: {} for c in spec} for p in profiles}
    with ThreadPoolExecutor(max_workers=3) as pool:
        for profile, chain, result in pool.map(one, jobs):
            records[profile].append(result)
            for target, bits in result["states"].items():
                predictions[profile][chain][target] = compiled[chain][target][:2] + bits if profile == HYBRID else bits
    full = sorted({e for chain in spec.values() for e in chain["events"]})
    past = sorted({e for chain in spec.values() for e in chain["events"][:2]})
    outcomes = {"query_blind_edits": report(spec, compiled, [programs[a] for a in full], [])}
    for profile in profiles:
        ingested = [programs[a] for a in past] if profile == HYBRID else []
        outcomes[profile] = report(spec, predictions[profile], ingested, records[profile])
    save(OUT, {"protocol_sha256": hashlib.sha256(PROTOCOL.read_bytes()).hexdigest(),
               "edits_sha256": hashlib.sha256(mem.LEDGER.read_bytes()).hexdigest(), "arms": outcomes})
    print(json.dumps({k: v["summary"] for k, v in outcomes.items()}), flush=True)
    return outcomes


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live-campus", action="store_true")
    run(parser.parse_args().live_campus)
