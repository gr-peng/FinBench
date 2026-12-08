"""Measure what an agent must preserve when identical current notices meet different caches."""

import argparse
import json
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from hashlib import sha256

from native_route_bench import OUT as RESULTS
from notice_scope_evolution import ROOT, corpus, decode, read, save

ARCHIVE = RESULTS / "notice_memory_responses.jsonl"
LEDGER = RESULTS / "notice_memory_edits.json"
OUT = RESULTS / "notice_scope_memory.json"
OPS = {"replace", "extend", "remove", "keep", "clear", "unknown"}
START = re.compile(r"\bExplanatory Note\b|\bItem\s+4\.0[12]\s*(?:\([abc]\))?\s*[.:–-]?\s*(?:Non.Reliance|Changes? in)", re.I)


def section(doc, size=12100):
    hit = START.search(doc.body[:25000])
    start = hit.start() if hit else 0
    return doc.span(start, min(len(doc.body), start + size))


def decode_ranges(value):
    if not isinstance(value, list) or len(value) > 32:
        return None
    valid = []
    for triple in value:
        if not isinstance(triple, list) or len(triple) != 3:
            return None
        kind, first, last = triple
        if kind not in ("annual", "interim") or not isinstance(first, str) or not isinstance(last, str):
            return None
        try:
            if date.fromisoformat(first).isoformat() != first or date.fromisoformat(last).isoformat() != last or first > last:
                return None
        except ValueError:
            return None
        valid.append(triple)
    return valid


def compile_event(bank, doc, instruction=""):
    snippet = section(doc)
    guidance = f"Additional persistent compiler instruction: {instruction}\n" if instruction else ""
    prompt = (
        "Compile a durable update to a ledger tracking the prior financial statements or audit opinions "
        "under non-reliance in this notice lineage. Future questions are unknown. Read the actual decision, "
        "including any paragraphs incorporated by reference. A corrected presentation in a subsequent "
        "filing does not by itself reinstate an original filing. Classify the update with op replace "
        "(complete newly specified scope, including first notice), extend (add to prior set), remove "
        "(remove specified periods), clear (withdraw the entire prior non-reliance conclusion), keep "
        "(no change to the inherited membership), or unknown. When the scope is enumerated or unambiguously "
        "ranges across quarters or years, return inclusive ranges of affected fiscal period ends, "
        "each as [annual or interim, YYYY-MM-DD, YYYY-MM-DD]. Give a point interval for a single period. "
        "Separate annual and interim. For keep or clear use an empty list. Do not include merely cited events "
        "or unaffected comparative years. Supply one verbatim short contiguous quote from the source "
        "that supports the operation. Return JSON only as {op,ranges,quote}. The dates are fiscal period ends.\n"
        + guidance + snippet.text
    )
    row = bank.get(prompt)
    data = decode(row)
    op = data.get("op")
    ranges = decode_ranges(data.get("ranges"))
    if (not isinstance(op, str) or op not in OPS or ranges is None or
            (op in {"replace", "extend", "remove"} and not ranges) or
            (op in {"keep", "clear"} and ranges)):
        op, ranges = "unknown", []
    quote = data.get("quote")
    offset = snippet.text.find(quote) if isinstance(quote, str) and len(quote.strip()) > 3 else -1
    start = snippet.start + offset
    receipt = ({"sha256": doc.source, "start": start, "end": start + len(quote),
                "text": quote} if offset >= 0 else None)
    return {"op": op, "ranges": ranges or [], "receipt": receipt, "source_sha256": doc.source,
            "model_key": row["key"], "prompt_tokens": row["usage"]["prompt_tokens"],
            "completion_tokens": row["usage"]["completion_tokens"]}


def membership(value, program, target, policy):
    kind, period = target.split()
    op, intervals = program["op"], program["ranges"]
    if policy == "require_quote" and not program["receipt"]:
        return None
    if op == "unknown":
        return None
    hit = any(k == kind and a <= period <= b for k, a, b in intervals)
    if policy == "reset_each":
        return hit if op not in {"clear", "remove", "keep"} else False
    if policy == "union_only":
        return True if hit and op in {"replace", "extend"} else value
    if op == "replace":
        return hit
    if op == "clear":
        return False
    if op == "extend" and hit:
        return True
    if op == "remove" and hit:
        return False
    return value


def grade(old, new, want_old, want_new):
    action = "defer" if None in (old, new) else "keep" if old == new else "refresh"
    expected = "keep" if want_old == want_new else "refresh"
    return {"old": old, "current": new, "action": action, "action_correct": action == expected,
            "both_states_correct": (old, new) == (want_old, want_new),
            "unsafe_reuse": action == "keep" and expected == "refresh",
            "unnecessary_refresh": action == "refresh" and expected == "keep"}


def cases(archive, programs, docs):
    rows = []
    profiles = ("reset_each", "union_only", "event_updates", "require_quote")
    for chain, entry in archive.items():
        evs = entry["events"]
        for target, bits in entry["targets"].items():
            true_states = tuple(b == "1" for b in bits)
            if len(true_states) != len(evs) or len(evs) != 3:
                raise ValueError("Expected three chronological states per query family")
            # This signature represents everything available to the current-only reader.
            current_input = json.dumps([target, docs[evs[2]].body], ensure_ascii=False).encode()
            visible = sha256(current_input).hexdigest()
            forecasts = {}
            for policy in profiles:
                history, memory = [], False
                for event in evs:
                    memory = membership(memory, programs[event], target, policy)
                    history.append(memory)
                forecasts[policy] = history
            for i in (0, 1):
                old, current = true_states[i], true_states[2]
                metrics = {p: grade(s[i], s[2], old, current) for p, s in forecasts.items()}
                rows.append({"chain": chain, "target": target, "current_input_sha256": visible,
                             "earlier": evs[i], "current": evs[2], "previous_state": old,
                             "current_state": current, "desired": "keep" if old == current else "refresh",
                             "variants": metrics})
    return rows


def current_bound(rows):
    groups = defaultdict(Counter)
    for row in rows:
        groups[row["current_input_sha256"]][row["desired"]] += 1
    mixed = {k: v for k, v in groups.items() if len(v) > 1}
    return {"n": len(rows), "identical_input_groups": len(groups), "conflicting_groups": len(mixed),
            "max_correct": sum(max(v.values()) for v in groups.values()),
            "conflicting_n": sum(sum(v.values()) for v in mixed.values()),
            "conflicting_max_correct": sum(max(v.values()) for v in mixed.values())}


def run(live=False, compile_edits=False):
    manifest, docs = corpus()
    archive = read(ROOT / "history.json")["chains"]
    filings = manifest["filings"]
    events = sorted({a for c in archive.values() for a in c["events"]})
    for chain in archive.values():
        arrivals = [filings[a]["acceptanceDateTime"] for a in chain["events"]]
        if arrivals != sorted(arrivals) or len(set(arrivals)) != 3 or len({filings[a]["cik"] for a in chain["events"]}) != 1:
            raise ValueError("Misaligned historical evidence")
    if compile_edits:
        from campus_api import Campus, FLASH
        from scope_experiment import FlashBank

        bank = FlashBank(Campus(FLASH) if live else None, cache_path=ARCHIVE,
                         label="notice_scope_memory", ordinary_limit=480)
        with ThreadPoolExecutor(max_workers=3) as pool:
            edits = dict(pool.map(lambda a: (a, compile_event(bank, docs[a])), events))
        save(LEDGER, edits)
    programs = read(LEDGER)
    if set(programs) != set(events):
        raise ValueError("Incomplete or unexpected persisted scope edits")
    for a, program in programs.items():
        doc = docs[a]
        if program["source_sha256"] != doc.source:
            raise ValueError("Source identity changed")
        s = program["receipt"]
        if s and (s["sha256"] != doc.source or not 0 <= s["start"] < s["end"] <= len(doc.body)
                  or doc.body[s["start"]:s["end"]] != s["text"]):
            raise ValueError("Invalid saved source span")
    rows = cases(archive, programs, docs)
    totals = {}
    for policy in rows[0]["variants"]:
        scores = [r["variants"][policy] for r in rows]
        totals[policy] = {
            "n": len(rows), "defer": sum(s["action"] == "defer" for s in scores),
            **{key: sum(s[key] for s in scores) for key in
               ("action_correct", "both_states_correct", "unsafe_reuse", "unnecessary_refresh")},
        }
    summary = {"bound": current_bound(rows), "policies": totals,
               "notice_reads": len(programs), "prompt_tokens": sum(p["prompt_tokens"] for p in programs.values()),
               "completion_tokens": sum(p["completion_tokens"] for p in programs.values()),
               "supported_edits": sum(p["receipt"] is not None for p in programs.values())}
    save(OUT, {"summary": summary, "rows": rows, "ledger_sha256": sha256(LEDGER.read_bytes()).hexdigest()})
    print(json.dumps(summary, sort_keys=True), flush=True)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--compile", action="store_true")
    p.add_argument("--live-campus", action="store_true")
    flags = p.parse_args()
    run(compile_edits=flags.compile or flags.live_campus, live=flags.live_campus)
