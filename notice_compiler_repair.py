"""Test whether one failure can teach a query-blind compiler to maintain evidence scope."""

import argparse
import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from itertools import combinations

import notice_history_readback as direct
import notice_scope_evolution as evo
import notice_scope_memory as mem
import notice_scope_validation as validation
from freeze_notice_amendments import DATA, candidates, index, save_filing

ROOT = DATA / "notice_compiler_repair"
PROTOCOL = ROOT / "protocol.json"
PATCH = mem.RESULTS / "notice_compiler_patch.json"
RESPONSES = mem.RESULTS / "notice_compiler_responses.jsonl"
OUT = mem.RESULTS / "notice_compiler_repair.json"
GUARD_PROTOCOL = ROOT / "guard_protocol.json"
GUARD = mem.RESULTS / "notice_compiler_guard.json"
SEARCH_PROTOCOL = ROOT / "search_protocol.json"
SEARCH = mem.RESULTS / "notice_compiler_guard_search.json"
FIXED_GUARD = {"when": "replace", "all": ["letter", "does not amend"], "none": [], "then": "keep"}
FIXED = ("Attribute each statement about non-reliance to its author and decision time. "
         "A summary, example, accountant letter or description of an earlier decision does not "
         "replace the inherited determination unless an authorized new decision changes its scope.")
TARGET = "annual 2025-06-30"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def model_bank(live):
    from campus_api import Campus, FLASH
    from scope_experiment import FlashBank
    return FlashBank(Campus(FLASH) if live else None, cache_path=RESPONSES,
                     label="notice_compiler_repair", ordinary_limit=480)


def credited(usage, what):
    return {k: sum(r[k] for r in usage) for k in what}


def states(programs, events, targets):
    answer = {}
    for target in targets:
        state, bits = False, []
        for accession in events:
            state = mem.membership(state, programs[accession], target, "event_updates")
            bits.append(state)
        answer[target] = bits
    return answer


def training_check(old, changed, reference):
    regressions = sum(o == g and n != g for t, truth in reference.items()
                      for o, n, g in zip(old[t], changed[t], truth, strict=True))
    fixed = changed[TARGET][-1] == reference[TARGET][-1] and old[TARGET][-1] != reference[TARGET][-1]
    return fixed, regressions


def fit(live=False):
    bank = model_bank(live)
    _, docs = evo.corpus()
    chain = evo.read(mem.ROOT / "history.json")["chains"]["oz"]
    events = chain["events"]
    old = evo.read(mem.LEDGER)
    trace = {
        "previous_compiled_update": {k: old[events[-2]][k] for k in ("op", "ranges")},
        "failed_update": {k: old[events[-1]][k] for k in ("op", "ranges", "receipt")},
        "incident": "FY2025 was already under non-reliance. It remains under non-reliance after this supplement.",
    }
    prompt = (
        "Edit the persistent instruction of a compiler that turns notices into replace, extend, remove, "
        "clear or keep operations on named original financial statements. Its output will be computed "
        "before future questions are known. Study this single failed trace and its actual source, and "
        "write one general instruction that would prevent this kind of scope error while still allowing "
        "genuine additions, removals and reversals. Use at most 90 words. Exclude company names, "
        "calendar dates, accession numbers and target-specific exceptions. Return JSON {instruction}.\n"
        + json.dumps(trace, ensure_ascii=False) + "\n" + direct.passage(docs[events[-1]])
    )
    result = bank.get(prompt)
    instruction = evo.decode(result).get("instruction")
    if (not isinstance(instruction, str) or not 3 <= len(instruction.split()) <= 90
            or re.search(r"\b(?:19\d\d|20\d\d|OZ|Vision)\b", instruction, re.I)):
        raise ValueError("Proposed instruction outside edit interface")
    edited = {a: mem.compile_event(bank, docs[a], instruction) for a in events}
    reference = {t: [c == "1" for c in bits] for t, bits in chain["targets"].items()}
    original = states(old, events, reference)
    changed = states(edited, events, reference)
    fixed, regressions = training_check(original, changed, reference)
    bill = credited(edited.values(), ("prompt_tokens", "completion_tokens"))
    for k in bill:
        bill[k] += result["usage"][k]
    saved = {"attempted": instruction, "deployed": instruction if fixed and not regressions else "",
             "seed_fixed": fixed, "regressions": regressions, "model_key": result["key"], "maintenance_tokens": bill,
             "seed_old": original, "seed_new": changed, "seed_reference": reference, "seed_edits": edited,
             "fixed_comparator": FIXED, "protocol_sha256": digest(PROTOCOL)}
    evo.save(PATCH, saved)
    print("Seed fixed", fixed, "regressions", regressions, "adopted", bool(saved["deployed"]), flush=True)
    return saved


def valid_guard(rule):
    if (not isinstance(rule, dict) or set(rule) != {"when", "all", "none", "then"}
            or rule["when"] not in ("replace", "extend") or rule["then"] not in ("keep", "extend")
            or not isinstance(rule["all"], list) or not 1 <= len(rule["all"]) <= 3
            or not isinstance(rule["none"], list) or len(rule["none"]) > 2):
        return False
    return all(isinstance(s, str) and 3 <= len(s) <= 95 and s == s.strip()
               and not re.search(r"[\d\r\n]|\b(?:OZ|Vision|Boladale|Lawal)\b", s, re.I)
               for s in rule["all"] + rule["none"])


def guarded(program, doc, rule):
    if not rule or program["op"] != rule["when"]:
        return program, []
    span = mem.section(doc)
    view = span.text[:2500]
    hits = [re.search(re.escape(s), view, re.I) for s in rule["all"]]
    if not all(hits) or any(re.search(re.escape(s), view, re.I) for s in rule["none"]):
        return program, []
    quotes = [{"sha256": doc.source, "start": span.start + h.start(), "end": span.start + h.end(),
               "text": h[0]} for h in hits]
    return {**program, "op": rule["then"], "ranges": [] if rule["then"] == "keep" else program["ranges"],
            "receipt": quotes[0]}, quotes


def fit_guard(live=False):
    fitted, programs = evo.read(PATCH), evo.read(mem.LEDGER)
    chain = evo.read(mem.ROOT / "history.json")["chains"]["oz"]
    events, reference = chain["events"], fitted["seed_reference"]
    _, docs = evo.corpus()
    original = states(programs, events, reference)
    bank = model_bank(live)
    context = {"previous_update": {k: programs[events[-2]][k] for k in ("op", "ranges")},
               "failed_update": {k: programs[events[-1]][k] for k in ("op", "ranges", "receipt")},
               "counterexample": "The FY2025 original was already under non-reliance and remains so."}
    base_prompt = (
        "Write a reusable executable guard for a financial-statement non-reliance compiler. Given the "
        "original compiler proposal, a match deterministically rewrites its operation. Write a JSON "
        "object with when (replace or extend), all (one to three short exact literal phrases which must "
        "all occur), none (zero to two exclusion phrases) and then (keep or extend). For keep the ranges "
        "are discarded; for extend they are added to the inherited set. Matches are case-insensitive "
        "substrings in the first 2500 characters shown. Use general phrases that identify the semantic "
        "error while protecting substantive scope changes. No digits, names, dates or identifiers. "
        "The guard is applied before future questions. Return only the JSON.\n"
        + json.dumps(context, ensure_ascii=False) + "\n" + mem.section(docs[events[-1]]).text[:2500]
    )
    feedback, attempts, adopted = "", [], None
    for _ in range(2):
        raw = bank.get(base_prompt + feedback)
        rule = evo.decode(raw)
        valid = valid_guard(rule)
        edits, hits = {}, {}
        for a in events:
            edits[a], hits[a] = guarded(programs[a], docs[a], rule if valid else None)
        predicted = states(edits, events, reference)
        fixed, regressions = training_check(original, predicted, reference)
        attempts.append({"rule": rule, "valid": valid, "fixed": fixed, "regressions": regressions,
                         "hits": hits, "predictions": predicted, "model_key": raw["key"],
                         "prompt_tokens": raw["usage"]["prompt_tokens"],
                         "completion_tokens": raw["usage"]["completion_tokens"]})
        if valid and fixed and not regressions:
            adopted = rule
            break
        feedback = "\nPrevious candidate and observed training execution: " + json.dumps({
            "rule": rule, "valid": valid, "fired_on_failed_notice": bool(hits[events[-1]]),
            "remaining_seed_error": not fixed, "new_regressions": regressions,
        }, ensure_ascii=False) + "\nReturn one revised rule."
    evo.save(GUARD, {"attempts": attempts, "deployed": adopted, "fixed_comparator": FIXED_GUARD,
                     "prompt_patch_sha256": digest(PATCH), "protocol_sha256": digest(GUARD_PROTOCOL)})
    print("Guard accepted", bool(adopted), "attempts", len(attempts), flush=True)


def fit_search():
    original_fit, attempted = evo.read(PATCH), evo.read(GUARD)["attempts"]
    programs = evo.read(mem.LEDGER)
    _, docs = evo.corpus()
    chain = evo.read(mem.ROOT / "history.json")["chains"]["oz"]
    events, reference = chain["events"], original_fit["seed_reference"]
    original = states(programs, events, reference)
    rules = [a["rule"] for a in attempted if a["valid"]]
    phrases = sorted({s for r in rules for s in r["all"] + r["none"]})
    accepted, tested = [], 0
    for when in sorted({r["when"] for r in rules}):
        for length in (1, 2):
            for need in combinations(phrases, length):
                for exclude in ([], *([s] for s in phrases if s not in need)):
                    for then in ("keep", "extend"):
                        candidate = {"when": when, "all": list(need), "none": exclude, "then": then}
                        edits = {a: guarded(programs[a], docs[a], candidate) for a in events}
                        predicted = states({a: p for a, (p, hits) in edits.items()}, events, reference)
                        fixed, regressions = training_check(original, predicted, reference)
                        tested += 1
                        if fixed and not regressions:
                            rank = (len(need) + len(exclude), sum(bool(hits) for p, hits in edits.values()))
                            accepted.append((rank, candidate))
    best = min((rank for rank, _ in accepted), default=None)
    tied = [r for rank, r in accepted if rank == best]
    ordered = sorted(tied, key=lambda r: (r["then"] != "keep", sum(map(len, r["all"] + r["none"])),
                                           json.dumps(r, sort_keys=True)))
    evo.save(SEARCH, {"protocol_sha256": digest(SEARCH_PROTOCOL), "guard_sha256": digest(GUARD),
                      "phrases": phrases, "tested": tested, "accepted": len(accepted), "tied": ordered,
                      "selected": ordered[0] if ordered else None})
    print("Tested", tested, "accepted", len(accepted), "tied", len(ordered), flush=True)


def consensus(predictions):
    if not predictions:
        raise ValueError("No candidate predictions")
    return {a: {target: [x[0] if all(v == x[0] for v in x) else None
                         for x in zip(*(p[a][target] for p in predictions), strict=True)]
                for target in row} for a, row in predictions[0].items()}


def harvest():
    frozen = evo.read(PATCH)
    if frozen["protocol_sha256"] != digest(PROTOCOL):
        raise ValueError("Protocol changed after fitting")
    excluded = set(evo.read(validation.ROOT / "manifest.json")["excluded_ciks"])
    excluded.update(f["cik"] for f in evo.read(validation.ROOT / "manifest.json")["filings"].values())
    search = index("2023-01-01", "2023-12-31", phrase=None)
    first = {}
    for a, record in sorted(search["primary"].items(), key=lambda v: (v[1]["filed"], v[0])):
        if record["cik"] not in excluded:
            first.setdefault(record["cik"], {a: record})
    order = sorted(first, key=lambda c: hashlib.sha256(f"notice-compiler-2023-v1/{c}".encode()).hexdigest())
    selected = {c: first[c] for c in order[:8]}
    with ThreadPoolExecutor(max_workers=3) as pool:
        groups = list(pool.map(candidates, selected.items()))
        filings = list(pool.map(partial(save_filing, root=ROOT), [f for group in groups for f in group]))
    evo.save(ROOT / "manifest.json", {"search": search, "excluded_ciks": sorted(excluded),
             "eligible_new_issuers": len(first), "primary": [a for s in selected.values() for a in s],
             "filings": {f["accessionNumber"]: f for f in filings}, "patch_sha256": digest(PATCH)})
    print("Search hits", search["total_hits"], "eligible issuers", len(first), "selected", len(selected),
          "documents", len(filings), flush=True)


def grade_panel(rows, predictions, usage):
    cases, issuer_exact = [], []
    for a, case in rows.items():
        joint = []
        for target, bits in case["targets"].items():
            old, new = predictions[a][target]
            item = mem.grade(old, new, bits[0] == "1", bits[1] == "1")
            joint.append(item["both_states_correct"])
            cases.append({"amendment": a, "target": target, **item})
        issuer_exact.append(sum(joint) / len(joint))
    costs = credited(usage, ("prompt_tokens", "completion_tokens"))
    counts = {k: sum(case[k] for case in cases) for k in ("both_states_correct", "action_correct",
                                                          "unsafe_reuse", "unnecessary_refresh")}
    return {"summary": {**costs, **counts, "calls": len(usage), "n": len(cases), "issuers": len(rows),
                        "issuer_macro_both_states": sum(issuer_exact) / len(issuer_exact),
                        "defer": sum(row["action"] == "defer" for row in cases)}, "cases": cases}


def guard_coverage(selected, human):
    # Count possible text matches irrespective of the upstream proposed operation.
    sources = {}
    for root in (mem.ROOT, validation.ROOT, ROOT):
        m = evo.read(root / "manifest.json")
        docs = validation.documents(root, m)
        sources[root.name] = {"documents": len(docs)}
        for name, rule in (("selected", selected), ("human", human)):
            sources[root.name][name] = [a for a, d in docs.items()
                                        if guarded({"op": "replace", "ranges": []}, d, rule)[1]]
    return sources


def patch_impact(before, after):
    previous = {(v["amendment"], v["target"]): v for v in before["cases"]}
    result = {"n": len(previous), "endpoints_changed": 0, "endpoint_gains": 0,
              "endpoint_regressions": 0, "actions_changed": 0}
    for row in after["cases"]:
        old = previous[row["amendment"], row["target"]]
        result["endpoints_changed"] += (old["old"], old["current"]) != (row["old"], row["current"])
        result["endpoint_gains"] += not old["both_states_correct"] and row["both_states_correct"]
        result["endpoint_regressions"] += old["both_states_correct"] and not row["both_states_correct"]
        result["actions_changed"] += old["action"] != row["action"]
    return result


def run(live=False):
    manifest, audit, frozen = evo.read(ROOT / "manifest.json"), evo.read(ROOT / "audit.json"), evo.read(PATCH)
    if (set(audit) != set(manifest["primary"]) or manifest["patch_sha256"] != digest(PATCH)
            or frozen["protocol_sha256"] != digest(PROTOCOL)):
        raise ValueError("Prospective cohort and policy must match the freeze")
    docs = validation.documents(ROOT, manifest)
    rows = {a: r for a, r in audit.items() if r.get("targets")}
    for a, r in rows.items():
        pair = evo.source_pair(docs, manifest["filings"], a, r["parent"])
        if (not all(c and c in pair[k].body for k, c in r["cues"].items()) or
                set(r["cues"]) != set(pair) or any(not re.fullmatch("[01]{2}", b) for b in r["targets"].values())):
            raise ValueError(f"Unverifiable source or labels for {a}")
    issuer_ids = {manifest["filings"][a]["cik"] for a in audit}
    if len(audit) != len(issuer_ids) or issuer_ids.intersection(manifest["excluded_ciks"]):
        raise ValueError("Repeated issuer in prospective repair cohort")
    bank = model_bank(live)
    events = sorted(set(rows) | {r["parent"] for r in rows.values()})
    guard = evo.read(GUARD)
    if guard["prompt_patch_sha256"] != digest(PATCH) or guard["protocol_sha256"] != digest(GUARD_PROTOCOL):
        raise ValueError("Mismatch in executable guard freeze")
    outcomes, saved = {}, {}
    with ThreadPoolExecutor(max_workers=3) as pool:
        for arm, instruction in (("original", ""), ("human_fixed", frozen["fixed_comparator"]),
                                 ("model_proposed", frozen["attempted"])):
            edits = dict(pool.map(lambda a: (a, mem.compile_event(bank, docs[a], instruction)), events))
            results = {a: states(edits, (r["parent"], a), r["targets"]) for a, r in rows.items()}
            saved[arm] = edits
            outcomes[arm] = grade_panel(rows, results, list(edits.values()))
        def read_pair(a):
            r = rows[a]
            return a, direct.ask(bank, [direct.passage(docs[e]) for e in (r["parent"], a)], sorted(r["targets"]))
        answers = dict(pool.map(read_pair, sorted(rows)))
    outcomes["batch_history"] = grade_panel(rows, {a: v["states"] for a, v in answers.items()}, list(answers.values()))
    previous = {a: states(saved["original"], [r["parent"]], r["targets"]) for a, r in rows.items()}
    unchanged = {a: {t: [bits[0], bits[0]] for t, bits in targets.items()} for a, targets in previous.items()}
    outcomes["carry_prior"] = grade_panel(rows, unchanged, [saved["original"][p] for p in sorted({
        r["parent"] for r in rows.values()
    })])
    activations = {}
    search = evo.read(SEARCH)
    if search["guard_sha256"] != digest(GUARD) or search["protocol_sha256"] != digest(SEARCH_PROTOCOL):
        raise ValueError("Mismatch in evidence search freeze")
    candidates_predicted = []
    for arm, rule in (("human_guard", guard["fixed_comparator"]), ("model_guard", guard["deployed"]),
                      ("searched_guard", search["selected"]),
                      *((f"ungated_guard_{i+1}", v["rule"]) for i, v in enumerate(guard["attempts"]) if v["valid"]),
                      *((f"tied_{i}", r) for i, r in enumerate(search["tied"]))):
        guarded_edits, activations[arm] = {}, {}
        for a in events:
            guarded_edits[a], activations[arm][a] = guarded(saved["original"][a], docs[a], rule)
        results = {a: states(guarded_edits, (r["parent"], a), r["targets"]) for a, r in rows.items()}
        if arm.startswith("tied_"):
            candidates_predicted.append(results)
        else:
            outcomes[arm] = grade_panel(rows, results, list(saved["original"].values()))
    if candidates_predicted:
        outcomes["consensus"] = grade_panel(rows, consensus(candidates_predicted), list(saved["original"].values()))
    deployed = "model_proposed" if frozen["deployed"] else "original"
    evo.save(OUT, {"arms": outcomes, "edits": saved, "query_keys": {a: v["key"] for a, v in answers.items()},
                   "deployed": deployed, "excluded": {a: v for a, v in audit.items() if a not in rows},
                   "patch_sha256": digest(PATCH), "audit_sha256": digest(ROOT / "audit.json"),
                   "guard_sha256": digest(GUARD), "search_sha256": digest(SEARCH), "guard_matches": activations,
                   "against_frozen_parent": {k: patch_impact(outcomes["original"], v) for k, v in outcomes.items()},
                   "text_coverage": guard_coverage(search["selected"], guard["fixed_comparator"])})
    print(json.dumps({k: v["summary"] for k, v in outcomes.items()}), flush=True)
    return outcomes


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--fit", action="store_true")
    group.add_argument("--fit-guard", action="store_true")
    group.add_argument("--fit-search", action="store_true")
    group.add_argument("--harvest", action="store_true")
    parser.add_argument("--live-campus", action="store_true")
    args = parser.parse_args()
    if args.fit:
        fit(args.live_campus)
    elif args.fit_guard:
        fit_guard(args.live_campus)
    elif args.fit_search:
        fit_search()
    elif args.harvest:
        harvest()
    else:
        run(args.live_campus)
