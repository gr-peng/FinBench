"""Validate development-selected evidence escalation on a separate EDGAR issuer cohort."""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from functools import partial

from filing_vintage_lineage import Document
from freeze_notice_amendments import DATA, candidates, index, save_filing
from notice_scope_evolution import (
    DIFF_PLAN, OUT as DEVELOPMENT_RESULTS, ROOT as DEVELOPMENT, View, excerpt,
    read, rows_for, save, score, source_pair,
)
from native_route_bench import OUT as RESULTS

ROOT = DATA / "notice_validation"
OUT = RESULTS / "notice_scope_validation.json"
FROZEN = RESULTS / "notice_escalation_policy.json"
RESPONSES = RESULTS / "notice_validation_responses.jsonl"
WIDE = (View("earlier", "operative"), View("amendment", "purpose"))
ROUTES = ("narrow", "defer", "unsupported", "one_sided_keep", "all_keep", "wide")
SALT = "notice-amendment-validation-v1"


def harvest():
    ROOT.mkdir(exist_ok=True)
    window = index("2026-01-01", "2026-11-30", phrase=None)
    windows = [window]
    prior_cohort = read(DEVELOPMENT / "manifest.json")["filings"]
    exclude = {f["cik"] for f in prior_cohort.values()}
    unseen = {}
    if not any(f["cik"] not in exclude for f in window["primary"].values()):
        windows.append(index("2024-01-01", "2024-12-31", phrase=None))
    for batch in windows:
        for accession, f in sorted(batch["primary"].items(), key=lambda x: (x[1]["filed"], x[0])):
            if f["cik"] not in exclude:
                unseen.setdefault(f["cik"], {accession: f})
    ordered = sorted(unseen, key=lambda cik: hashlib.sha256(f"{SALT}/{cik}".encode()).hexdigest())
    seeds = {c: unseen[c] for c in ordered[:12]}
    with ThreadPoolExecutor(max_workers=3) as pool:
        groups = list(pool.map(candidates, seeds.items()))
        docs = list(pool.map(partial(save_filing, root=ROOT), [f for g in groups for f in g]))
    save(ROOT / "manifest.json", {
        "searches": windows, "excluded_ciks": sorted(exclude), "eligible_new_issuers": len(unseen),
        "primary": [a for s in seeds.values() for a in s],
        "filings": {d["accessionNumber"]: d for d in docs},
    })
    print("Index", [(w["total_hits"], len(w["primary"])) for w in windows], len(unseen), len(seeds), len(docs))


def needs_wide(policy, narrow, visible):
    if policy == "wide":
        return True
    if policy == "narrow":
        return False
    if narrow["action"] == "defer":
        return True
    if policy == "defer":
        return False
    receipt = narrow["receipt"]
    if not receipt:
        return True
    if policy == "unsupported" or narrow["action"] != "keep":
        return False
    if policy == "all_keep":
        return True
    # A literal quote present in only one side cannot certify equality of the
    # two captured passages. A match on both sides is still an empirical rule.
    return not all(receipt["text"] in s["text"] for s in visible)


def route(decisions, pairs, policy):
    result = {}
    for a, pair in pairs.items():
        narrow = decisions["paired_difference"][a]
        wide = needs_wide(policy, narrow, excerpt(pair, DIFF_PLAN))
        primary = decisions["wide_pair"][a] if wide else narrow
        uses_both = wide and policy != "wide"
        costs = {k: primary[k] + (narrow[k] if uses_both else 0)
                 for k in ("input_tokens", "output_tokens", "chars")}
        result[a] = {**primary, **costs, "wide": wide, "reads": 2 if uses_both else 1}
    return result


def panel(manifest, cases, docs, decisions):
    pairs = {a: source_pair(docs, manifest["filings"], a, c["parent"]) for a, c in cases.items()}
    scores, outcomes = {}, {}
    for p in ROUTES:
        rows = route(decisions, pairs, p)
        stats = score(cases, rows, manifest["filings"])
        scores[p] = {**stats, "wide_reads": sum(r["wide"] for r in rows.values()),
                     "model_calls": sum(r["reads"] for r in rows.values())}
        outcomes[p] = rows
    return scores, outcomes


def documents(root, manifest):
    return {a: Document({**f, "filename": f["primaryDocument"]}, root) for a, f in manifest["filings"].items()}


def freeze():
    m = read(DEVELOPMENT / "manifest.json")
    development = {a: v for a, v in read(DEVELOPMENT / "holdout.json").items() if v["label"] in {"refresh", "keep"}}
    previous = read(DEVELOPMENT_RESULTS)["holdout"]["decisions"]
    stats, _ = panel(m, development, documents(DEVELOPMENT, m), previous)
    # Prior held-out cases are calibration data for this later experiment.
    selected = min(ROUTES, key=lambda p: (
        stats[p]["unsafe_reuse"], -stats[p]["correct"],
        stats[p]["input_tokens"] + stats[p]["output_tokens"], ROUTES.index(p),
    ))
    payload = {"selected": selected, "scores": stats, "development_cases": sorted(development),
               "selection": "Minimize unsafe reuse, then maximize correct decisions, then minimize total tokens.",
               "cohort": "All primary 2026 8-K/A filings carrying EDGAR Item 4.02 through November 30; "
                         "exclude every issuer in the previous cohort, order remaining issuers by a stable salted "
                         "CIK hash, take the first twelve and their first matching amendment. Given predecessor. "
                         "The 2026 search had zero new issuers. Before viewing any new labels, the sampling "
                         "fallback was set to the same primary-form item filter for calendar 2024.",
               "wide": "Two windows of at most 6100 characters. Both source windows are read locally.",
               "source_hash": hashlib.sha256(DEVELOPMENT_RESULTS.read_bytes()).hexdigest()}
    save(FROZEN, payload)
    print("Selected", selected, "calibration", stats[selected])
    return payload


def run(live=False):
    from campus_api import Campus, FLASH
    from scope_experiment import FlashBank

    frozen, manifest, audit = read(FROZEN), read(ROOT / "manifest.json"), read(ROOT / "audit.json")
    if set(audit) != set(manifest["primary"]):
        raise ValueError("Incomplete validation population")
    rows = {a: v for a, v in audit.items() if v["label"] in {"refresh", "keep"}}
    issuers = {manifest["filings"][a]["cik"] for a in audit}
    if len(issuers) != len(audit) or issuers.intersection(manifest["excluded_ciks"]):
        raise ValueError("Validation unit must be a new issuer")
    docs = documents(ROOT, manifest)
    for accession, case in rows.items():
        if not case["cue"] or case["cue"] not in docs[accession].body:
            raise ValueError(f"Missing audit source text for {accession}")
    if hashlib.sha256(DEVELOPMENT_RESULTS.read_bytes()).hexdigest() != frozen["source_hash"]:
        raise ValueError("Calibration results differ from the frozen record")
    bank = FlashBank(Campus(FLASH) if live else None, cache_path=RESPONSES,
                     label="notice_scope_validation", ordinary_limit=220)
    variants = {"paired_difference": rows_for(rows, manifest, docs, DIFF_PLAN, bank),
                "wide_pair": rows_for(rows, manifest, docs, WIDE, bank, size=6100)}
    stats, outcomes = panel(manifest, rows, docs, variants)
    save(OUT, {"selected": frozen["selected"], "heldout": stats, "outcomes": outcomes,
               "excluded": {a: v for a, v in audit.items() if a not in rows},
               "frozen_policy_sha256": hashlib.sha256(FROZEN.read_bytes()).hexdigest(),
               "audit_sha256": hashlib.sha256((ROOT / "audit.json").read_bytes()).hexdigest()})
    print(json.dumps(stats, sort_keys=True), flush=True)
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--freeze-policy", action="store_true")
    action.add_argument("--harvest", action="store_true")
    parser.add_argument("--live-campus", action="store_true")
    flags = parser.parse_args()
    if flags.freeze_policy:
        freeze()
    elif flags.harvest:
        harvest()
    else:
        run(flags.live_campus)
