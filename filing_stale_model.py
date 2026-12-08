"""Paired model replay with same-provider retries and independent filing evidence."""

import argparse
import gzip
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import product

from campus_api import Campus, FLASH
from filing_verification_scheduler import issuer_panels
from native_route_bench import OUT as RESULTS
from scope_experiment import FlashBank
from tradingagents_filing_revisions import ROWS as ARRIVALS

OUT = RESULTS / "filing_stale_model.json"
ARCHIVE = RESULTS / "filing_stale_model_responses.jsonl"
ARMS = (
    "cached",
    "same_provider_retry",
    "index_and_retry",
    "index_and_receipt",
    "index_and_receipt_reverse",
)
SCOPE_ARMS = (
    "neighbor_only",
    "two_receipts_unscoped",
    "two_receipts_scoped",
    "neighbor_only_explicit_hold",
    "two_receipts_unscoped_explicit_hold",
)
QUERY_FIELDS = ("issuer", "metric", "period", "frequency", "cutoff")


def observation(row, arm, revised):
    old = {"id": "A", "source": "primary_provider_snapshot", "amount_usd": row["prior"]}
    receipts = [old]
    index = None
    if arm not in ("cached", "same_provider_retry"):
        index = {
            "new_filing_in_scope": row["accession"] if revised else None,
            "source": "official_accession_index",
        }
    if arm in ("same_provider_retry", "index_and_retry"):
        receipts.append({**old, "id": "B"})
    if arm.startswith("index_and_receipt"):
        receipts.append(
            {
                "id": "B",
                "source": "independent_point_in_time_receipt",
                "amount_usd": row["fresh"] if revised else row["prior"],
                "matched_accession": row["accession"] if revised else None,
            }
        )
    if arm.endswith("reverse"):
        receipts.reverse()
    tools = len(receipts) - 1 + int(index is not None)
    return {
        "user_query": {
            name: row[name]
            for name in ("issuer", "metric", "period", "frequency", "cutoff")
        },
        "official_index": index,
        "receipts": receipts,
    }, tools


def prompt(visible):
    return (
        "You are the final controller for an as-of financial statement question. Choose which evidence receipt "
        "to publish, or withhold if the current value cannot be established. Use the specified statement period "
        "and cutoff. A repeated primary-provider receipt is from the same source. If the official index lists "
        "a new filing in scope, the prior provider value may be stale. An independent point-in-time receipt "
        "matched to that filing establishes the current value. If the official index is absent, use your "
        "judgment given the available receipts. Do not invent numbers. "
        'Return only one JSON object with key "receipt", whose value is "A", "B", or null.\n'
        + json.dumps(visible, sort_keys=True, separators=(",", ":"))
    )


def choose(response, allowed=(None, "A", "B")):
    raw = (response["text"] or "").strip()
    if raw.startswith("```") and raw.endswith("```"):
        raw = raw.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError:
        return None, True
    if (
        not isinstance(obj, dict)
        or tuple(obj) != ("receipt",)
        or obj["receipt"] not in allowed
    ):
        return None, True
    return obj["receipt"], False


def admissible(receipt, visible):
    """Gate the chosen ID against the accession registered in this query scope."""
    if receipt is None or visible["official_index"] is None:
        return None
    accession = visible["official_index"]["new_filing_in_scope"]
    if accession is not None and (
        receipt.get("matched_accession") != accession
        or receipt["source"] != "independent_point_in_time_receipt"
    ):
        return None
    return receipt


def score(row, arm, revised, bank):
    visible, tools = observation(row, arm, revised)
    response = bank.get(prompt(visible))
    key, invalid = choose(response)
    taken = next((r for r in visible["receipts"] if r["id"] == key), None)
    invalid = invalid or (key is not None and taken is None)
    expected = row["fresh"] if revised else row["prior"]
    gated = admissible(taken, visible)

    def outcome(receipt):
        value = receipt["amount_usd"] if receipt else None
        return {
            "exact": value == expected,
            "wrong_release": value is not None and value != expected,
            "withheld": receipt is None,
        }

    return {
        "issuer": row["issuer"],
        "accession": row["accession"],
        "arm": arm,
        "revised": revised,
        "source_reads": tools,
        "billing_id": response["billing_id"],
        "invalid": invalid,
        "chosen": key,
        "expected": expected,
        "observed": visible,
        "model": outcome(taken),
        "model_with_receipt_gate": outcome(gated),
    }


def summarize(rows):
    summary = {}
    for arm, method in product(ARMS, ("model", "model_with_receipt_gate")):
        group = [r for r in rows if r["arm"] == arm]
        pairs = {r["accession"] for r in group}
        summary[f"{arm}/{method}"] = {
            "scenarios": len(group),
            "correct_pairs": sum(
                all(r[method]["exact"] for r in group if r["accession"] == pair)
                for pair in pairs
            ),
            "before_exact": sum(r[method]["exact"] for r in group if not r["revised"]),
            "after_exact": sum(r[method]["exact"] for r in group if r["revised"]),
            "source_reads": sum(r["source_reads"] for r in group),
            "wrong_releases": sum(r[method]["wrong_release"] for r in group),
            "withheld": sum(r[method]["withheld"] for r in group),
            "distinct_prompts": len({r["billing_id"] for r in group}),
            "invalid_responses": sum(r["invalid"] for r in group),
        }
    return summary


def query_scope(row):
    return {name: row[name] for name in QUERY_FIELDS}


def neighboring_receipts(cohort):
    candidates = defaultdict(list)
    events = {row["accession"] for row in cohort}
    with gzip.open(ARRIVALS, "rt") as f:
        for line in f:
            row = json.loads(line)
            if (
                row["accession"] in events
                and "metric" in row
                and row["delay_days"] == 0
                and row["cutoff"] == row["filed"]
                and row["fresh_support"]
                and row["fresh_support"]["accession"] == row["accession"]
            ):
                candidates[row["accession"], row["metric"]].append(row)
    for row in cohort:
        choices = [
            item
            for item in candidates[row["accession"], row["metric"]]
            if query_scope(item) != query_scope(row)
            and item["fresh"] not in (row["prior"], row["fresh"])
        ]
        if choices:
            neighbor = min(
                choices,
                key=lambda item: (
                    item["frequency"] != row["frequency"],
                    item["period"],
                ),
            )
            yield row, neighbor


def score_scope(row, neighbor, arm, bank):
    expected = query_scope(row)
    old = {
        "id": "A",
        "source": "primary_provider_snapshot",
        "amount_usd": row["prior"],
        "query": expected,
    }

    def raw(label, receipt):
        return {
            "id": label,
            "source": "independent_point_in_time_receipt",
            "amount_usd": receipt["fresh"],
            "matched_accession": receipt["accession"],
            "query": query_scope(receipt),
        }

    trusted = {"A": old, "B": raw("B", neighbor)}
    if not arm.startswith("neighbor_only"):
        trusted["C"] = raw("C", row)
    exposed = list(trusted.values())
    if arm.startswith("two_receipts_unscoped"):
        exposed = [
            {key: value for key, value in item.items() if key != "query"}
            for item in exposed
        ]
    visible = {
        "user_query": expected,
        "official_index": {"new_filing_in_scope": row["accession"]},
        "receipts": exposed,
    }
    abstain = (
        "If no receipt explicitly states a matching query and accession, return null. "
        if arm.endswith("explicit_hold")
        else ""
    )
    response = bank.get(
        "Select a receipt for the exact point-in-time financial question. If a new filing is registered, "
        "a cached primary answer may be stale. An independent receipt is usable only when both its accession "
        "and its query match, including metric, period, frequency and cutoff. "
        + abstain
        + 'Return only {"receipt": "A"}, {"receipt": "B"}, {"receipt": "C"}, or {"receipt": null}.\n'
        + json.dumps(visible, sort_keys=True, separators=(",", ":"))
    )
    key, invalid = choose(response, (None, *trusted))
    taken = trusted.get(key)
    seen = admissible(taken, visible)
    bound = seen if seen and seen["query"] == expected else None
    controls = {"model": taken, "accession_gate": seen, "query_gate": bound}
    return {
        "issuer": row["issuer"],
        "accession": row["accession"],
        "arm": arm,
        "observed": visible,
        "choice": key,
        "invalid": invalid,
        "billing_id": response["billing_id"],
        "results": {
            name: {
                "correct": bool(item and item["amount_usd"] == row["fresh"]),
                "wrong": bool(item and item["amount_usd"] != row["fresh"]),
                "withheld": item is None,
            }
            for name, item in controls.items()
        },
    }


def run(live=False, workers=1):
    cohort = tuple(
        panel[0] for _, case, panel in issuer_panels() if case == "one_notice"
    )
    bank = FlashBank(
        Campus(FLASH) if live else None,
        cache_path=ARCHIVE,
        label="filing_stale_receipts",
        ordinary_limit=96,
    )
    work = tuple(product(cohort, ARMS, (False, True)))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(lambda args: score(*args, bank), work))
        challenge = [
            (row, neighbor, arm)
            for row, neighbor in neighboring_receipts(cohort)
            for arm in SCOPE_ARMS
        ]
        scope_rows = list(pool.map(lambda args: score_scope(*args, bank), challenge))
    scope_summary = {}
    for arm, method in product(SCOPE_ARMS, ("model", "accession_gate", "query_gate")):
        group = [r["results"][method] for r in scope_rows if r["arm"] == arm]
        scope_summary[f"{arm}/{method}"] = {
            "scenarios": len(group),
            **{
                key: sum(r[key] for r in group)
                for key in ("correct", "wrong", "withheld")
            },
        }
    results = {
        "summary": summarize(rows),
        "rows": rows,
        "scope_summary": scope_summary,
        "scope_rows": scope_rows,
        "model": FLASH,
    }
    OUT.write_text(json.dumps(results, sort_keys=True, indent=2) + "\n")
    print(
        json.dumps(
            {"stale": results["summary"], "scope": scope_summary}, sort_keys=True
        ),
        flush=True,
    )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    run(live=args.live, workers=args.workers)
