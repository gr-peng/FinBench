"""Evolve a portable evidence cost rule after a controlled transport change."""

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import product

import edgartools_release_panel as panel
import filing_basis_tape as basis
from benchmark import stable
from campus_api import Campus, FLASH
from native_route_bench import OUT as RESULTS
from scope_evidence_discovery import decode_payload
from scope_experiment import FlashBank
from scope_range_receipts import CoverageCache, wire
from sec_range_evidence import authority, oracle, rounds
from sec_range_multi import group, packet_for, receive

OUT = RESULTS / "sec_range_codec.json"
ARCHIVE = RESULTS / "sec_range_codec_responses.jsonl"
PROFILES = ("json", "packed")
LAYOUTS = ("full", "scoped")
DEFAULT = {"row_bytes": 52, "hash_bytes": 66}


def encode(packet, profile):
    """Frame a JSON packet, optionally moving SHA-256 digests into a raw trailer."""
    trailer = b""
    if profile == "packed" and "frontier" in packet:
        trailer = b"".join(bytes.fromhex(digest) for digest in packet["frontier"])
        packet = {**packet, "frontier": []}
    body = wire(packet)
    return len(body).to_bytes(4, "big") + body + trailer


def decode(data, profile):
    if len(data) < 4:
        raise ValueError("Missing frame length")
    length = int.from_bytes(data[:4], "big")
    if length > len(data) - 4:
        raise ValueError("Truncated frame")
    packet = json.loads(data[4 : 4 + length])
    trailer = data[4 + length :]
    if trailer:
        if profile != "packed" or packet.get("frontier") != [] or len(trailer) % 32:
            raise ValueError("Invalid proof digest trailer")
        packet["frontier"] = [
            trailer[i : i + 32].hex() for i in range(0, len(trailer), 32)
        ]
    return packet


@dataclass(frozen=True)
class Example:
    issuer: str
    accession: str
    shape: dict
    actual: dict


def measure(key, bands):
    ledger = authority(*key)
    shape, actual = {}, {profile: {} for profile in PROFILES}
    for layout, policy in zip(LAYOUTS, ("full", "shared"), strict=True):
        packet = packet_for(ledger, bands, policy)
        stripped = {**packet, "rows": []}
        if "frontier" in stripped:
            stripped["frontier"] = []
        shape[layout] = {
            "framing": 4 + len(wire(stripped)) + max(0, len(packet["rows"]) - 1),
            "rows": len(packet["rows"]),
            "hashes": len(packet.get("frontier", ())),
        }
        for profile in PROFILES:
            frame = encode(packet, profile)
            actual[profile][layout] = len(frame)
            received = decode(frame, profile)
            cache = CoverageCache()
            receive(cache, ledger.header, bands, received)
            if any(cache.read(ledger.header, band) != oracle(band) for band in bands):
                raise RuntimeError("Transport changed the authenticated coverage")
    return Example(*key, shape, actual)


def examples():
    panel.verify_inputs()
    pairs = json.loads(basis.OUT.read_text())["rows"]
    independent = {}
    for pair in pairs:
        by_filing = group(scope for scope, _, _ in rounds(pair, "multi_period"))
        for key, bands in by_filing.items():
            # One request signature per accession can repeat across fiscal queries.
            independent.setdefault((key, tuple(bands)), bands)
    return [measure(key, bands) for (key, _), bands in independent.items()]


def calibration(rows, profile, paired):
    return [
        {
            "shape": case.shape,
            "measured_bytes": {
                key: value
                for key, value in case.actual[profile].items()
                if paired or key == "full"
            },
        }
        for case in rows
    ]


def fit(records, previous):
    row_bytes = round(
        sum(
            r["measured_bytes"]["full"] - r["shape"]["full"]["framing"] for r in records
        )
        / sum(r["shape"]["full"]["rows"] for r in records)
    )
    paired = [r for r in records if "scoped" in r["measured_bytes"]]
    known_hashes = sum(r["shape"]["scoped"]["hashes"] for r in paired)
    hash_bytes = previous["hash_bytes"]
    if known_hashes:
        hash_bytes = round(
            sum(
                r["measured_bytes"]["scoped"]
                - r["shape"]["scoped"]["framing"]
                - row_bytes * r["shape"]["scoped"]["rows"]
                for r in paired
                if r["shape"]["scoped"]["hashes"]
            )
            / known_hashes
        )
    return {"row_bytes": row_bytes, "hash_bytes": hash_bytes}


def enumerate_rules(records, reference):
    comparisons = []
    for row in records:
        shape, measured = row["shape"], row["measured_bytes"]
        full, scoped = shape["full"], shape["scoped"]
        comparisons.append(
            (
                full["framing"] - scoped["framing"],
                full["rows"] - scoped["rows"],
                full["hashes"] - scoped["hashes"],
                measured["full"],
                measured["scoped"],
            )
        )

    def dev_score(weights):
        rows, hashes = weights
        cost = sum(
            full if frame + diff_rows * rows + diff_hashes * hashes <= 0 else scoped
            for frame, diff_rows, diff_hashes, full, scoped in comparisons
        )
        distance = abs(rows - reference["row_bytes"]) + abs(
            hashes - reference["hash_bytes"]
        )
        return cost, distance

    weights = min(product(range(201), repeat=2), key=dev_score)
    return dict(zip(("row_bytes", "hash_bytes"), weights))


def ask(bank, records, previous, stage):
    context = {
        "stage": stage,
        "current_rule": previous,
        "measured_development": records,
    }
    prompt = (
        "You maintain a deployed evidence-reading harness. Full and scoped proofs both "
        "cover the requested facts. Each uses exactly one request. Choose a persistent "
        "wire-cost estimate that will pick the smaller packet on unseen filings. Before "
        "a read, the harness sees framing bytes (fixed serialization overhead), number of "
        "revealed rows, and number of frontier hashes for each layout. For each layout it "
        "scores framing + row_bytes*rows + hash_bytes*hashes and selects the smaller score. "
        "Individual row payloads are unavailable before reading. The codec can change at "
        "deployment. Use the provided byte measurements to calibrate or retain the rule. "
        'Return only JSON {"row_bytes": integer, "hash_bytes": integer}, each in [0, 200].'
    )
    return ask_rule(bank, prompt, context, previous)


def ask_rule(bank, prompt, context, previous):
    response = bank.get(prompt + "\n" + json.dumps(context, sort_keys=True))
    rule = decode_payload(response["text"])
    valid = set(rule) == set(DEFAULT) and all(
        type(v) is int and 0 <= v <= 200 for v in rule.values()
    )
    return (rule if valid else previous), response["billing_id"], valid


def temporal_delta(before, after):
    examples = []
    for source, target in zip(before, after, strict=True):
        shape = source["shape"]
        old, new = source["measured_bytes"], target["measured_bytes"]
        examples.append(
            {
                "full_row_count": shape["full"]["rows"],
                "full_row_bytes_total": new["full"] - shape["full"]["framing"],
                "scoped_hash_count": shape["scoped"]["hashes"],
                "scoped_size_before": old["scoped"],
                "scoped_size_after": new["scoped"],
                "full_size_change": new["full"] - old["full"],
            }
        )
    return examples


def delta_ask(bank, records, previous, compact):
    prompt = (
        "Update a persistent evidence-size rule after a codec switch. Both layouts cover "
        "exactly the needed claims and use one call. The harness estimates each as "
        "framing + row_bytes*rows + hash_bytes*hashes. Each before/after example encodes "
        "the exact same rows and Merkle nodes. Use the paired transport measurements "
        "to update the row and hash byte weights for the new codec. A full packet has "
        "zero frontier hashes. The preceding fitted rule is supplied as the starting point. "
        'Return only JSON {"row_bytes": integer, "hash_bytes": integer} in [0, 200].'
    )
    context = {
        "same_packet_pairs": records,
        "previous_rule": previous,
        "compact_measurements": compact,
    }
    return ask_rule(bank, prompt, context, previous)


def choose(case, rule):
    def estimate(layout):
        shape = case.shape[layout]
        return (
            shape["framing"]
            + rule["row_bytes"] * shape["rows"]
            + rule["hash_bytes"] * shape["hashes"]
        )

    return min(LAYOUTS, key=estimate)


def score(test, source, target, rule, fixed=None):
    totals = Counter(
        cases=len(test),
        wire_bytes=0,
        oracle_bytes=0,
        optimal=0,
        switched=0,
        switched_optimal=0,
        scoped=0,
    )
    for case in test:
        costs = case.actual[target]
        chosen = fixed or choose(case, rule)
        oracle_layout = min(LAYOUTS, key=costs.get)
        old = case.actual[source]
        switched = (old["full"] - old["scoped"]) * (costs["full"] - costs["scoped"]) < 0
        totals.update(wire_bytes=costs[chosen], oracle_bytes=costs[oracle_layout])
        totals["scoped"] += chosen == "scoped"
        totals["optimal"] += costs[chosen] == costs[oracle_layout]
        totals["switched"] += switched
        totals["switched_optimal"] += switched and costs[chosen] == costs[oracle_layout]
    totals["regret_bytes"] = totals["wire_bytes"] - totals["oracle_bytes"]
    return dict(totals)


def fold_examples(rows, fold):
    issuers = sorted({case.issuer for case in rows})
    held = {issuer for i, issuer in enumerate(issuers) if i % 3 == fold}
    test = [case for case in rows if case.issuer in held]
    dev = sorted(
        (case for case in rows if case.issuer not in held),
        key=lambda case: stable(case.issuer, case.accession),
    )[:8]
    return held, dev, test


def evaluate(rows, fold, source, bank):
    target = next(profile for profile in PROFILES if profile != source)
    held, dev, test = fold_examples(rows, fold)
    initial = calibration(dev, source, True)
    paired = calibration(dev, target, True)
    single = calibration(dev, target, False)
    fitted = fit(initial, DEFAULT)
    recalibrated = fit(paired, fitted)
    methods = {
        "full": (None, None, True, "full"),
        "scoped": (None, None, True, "scoped"),
        "fit_frozen": (fitted, None, True, None),
        "fit_single": (fit(single, fitted), None, True, None),
        "fit_paired": (recalibrated, None, True, None),
        "enum_paired": (enumerate_rules(paired, recalibrated), None, True, None),
    }
    if bank is not None:
        rule, initial_id, valid = ask(bank, initial, DEFAULT, "initial calibration")
        methods["model_frozen"] = (rule, initial_id, valid, None)
        for name, feedback in (
            ("model_repeat", initial),
            ("model_single", single),
            ("model_paired", paired),
        ):
            updated, billing, valid = ask(bank, feedback, rule, "deployment update")
            methods[name] = (updated, billing, valid, None)
        full_pairs = [
            {
                "shape": old["shape"],
                "before": old["measured_bytes"],
                "after": new["measured_bytes"],
            }
            for old, new in zip(initial, paired, strict=True)
        ]
        for name, logs, compact in (
            ("model_pairs_raw", full_pairs, False),
            ("model_pairs_delta", temporal_delta(initial, paired), True),
        ):
            updated, billing, valid = delta_ask(bank, logs, fitted, compact)
            methods[name] = (updated, billing, valid, None)
    return {
        "fold": fold,
        "source_profile": source,
        "target_profile": target,
        "held_issuers": sorted(held),
        "calibration_issuers": [r.issuer for r in dev],
        "methods": {
            name: {
                "rule": rule,
                "billing_id": billing,
                "valid": valid,
                **score(test, source, target, rule, fixed),
            }
            for name, (rule, billing, valid, fixed) in methods.items()
        },
    }


def run(live=False, model=True):
    rows = examples()
    bank = (
        FlashBank(
            Campus(FLASH) if live else None,
            cache_path=ARCHIVE,
            label="sec_range_codec",
            ordinary_limit=100,
        )
        if model
        else None
    )
    with ThreadPoolExecutor(max_workers=6) as pool:
        jobs = [
            pool.submit(evaluate, rows, fold, source, bank)
            for fold, source in product(range(3), PROFILES)
        ]
        results = [job.result() for job in jobs]
    summary = {profile: {} for profile in PROFILES}
    for fold in results:
        for name, row in fold["methods"].items():
            metrics = {
                key: value
                for key, value in row.items()
                if key not in ("rule", "billing_id", "valid")
            }
            summary[fold["target_profile"]].setdefault(name, Counter()).update(metrics)
    output = {"unique_filing_requests": len(rows), "folds": results, "summary": summary}
    OUT.write_text(json.dumps(output, sort_keys=True, indent=2) + "\n")
    print(
        f"{len(rows)} filing requests across {len(results)} codec transitions",
        flush=True,
    )
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--no-model", action="store_true")
    options = parser.parse_args()
    run(live=options.live, model=not options.no_model)
