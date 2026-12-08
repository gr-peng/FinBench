"""Evaluate composed range proofs through the same filing release gate."""

import json
from collections import Counter, defaultdict
from itertools import product

import edgartools_release_panel as panel
import filing_basis_tape as basis
from native_route_bench import OUT as RESULTS
from scope_range_receipts import CoverageCache, Fact, verify_packet, wire
from sec_range_evidence import authority, oracle, rounds, union_scopes

OUT = RESULTS / "sec_range_multi.json"
RECEIPT = RESULTS / "sec_multi_receipt_example.json"
POLICIES = ("full", "batch", "shared", "byte_quote", "disclosure_quote")
SCENARIOS = ("overlap", "multi_period")


def group(scopes):
    by_filing = defaultdict(list)
    for scope in scopes:
        by_filing[(scope.issuer, scope.accession)].append(scope)
    return {key: union_scopes(bands) for key, bands in by_filing.items()}


def packet_for(ledger, scopes, encoding):
    if encoding == "full":
        return ledger.full()
    if len(scopes) == 1:
        return ledger.prove(scopes[0])
    if encoding == "batch":
        return {"kind": "batch", "packets": [ledger.prove(scope) for scope in scopes]}
    if encoding == "shared":
        return ledger.prove_many(scopes)
    raise ValueError("Unknown proof encoding")


def revealed(packet):
    children = packet["packets"] if packet["kind"] == "batch" else [packet]
    rows = [Fact.from_document(row) for child in children for row in child["rows"]]
    return rows, sum(len(child.get("frontier", ())) for child in children)


def receive(cache, header, scopes, packet):
    if packet["kind"] == "batch":
        members = list(zip(scopes, packet["packets"], strict=True))
        for scope, child in members:
            verify_packet(header, scope, child)
        for scope, child in members:
            cache.add(header, scope, child)
    elif packet["kind"] == "multi":
        cache.add_many(header, scopes, packet)
    else:
        cache.add(header, scopes[0], packet)


def select(ledger, scopes, policy):
    if policy in ("full", "batch", "shared"):
        return packet_for(ledger, scopes, policy)
    packets = [packet_for(ledger, scopes, p) for p in ("full", "batch", "shared")]
    if policy == "byte_quote":
        return min(packets, key=lambda packet: len(wire(packet)))
    if policy == "disclosure_quote":
        return min(packets, key=lambda p: (len(set(revealed(p)[0])), len(wire(p))))
    raise ValueError("Unknown acquisition policy")


def replay(sequence, envelope, policy):
    requested = group(scope for scope, _, _ in sequence)
    cache = CoverageCache()
    headers = {}
    packets = {}
    totals = Counter(
        queries=0,
        exact_sets=0,
        wrong_sets=0,
        withheld=0,
        reads=0,
        bytes=0,
        serialized_rows=0,
        distinct_rows=0,
        outside_rows=0,
        hashes=0,
    )
    for position, (scope, _, _) in enumerate(sequence):
        key = scope.issuer, scope.accession
        if key not in packets:
            ledger = authority(*key)
            headers[key] = ledger.header
            bands = envelope[key]
            packet = select(ledger, bands, policy)
            receive(cache, ledger.header, bands, packet)
            rows, hashes = revealed(packet)
            facts = set(rows)
            totals.update(
                reads=1,
                bytes=len(wire(packet)),
                hashes=hashes,
                serialized_rows=len(rows),
                distinct_rows=len(facts),
                outside_rows=sum(
                    not any(band.contains(fact) for band in requested[key])
                    for fact in facts
                ),
            )
            packets[key] = packet["kind"]
        totals["queries"] += 1
        observed = cache.read(headers[key], scope)
        if observed is None:
            totals["withheld"] += 1
        elif observed == oracle(scope):
            totals["exact_sets"] += 1
        else:
            totals["wrong_sets"] += 1
        if position == len(sequence) // 2:
            saved = json.loads(wire(cache.document()))
            cache = CoverageCache.restore(saved, headers)
    totals["complete"] = int(totals["exact_sets"] == len(sequence))
    return dict(totals), list(packets.values())


def run():
    panel.verify_inputs()
    pairs = json.loads(basis.OUT.read_text())["rows"]
    tracks = []
    for workload, information, policy in product(
        SCENARIOS, ("exact_queue", "family_contract", "primary_only"), POLICIES
    ):
        total = Counter()
        episodes = []
        for pair in pairs:
            sequence = rounds(pair, workload)
            if information == "exact_queue":
                contract = sequence
            elif information == "family_contract":
                contract = rounds(pair, "multi_period")
            else:
                contract = rounds(pair, "overlap")
            envelope = group(scope for scope, _, _ in contract)
            metrics, encodings = replay(sequence, envelope, policy)
            total.update(metrics)
            episodes.append(
                {"issuer": pair["issuer"], "metrics": metrics, "packets": encodings}
            )
        tracks.append(
            {
                "workload": workload,
                "information": information,
                "policy": policy,
                "summary": dict(total),
                "episodes": episodes,
            }
        )
    output = {"pairs": len(pairs), "budget_per_pair": 2, "tracks": tracks}
    OUT.write_text(json.dumps(output, sort_keys=True, separators=(",", ":")) + "\n")
    save_receipt(pairs)
    print(
        f"{len(pairs)} real filing pairs and {len(tracks)} multi-range comparisons",
        flush=True,
    )
    return output


def save_receipt(pairs):
    for pair in pairs:
        by_filing = group(scope for scope, _, _ in rounds(pair, "multi_period"))
        if all(
            len({scope.end for scope in scopes}) > 1 for scopes in by_filing.values()
        ):
            cache = CoverageCache()
            for key, bands in by_filing.items():
                ledger = authority(*key)
                cache.add_many(ledger.header, bands, ledger.prove_many(bands))
            RECEIPT.write_text(
                json.dumps(cache.document(), sort_keys=True, indent=2) + "\n"
            )
            return
    raise RuntimeError("No filing pair has a true multi-period receipt")


if __name__ == "__main__":
    run()
