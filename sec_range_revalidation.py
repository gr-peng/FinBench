"""Reuse proven scoped rows as witnesses under a newly authenticated filing root."""

import json
from collections import Counter
from hashlib import sha256

import filing_basis_tape as basis
import sec_range_evidence as study
from native_route_bench import OUT as RESULTS
from scope_range_receipts import ProofError, verify_packet, wire

OUT = RESULTS / "sec_range_revalidation.json"


def row_digest(facts):
    return sha256(
        b"scope-facts-v1\0" + wire([fact.document() for fact in facts])
    ).hexdigest()


def offer(facts):
    return {"known": row_digest(facts)}


def binary_offer(facts, width=8):
    if type(width) is not int or not 1 <= width <= 32:
        raise ProofError("Invalid digest hint width")
    return bytes.fromhex(row_digest(facts))[:width]


def refresh(ledger, scope, request=None):
    complete = ledger.prove(scope)
    lo, hi = ledger.interval(scope)
    facts = ledger.facts[lo:hi]
    if isinstance(request, bytes) and 1 <= len(request) <= 32:
        matched = request == binary_offer(facts, len(request))
    elif isinstance(request, dict) and set(request) == {"known"}:
        matched = request["known"] == row_digest(facts)
    else:
        matched = False
    if not matched:
        return complete
    before = int(lo > 0)
    packed = {
        "kind": "reuse",
        "start": complete["start"],
        "count": complete["count"],
        "rows": [
            *complete["rows"][:before],
            *complete["rows"][before + complete["count"] :],
        ],
        "frontier": complete["frontier"],
    }
    return packed if len(wire(packed)) < len(wire(complete)) else complete


def verify_refresh(header, scope, packet, previous=None):
    if not isinstance(packet, dict) or packet.get("kind") != "reuse":
        return verify_packet(header, scope, packet)
    if (
        previous is None
        or set(packet) != {"kind", "start", "count", "rows", "frontier"}
        or type(packet["start"]) is not int
        or type(packet["count"]) is not int
        or not isinstance(packet["rows"], list)
        or len(previous) != packet["count"]
    ):
        raise ProofError("Range refresh needs the matching previous scoped facts")
    before = int(packet["start"] > 0)
    rebuilt = {
        **packet,
        "kind": "range",
        "rows": [
            *packet["rows"][:before],
            *(fact.document() for fact in previous),
            *packet["rows"][before:],
        ],
    }
    return verify_packet(header, scope, rebuilt)


def verify_or_fetch(ledger, scope, packet, previous):
    try:
        return verify_refresh(ledger.header, scope, packet, previous), 0
    except ProofError:
        if packet.get("kind") != "reuse":
            raise
        complete = ledger.prove(scope)
        return verify_packet(ledger.header, scope, complete), len(wire(complete))


def paired_run():
    pairs = json.loads(basis.OUT.read_text())["rows"]
    output = []
    for pair in pairs:
        old_scope, new_scope = [
            study.request_for(
                pair["issuer"],
                pair[side]["accession"],
                pair["period"],
                pair["frequency"],
            )
            for side in ("before", "after")
        ]
        old, new = [
            study.authority(scope.issuer, scope.accession)
            for scope in (old_scope, new_scope)
        ]
        cached = verify_packet(old.header, old_scope, old.prove(old_scope))
        offered = offer(cached)
        update = refresh(new, new_scope, offered)
        revised, fallback = verify_or_fetch(new, new_scope, update, cached)
        if revised != study.oracle(new_scope):
            raise ProofError(
                "A refreshed proof disagrees with the independently scanned source"
            )
        unchanged = cached == revised
        complete = new.prove(new_scope)
        original_build = len(wire(complete))
        request_bytes = len(wire(offered))
        response_bytes = len(wire(update)) + fallback
        short_hint = binary_offer(cached)
        short_packet = refresh(new, new_scope, short_hint)
        short_revised, short_fallback = verify_or_fetch(
            new, new_scope, short_packet, cached
        )
        if short_revised != revised:
            raise ProofError("Compacting the hint changed the verified range")
        short_bytes = len(short_hint) + len(wire(short_packet)) + short_fallback
        full_hint = binary_offer(cached, 32)
        full_packet = refresh(new, new_scope, full_hint)
        full_revised, full_fallback = verify_or_fetch(
            new, new_scope, full_packet, cached
        )
        if full_revised != revised:
            raise ProofError("Changing hint encoding changed the verified range")
        binary_bytes = len(full_hint) + len(wire(full_packet)) + full_fallback
        # This client rule sees only the previously verified rows. If they
        # cannot amortize the offer and its encoding, it makes a plain request.
        selective = len(wire([fact.document() for fact in cached])) > request_bytes + 2
        output.append(
            {
                "issuer": pair["issuer"],
                "previous": old_scope.document(),
                "current": new_scope.document(),
                "value_changed": pair["before"]["expected"]
                != pair["after"]["expected"],
                "same_scoped_facts": unchanged,
                "same_full_root": old.header.root == new.header.root,
                "response_kind": update["kind"],
                "before_count": len(cached),
                "after_count": len(revised),
                "plain_bytes": original_build,
                "conditional_response_bytes": response_bytes,
                "conditional_bytes": request_bytes + response_bytes,
                "short_hint_bytes": short_bytes,
                "binary_full_hint_bytes": binary_bytes,
                "short_fallbacks": int(short_fallback > 0),
                "selective_bytes": request_bytes + response_bytes
                if selective
                else original_build,
                "selective_offers": int(selective),
                "selective_reuse": int(selective and update["kind"] == "reuse"),
            }
        )
    return output


def run():
    records = paired_run()
    counts = Counter(
        pairs=len(records),
        same_scoped_facts=sum(r["same_scoped_facts"] for r in records),
        same_full_root=sum(r["same_full_root"] for r in records),
        conditional_reuse=sum(r["response_kind"] == "reuse" for r in records),
    )
    for field in (
        "plain_bytes",
        "conditional_response_bytes",
        "conditional_bytes",
        "short_hint_bytes",
        "binary_full_hint_bytes",
        "short_fallbacks",
        "selective_bytes",
        "selective_offers",
        "selective_reuse",
    ):
        counts[field] = sum(r[field] for r in records)
    result = {"summary": dict(counts), "rows": records}
    OUT.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(f"{len(records)} changes checked against the new filing root", flush=True)
    return result


if __name__ == "__main__":
    run()
