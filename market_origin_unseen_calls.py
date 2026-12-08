"""Test frozen evidence memories on unannounced cutoffs and a four-bit task-specific cache."""

from bisect import bisect_right
from collections import Counter
from math import isqrt

import market_origin_codec as codec
from market_origin_codec import mem

PROTOCOL = mem.data.origin.data.BASE / "origin_unseen_caller_protocol.json"
OUT = mem.RESULTS / "origin_unseen_caller_benchmark.json"


def cuts(t):
    return sorted(
        {t // mem.data.QUARTER * mem.data.QUARTER, t - mem.NS, t - 30 * mem.NS}
    )


def pack(b, r, t):
    return pack_at(cuts(t), b, r)


def pack_at(cut, b, r):
    rb = bisect_right(cut, r)
    bb = bisect_right(cut, b)
    return bb * (bb + 1) // 2 + rb


def packed_answer(value, paid_time, first, k, q):
    return unpack_at(cuts(paid_time), value, first, k, q)


def unpack_at(cut, value, first, k, q):
    bb = (isqrt(8 * value + 1) - 1) // 2
    rb = value - bb * (bb + 1) // 2
    idx = rb if k else bb
    lo = max(0, cut[idx - 1]) if idx else 0
    hi = min(first, cut[idx] - 1) if idx < len(cut) else first
    return 1 if lo >= q else 0 if hi < q else 2


def horizons(r, shift):
    if shift == "announced":
        return tuple(codec.paired.cutoffs(r))
    return (
        ("ten_ms", r.time - 10_000_000),
        ("five_seconds", r.time - 5 * mem.NS),
        ("two_minutes", r.time - 120 * mem.NS),
    )


def panel(rows, method, shift):
    tally = Counter()
    for r in rows:
        if method == "four_bits":
            saved = pack(r.birth, r.root, r.time)
        elif isinstance(method, tuple):
            saved = codec.receipt(method, r.birth, r.root, r.time, r.cutoff)
        for name, q in horizons(r, shift):
            for k in (0, 1):
                truth = int((r.root if k else r.birth) >= q)
                if method == "four_bits":
                    act = packed_answer(saved, r.time, r.time, k, q)
                elif method == "two_timestamps":
                    act = truth
                elif method == "answer_bit":
                    old = mem.retain("bit", r.birth, r.root, 0, r.cutoff, r.time)
                    act = mem.certificate(mem.public(r.time, q, k, r.time, old))
                else:
                    act = codec.answer(method, saved, r.time, k, q)
                key = "lineage" if k else "physical"
                rel = "same_time" if r.birth == r.root else "earlier_root"
                tally["requests"] += 1
                tally["reads"] += act == 2
                tally["wrong"] += act not in (2, truth)
                tally["reads/" + name + "/" + key] += act == 2
                tally["requests/" + rel] += 1
                tally["reads/" + rel] += act == 2
                tally["different_labels/" + name] += k == 1 and (r.root >= q) != (
                    r.birth >= q
                )
    return tally


def repeated(rows, legacy):
    ids = {}
    c = Counter()
    for r in rows:
        i, first, packed, old = ids.get(r.order, (0, r.time, None, None))
        k, q = mem.query(r, i, "mixed")
        if old is not None:
            act = mem.certificate(mem.public(r.time, q, k, first, old))
        elif packed is None:
            act = 2
        else:
            value, t = packed
            act = packed_answer(value, t, first, k, q)
        if act == 2:
            if not i and legacy:
                old = mem.retain("bit", r.birth, r.root, k, q, r.time)
            else:
                packed = pack(r.birth, r.root, r.time), r.time
                old = None
        truth = int((r.root if k else r.birth) >= q)
        c["requests"] += 1
        c["followups"] += i > 0
        c["reads"] += act == 2
        c["followup_reads"] += i > 0 and act == 2
        c["wrong"] += act not in (2, truth)
        ids[r.order] = i + 1, first, packed, old
    return c


def run():
    streams = codec.destination.held()
    orders = codec.first_rows(streams)
    compared = {}
    for code in (*codec.CODES, "four_bits", "two_timestamps", "answer_bit"):
        name = "/".join(code) if isinstance(code, tuple) else code
        settings = {}
        for shift in ("announced", "withheld"):
            stock = {k: panel(rows, code, shift) for k, rows in orders.items()}
            venues = {}
            for k, v in stock.items():
                venues.setdefault(k.split("/")[0], Counter()).update(v)
            total=Counter()
            for subset in venues.values():
                total.update(subset)
            if total["wrong"] or (
                code == "four_bits" and shift == "announced" and total["reads"]
            ):
                raise ValueError("A certified projected record failed")
            settings[shift] = dict(total=total, by_venue=venues, by_group=stock)
        compared[name] = settings
    controls = {
        s: {k: repeated(rows, s == "legacy") for k, rows in streams.items()}
        for s in ("cold", "legacy")
    }
    if any(x["wrong"] for groups in controls.values() for x in groups.values()):
        raise ValueError("Packed memory contradicted a known followup")
    mem.data.files.save(
        OUT,
        dict(
            methods=compared,
            packed_actual_followups=controls,
            protocol_sha256=codec.itch.digest(PROTOCOL),
        ),
    )
    print("Scored unseen caller cutoffs and four-bit control", flush=True)


if __name__ == "__main__":
    run()
