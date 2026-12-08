"""Select one timestamp plus one evidence bit before crossed venue/day deployment."""

import argparse
from collections import Counter
from itertools import product
import json

import market_itch_execution as itch
import market_origin_callers as paired
import market_origin_codec_data as destination
import market_origin_memory as mem
import market_tick_policy as campus

BITS = (
    "unused",
    "equal",
    "root_quarter",
    "physical_quarter",
    "root_1s",
    "physical_1s",
    "root_30s",
    "physical_30s",
    "gap_1s",
    "gap_30s",
)
CODES = tuple(product(("physical", "root"), BITS))
RESPONSES = mem.RESULTS / "origin_codec_responses.jsonl"
OUT = mem.RESULTS / "origin_codec_benchmark.json"
ARMS = ("blind", "payoff", "traces", "both")


def threshold(bit, t, c):
    return (
        c
        if bit.endswith("quarter")
        else t - (30 if bit.endswith("30s") else 1) * mem.NS
    )


def receipt(code, b, r, t, c):
    stamp, bit = code
    value = b if stamp == "physical" else r
    if bit == "unused":
        extra = False
    elif bit == "equal":
        extra = r == b
    elif bit.startswith("gap"):
        extra = b - r <= (30 if bit == "gap_30s" else 1) * mem.NS
    else:
        extra = (r if bit.startswith("root") else b) >= threshold(bit, t, c)
    return (value, extra, t, c)


def answer(code, record, first, kind, q):
    stamp, bit = code
    v, on, t, c = record
    physical = stamp == "physical"
    if (kind == 0) == physical:
        return int(v >= q)
    lo, hi = (0, v) if physical else (v, first)
    if bit == "equal" or bit.startswith("gap"):
        gap = {"equal": 0, "gap_1s": mem.NS, "gap_30s": 30 * mem.NS}[bit]
        if physical:
            if on:
                lo = max(lo, v - gap)
            else:
                hi = min(hi, v - gap - 1)
        elif on:
            hi = min(hi, v + gap)
        else:
            lo = max(lo, v + gap + 1)
    elif bit != "unused" and (bit.startswith("root") == physical):
        hinge = threshold(bit, t, c)
        if on:
            lo = max(lo, hinge)
        else:
            hi = min(hi, hinge - 1)
    if lo > hi:
        raise ValueError("Impossible one-bit receipt")
    return 1 if lo >= q else 0 if hi < q else 2


def first_rows(groups):
    return {key: paired.first_fills(rows) for key, rows in groups.items()}


def panel_counts(rows, code):
    cells = {"same": Counter(), "replaced": Counter()}
    for r in rows:
        c = cells["same" if r.birth == r.root else "replaced"]
        c["orders"] += 1
        record = receipt(code, r.birth, r.root, r.time, r.cutoff)
        for name, q in paired.cutoffs(r):
            for kind in (0, 1):
                act = answer(code, record, r.time, kind, q)
                y = int((r.root if kind else r.birth) >= q)
                c["requests"] += 1
                c["reads"] += act == 2
                c["wrong"] += act not in (y, 2)
                c[f"reads_{'lineage' if kind else 'physical'}_{name}"] += act == 2
    return cells


def total_counts(cells):
    total=Counter()
    for cell in cells.values():
        total.update(cell)
    return total


def readings(rows, code):
    counts = total_counts(panel_counts(rows, code))
    if counts["wrong"]:
        raise ValueError("Certified development writer issued a wrong answer")
    return counts["reads"]


def development():
    grouped = first_rows(itch.held())
    venues = {
        v: sorted(
            (r for k, rows in grouped.items() if k.startswith(v + "/") for r in rows),
            key=lambda x: x.row,
        )
        for v in ("BX", "PSX")
    }
    slices = {
        "16": [r for rows in venues.values() for r in rows[:16]],
        "64": [r for rows in venues.values() for r in rows[:64]],
        "all": [r for rows in venues.values() for r in rows],
    }
    scores = {n: [readings(rows, c) for c in CODES] for n, rows in slices.items()}
    selected = {
        n: CODES[min(range(len(CODES)), key=lambda i: s[i])] for n, s in scores.items()
    }
    examples = []
    for rows in venues.values():
        for same in (True, False):
            r = next(x for x in rows if (x.root == x.birth) == same)
            examples.append(
                dict(
                    fill_minus_physical_ns=r.time - r.birth,
                    fill_minus_root_ns=r.time - r.root,
                    fill_minus_quarter_ns=r.time - r.cutoff,
                )
            )
    return dict(
        scores=scores,
        chosen=selected,
        unique_orders={n: len(r) for n, r in slices.items()},
        strict_replacements={
            n: sum(x.root < x.birth for x in r) for n, r in slices.items()
        },
        examples=examples,
    )


def prompt(v, arm, dev):
    opening = (
        "Revise the persistent evidence writer of a financial agent.",
        "Choose a compact paid-record schema for an audit agent whose query will change after deployment.",
    )[v]
    text = opening + (
        ' Return only JSON {"stamp":"physical or root","bit":"one allowed predicate name"}. '
        "For every distinct resting order we read once. B is admission of its current reference; R is the root of its family, F its first scored fill, C its current quarter boundary. 0<=R<=B<=F. "
        "Choose one timestamp and one extra bit. A verified reader exploits all implications of that evidence. Each of six equally weighted future requests asks B or R versus C, F minus one second, or F minus thirty seconds. Minimize paid rereads, zero wrong. "
        "The old first caller asked only about B at the quarter boundary. New choices must be shared by all future orders. "
        "Allowed extra bit names: unused, equal (R=B), root_quarter, physical_quarter (named timestamp>=C), root_1s, physical_1s, root_30s, physical_30s (timestamp within named lookback, inclusive), gap_1s, gap_30s (B-R within named duration, inclusive)."
    )
    if arm in ("payoff", "both"):
        text += (
            " Read counts on the first sixteen distinct physical IDs at each of two previous venues: "
            + json.dumps(
                {"/".join(c): x for c, x in zip(CODES, dev["scores"]["16"])},
                sort_keys=True,
            )
            + "."
        )
    if arm in ("traces", "both"):
        text += (
            " Real past order ages in nanoseconds. Select the first unchanged and first replaced reference from each development venue; these four traces deliberately balance both kinds: "
            + json.dumps(dev["examples"], sort_keys=True)
            + "."
        )
    return text


def freeze(live=False):
    dev = development()
    proposed = campus.generate(
        live, lambda v, a: prompt(v, a, dev), ARMS, RESPONSES, "origin_codec_writer"
    )
    mem.data.files.save(
        destination.FROZEN,
        dict(
            programs=proposed,
            development=dev,
            options=CODES,
            protocol_sha256=mem.data.files.sha(destination.PROTOCOL.read_bytes()),
            training_manifest_sha256=itch.digest(itch.SOURCES),
        ),
    )
    print(
        "Writers frozen before crossed receiver evaluation", dev["chosen"], flush=True
    )


def live_stream(rows, code, legacy):
    ids = {}
    c = Counter()
    for r in rows:
        ordinal, first, record, old = ids.get(r.order, (0, r.time, None, None))
        k, q = mem.query(r, ordinal, "mixed")
        truth = int((r.root if k else r.birth) >= q)
        forced = not ordinal and legacy
        if forced:
            act = 2
        elif old is not None:
            act = mem.certificate(mem.public(r.time, q, k, first, old))
        elif record is not None:
            act = answer(code, record, first, k, q)
        else:
            act = mem.certificate(mem.public(r.time, q, k, first, mem.EMPTY))
        if act == 2:
            if forced:
                old = mem.retain("bit", r.birth, r.root, k, q, r.time)
            else:
                record = receipt(code, r.birth, r.root, r.time, r.cutoff)
                old = None
        c["requests"] += 1
        c["reads"] += act == 2
        c["followups"] += ordinal > 0
        c["followup_reads"] += ordinal > 0 and act == 2
        c["wrong"] += act not in (truth, 2)
        ids[r.order] = (ordinal + 1, first, record, old)
    return c


def run():
    frozen = mem.data.files.load(destination.FROZEN)
    if frozen["protocol_sha256"] != itch.digest(destination.PROTOCOL) or frozen[
        "training_manifest_sha256"
    ] != itch.digest(itch.SOURCES):
        raise ValueError("Writer training sources or protocol changed")
    groups = destination.held()
    first = first_rows(groups)
    scores = {}
    ranking = []
    for code in CODES:
        name = "/".join(code)
        stock = {k: panel_counts(rows, code) for k, rows in first.items()}
        stream = {
            ini: {
                k: live_stream(rows, code, ini == "legacy")
                for k, rows in groups.items()
            }
            for ini in ("cold", "legacy")
        }
        all_counts = {"same": Counter(), "replaced": Counter()}
        venues = {}
        for key, cells in stock.items():
            venue = key.split("/")[0]
            subtotal = venues.setdefault(
                venue, {"same": Counter(), "replaced": Counter()}
            )
            for g, x in cells.items():
                all_counts[g].update(x)
                subtotal[g].update(x)
        tot = total_counts(all_counts)
        if tot["wrong"] or any(
            v["wrong"] for view in stream.values() for v in view.values()
        ):
            raise ValueError("Writer contradicted an archived admission")
        balanced = (
            sum(x["reads"] / x["requests"] for x in all_counts.values()) / 2
            if all(x["requests"] for x in all_counts.values())
            else None
        )
        scores[name] = dict(
            by_group=stock,
            by_venue=venues,
            all=all_counts,
            total=tot,
            balanced_reread_fraction=balanced,
            mixed_stream=stream,
        )
        ranking.append(tot["reads"])
    choices = {
        "calibration/" + n: "/".join(c)
        for n, c in frozen["development"]["chosen"].items()
    }
    for k, p in frozen["programs"].items():
        obj = p["source"]
        c = (
            (obj.get("stamp"), obj.get("bit"))
            if isinstance(obj, dict) and set(obj) == {"stamp", "bit"}
            else ()
        )
        choices["model/" + k] = "/".join(c) if c in CODES else None
    two_times = {
        ini: {
            k: mem.stream(rows, "mixed", ini, "physical", mem.certificate, both=True)
            for k, rows in groups.items()
        }
        for ini in ("cold", "legacy")
    }
    oracle = Counter()
    for rows in first.values():
        for cell in paired.panel(rows, "physical", mem.certificate, both=True).values():
            oracle.update(cell)
    n = sum(map(len, first.values()))
    mem.data.files.save(
        OUT,
        dict(
            scores=scores,
            choices=choices,
            retrospective_peers=[
                "/".join(c) for c, v in zip(CODES, ranking) if v == min(ranking)
            ],
            invalid_fallback=dict(reads=6 * n, wrong=0),
            two_timestamp_cold_panel=oracle,
            two_timestamp_mixed=two_times,
            protocol_sha256=frozen["protocol_sha256"],
        ),
    )
    print("Crossed one-bit comparison", n, "unique orders", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--freeze", action="store_true")
    g.add_argument("--live-campus", action="store_true")
    args = p.parse_args()
    if args.live_campus or args.freeze:
        freeze(args.live_campus)
    else:
        run()
