"""Independently trace sampled original add, replacement and fill frames in the two source archives."""

from collections import defaultdict
import gzip

import market_itch_execution as itch
import market_origin_callers as pairs
import market_origin_memory as mem

OUT = mem.RESULTS / "origin_exchange_witnesses.json"


def number(raw, start, end):
    return int.from_bytes(raw[start:end], "big")


def witness_rows(venue, targets, manifest):
    path = itch.archive_file(manifest[venue])
    if itch.digest(path) != manifest[venue]["sha256"]:
        raise ValueError("Changed original exchange file")
    active = {}
    verified = {}
    last = max(targets)
    names = {v["symbol"] for v in targets.values()}
    with gzip.open(path, "rb") as raw:
        for row, symbol, kind, frame in itch.packets(raw, names, {}):
            if row > last:
                break
            oid = number(frame, 11, 19)
            key = (symbol, oid)
            when = number(frame, 5, 11)
            if kind in ("A", "F"):
                active[key] = (
                    oid,
                    row,
                    when,
                    row,
                    when,
                    0,
                    number(frame, 32, 36),
                    number(frame, 20, 24),
                )
            elif kind == "U":
                old = active.pop(key, None)
                if old is not None:
                    new = number(frame, 19, 27)
                    active[symbol, new] = (
                        *old[:3],
                        row,
                        when,
                        old[5] + 1,
                        number(frame, 31, 35),
                        number(frame, 27, 31),
                    )
            elif kind == "D":
                active.pop(key, None)
            elif kind in ("X", "C", "E") and key in active:
                order = active[key]
                qty = number(frame, 19, 23)
                if row in targets:
                    v = targets[row]
                    price = number(frame, 32, 36) if kind == "C" else order[6]
                    if (
                        kind == "X"
                        or (kind == "C" and frame[31:32] != b"Y")
                        or (symbol, oid, when, qty, price, order[2], order[4])
                        != (
                            v["symbol"],
                            v["physical_id"],
                            v["fill_ns"],
                            v["shares"],
                            v["reported_price"],
                            v["lineage_ns"],
                            v["physical_ns"],
                        )
                    ):
                        raise ValueError(
                            "Independent ITCH validation disagrees with a selected witness"
                        )
                    verified[row] = dict(
                        **v,
                        execution_message=kind,
                        original_id=order[0],
                        original_add_frame=order[1],
                        physical_admission_frame=order[3],
                        replacements_to_current=order[5],
                    )
                remain = order[-1] - qty
                if remain:
                    active[key] = (*order[:-1], remain)
                else:
                    del active[key]
    if verified.keys() != targets.keys():
        raise ValueError("Missing raw witness frame")
    return [verified[k] for k in sorted(verified)]


def run():
    held = itch.held()
    cases = defaultdict(dict)

    def add(venue, symbol, case, reason):
        raw = dict(case)
        idx = raw.pop("raw_frame")
        raw.pop("cutoff_ns", None)
        item = cases[venue].setdefault(
            idx, dict(symbol=symbol, raw_frame=idx, **raw, reasons=[])
        )
        item["reasons"].append(reason)

    for key, rows in held.items():
        if rows:
            venue, symbol = key.split("/")
            r = rows[0]
            add(
                venue,
                symbol,
                dict(
                    raw_frame=r.row,
                    physical_id=r.order,
                    fill_ns=r.time,
                    shares=r.shares,
                    reported_price=r.price,
                    lineage_ns=r.root,
                    physical_ns=r.birth,
                ),
                "first_eligible",
            )
    for key, case in mem.data.files.load(pairs.OUT)["witnesses"].items():
        venue, symbol, cut = key.split("/")
        add(venue, symbol, case, cut + "_disagreement")
    manifest = mem.data.files.load(itch.SOURCES)
    out = {v: witness_rows(v, items, manifest) for v, items in cases.items()}
    mem.data.files.save(OUT, out)
    print(
        "Raw exchange frame re-audit",
        {v: len(items) for v, items in out.items()},
        flush=True,
    )


if __name__ == "__main__":
    run()
