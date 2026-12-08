"""Check whether unchanged public endpoints conceal changes to a cached revision clock."""

import argparse
from collections import Counter

from openpyxl.utils import get_column_letter

import market_origin_vintage_transfer as vint
from market_origin_vintage_transfer import codec, mem

PROTOCOL = mem.data.origin.data.BASE / "vintage_cache_change_protocol.json"
OUT = mem.RESULTS / "vintage_cache_change_benchmark.json"
SEAL = mem.RESULTS / "vintage_cache_change_replay_sha256.json"
GAPS = (1, 2, 4, 8)


def recover(i, j, endpoint_before, endpoint_now, old, read):
    probes = 0
    for pos in range(j - 1, i, -1):
        previous = read(pos)
        probes += 1
        if previous != endpoint_now:
            return pos + 1, probes
    return (i + 1 if endpoint_before != endpoint_now else old), probes


def dataset(series, start_year, end_year):
    by_gap = {str(g): Counter() for g in GAPS}
    witnesses = {}
    affected = set()
    considered = set()
    for period, row, cells, times, sheet in vint.archive_rows(
        series, start_year, end_year
    ):
        first = next(
            (i for i, x in enumerate(cells) if vint.value(x) is not None), None
        )
        if first is None or first == 0:
            continue
        values = []
        last = []
        latest = first
        for i in range(first, min(len(cells), first + 13)):
            x = vint.value(cells[i])
            if x is None:
                break
            if values and x != values[-1]:
                latest = i
            values.append(x)
            last.append(latest - first)
        for i in range(1, len(values) - 1):
            for gap in GAPS:
                j = i + gap
                if j >= len(values):
                    continue
                c = by_gap[str(gap)]
                old, current = last[i], last[j]
                same = values[i] == values[j]
                considered.add(period)
                c["requests"] += 1
                c["endpoints_equal"] += same
                c["latest_date_changed"] += old != current
                reverted = same and old != current
                c["returned_to_initial_value"] += reverted
                if reverted:
                    affected.add(period)
                    if str(gap) not in witnesses:
                        witnesses[str(gap)] = dict(
                            period=period,
                            sheet=sheet,
                            workbook=vint.NAMES[series],
                            cells=[
                                f"{get_column_letter(first + k + 2)}{row}"
                                for k in range(i, j + 1)
                            ],
                            vintage_ordinals=times[first + i : first + j + 1],
                            observed_levels=[str(v) for v in values[i : j + 1]],
                            old_last=times[first + old],
                            new_last=times[first + current],
                        )
                date, probes = recover(
                    i, j, values[i], values[j], old, values.__getitem__
                )
                one_step = (old if same else j) if gap == 1 else current
                estimates = {
                    "full": (current, 1, 0),
                    "equal_reuse": (old if same else current, int(not same), 0),
                    "safe_endpoints": (one_step, int(gap != 1), 0),
                    "backward": (date, 0, probes),
                }
                for name, (ans, full, cheap) in estimates.items():
                    c[name + "_wrong"] += ans != current
                    c[name + "_full"] += full
                    c[name + "_cells"] += cheap
                    c[name + "_cost"] += 20 * full + cheap
                if date != current or one_step != current:
                    raise ValueError("A certified revision-date policy failed")
    total = Counter()
    for cell in by_gap.values():
        total.update(cell)
    return dict(
        by_gap=by_gap,
        all=total,
        distinct_periods=len(considered),
        affected_periods=len(affected),
        witnesses=witnesses,
    )


def run():
    res = {
        k: {s: dataset(s, *bounds) for s in vint.NAMES}
        for k, bounds in (("development", (2000, 2019)), ("held", (2020, 2023)))
    }
    mem.data.files.save(
        OUT, dict(results=res, protocol_sha256=codec.itch.digest(PROTOCOL))
    )
    print("Scored vintage-date maintenance and endpoint reversions", flush=True)


def signature():
    files = [
        PROTOCOL,
        *vint.MANIFESTS,
        *(vint.RAW / name for name in vint.NAMES.values()),
        OUT,
    ]
    return {str(p.relative_to(vint.BASE.parent)): codec.itch.digest(p) for p in files}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--record", action="store_true")
    args = p.parse_args()
    run()
    if args.record:
        if SEAL.exists():
            raise ValueError("Reference exists")
        mem.data.files.save(SEAL, signature())
    elif SEAL.exists() and signature() != mem.data.files.load(SEAL):
        raise ValueError("Revision-date experiment fingerprints differ")
