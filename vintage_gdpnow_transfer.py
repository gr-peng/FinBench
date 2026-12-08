"""Evaluate the frozen migration policy on the official GDPNow forecast vintage mirror."""

import argparse
from collections import Counter, defaultdict
import csv
from datetime import date, timedelta
from decimal import Decimal
from io import TextIOWrapper
from itertools import product
from zipfile import ZipFile

import vintage_gdpnow_download as snapshot
import vintage_probe_writer as writers
import vintage_regime_experiment as study
import vintage_regime_migration as migrate
import vintage_regime_monitor as monitor

PROTOCOL = writers.PROTOCOL.with_name("vintage_regime_gdpnow.json")
OUT = writers.OUT / "vintage_gdpnow_transfer.json"
SEAL = writers.OUT / "vintage_gdpnow_transfer_sha256.json"


def releases():
    manifest = writers.files.load(snapshot.MANIFEST)
    if snapshot.RAW.stat().st_size != manifest["bytes"]:
        raise ValueError("ALFRED archive size changed")
    if writers.files.sha(snapshot.RAW.read_bytes()) != manifest["sha256"]:
        raise ValueError("ALFRED archive fingerprint changed")
    quarters = defaultdict(list)
    with ZipFile(snapshot.RAW) as z, z.open("obs._by_real-time_period.csv") as f:
        rows = csv.DictReader(TextIOWrapper(f, encoding="utf-8-sig"))
        expected = ["period_start_date", "GDPNOW", "realtime_start_date", "realtime_end_date"]
        if rows.fieldnames != expected:
            raise ValueError("Unrecognized real-time observation schema")
        previous = {}
        dates = set(manifest["dates"])
        for i, row in enumerate(rows, 2):
            period = date.fromisoformat(row["period_start_date"])
            start = date.fromisoformat(row["realtime_start_date"])
            until = date.fromisoformat(row["realtime_end_date"]) if row["realtime_end_date"] else None
            value = Decimal(row["GDPNOW"])
            if (start < period or (until is not None and start > until)
                    or start.isoformat() not in dates or not value.is_finite()):
                raise ValueError("Invalid vintage record")
            if period in previous and previous[period] != start - timedelta(days=1):
                raise ValueError("A forecast real-time period is discontinuous")
            previous[period] = until
            quarters[period].append((start.isoformat(), value, i))
    if len(quarters) != 38 or min(quarters).isoformat() != "2016-07-01" or max(quarters).isoformat() != "2025-10-01":
        raise ValueError("Quarter coverage differs from registration")
    return quarters


def classify(x, band):
    return 0 if x < -band else 2 if x > band else 1


def score(quarters, band):
    profiles = defaultdict(Counter)
    periods = defaultdict(set)
    affected = defaultdict(set)
    witnesses = {}
    for p, records in quarters.items():
        split = "2024_25" if p.year >= 2024 else "through_2023"
        records = records[:13]
        for i in range(len(records)):
            for g in study.GAPS:
                if i + g >= len(records):
                    continue
                observed = records[i:i + g + 1]
                world = tuple(classify(v, band) for _, v, _ in observed)
                profiles[split][world] += 1
                periods[split].add(p)
                if monitor.actual(world, 0):
                    affected[split].add(p)
                binary = tuple(int(v != 0) for v in world)
                if split not in witnesses and monitor.actual(world, 0) != monitor.actual(binary, 0):
                    witnesses[split] = dict(quarter=p.isoformat(),
                                            rows=[r for _, _, r in observed],
                                            dates=[d for d, _, _ in observed],
                                            archived_values=[str(x) for _, x, _ in observed])
    output = {}
    for split, counts in profiles.items():
        results = defaultdict(Counter)
        for world, n in counts.items():
            for fee in study.FEES:
                for q in (0, 2):
                    old = monitor.simulator(world, 3, q, fee, "project_binary")
                    for k, x in old.items():
                        results[f"{fee}/{q}/stale_projection"][k] += n * x
                for before, after in product((0, 2), repeat=2):
                    for layout in migrate.LAYOUTS:
                        record = migrate.reuse(world, before, after, fee, layout)
                        for k, x in record.items():
                            results[f"{fee}/{before}/{after}/{layout}"][k] += n * x
        output[split] = dict(periods=len(periods[split]), intervals=counts.total(),
                             periods_with_category_change=len(affected[split]),
                             witness=witnesses.get(split), results=results)
    return output


def run():
    quarters = releases()
    result = {band: score(quarters, Decimal(band)) for band in ("0", "0.25")}
    writers.files.save(OUT, dict(eligible_records=len(quarters),
                                vintage_counts={q.isoformat(): len(rows) for q, rows in quarters.items()},
                                interfaces=result))
    return result


def signatures():
    targets = (PROTOCOL, snapshot.RAW, snapshot.MANIFEST, migrate.SEAL, OUT,
               writers.ROOT / "vintage_gdpnow_transfer.py", writers.ROOT / "vintage_gdpnow_download.py")
    return {str(p.relative_to(writers.ROOT)): writers.files.sha(p.read_bytes()) for p in targets}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    run()
    sig = signatures()
    if args.record:
        if SEAL.exists():
            raise ValueError("GDPNow transfer reference already exists")
        writers.files.save(SEAL, sig)
    elif SEAL.exists() and sig != writers.files.load(SEAL):
        raise ValueError("GDPNow transfer replay differs")
    print(f"Verified GDPNow transfer and {len(sig)} fingerprints")
