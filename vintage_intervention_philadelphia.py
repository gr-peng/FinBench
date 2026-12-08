"""Prospectively test a frozen ONS harness edit on Philadelphia Fed vintage workbooks."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from itertools import pairwise, product

import openpyxl
import requests
from openpyxl.utils import get_column_letter

import vintage_intervention as train
import vintage_intervention_calendar as calendar
import vintage_intervention_experiment as study
import vintage_intervention_receipts_experiment as previous

files = study.files
archive = study.cohort.paired.source
PROTOCOL = study.PROTOCOL.with_name("vintage_intervention_philadelphia_protocol.json")
MANIFEST = PROTOCOL.with_name("vintage_intervention_philadelphia_sources.json")
OUT = study.cohort.writers.OUT / "vintage_intervention_philadelphia.json"
SEAL = study.cohort.writers.OUT / "vintage_intervention_philadelphia_sha256.json"


def acquire(item):
    code, url = item
    path = archive.RAW / f"{code.lower()}_intervention_quarterly.xlsx"
    if path.exists():
        payload = path.read_bytes()
    else:
        with requests.Session() as client:
            client.trust_env = False
            response = client.get(url, timeout=(12, 45), allow_redirects=False)
            response.raise_for_status()
            payload = response.content
    if not payload.startswith(b"PK\x03\x04") or len(payload) > 10_000_000:
        raise ValueError("Philadelphia Fed response did not match the workbook contract")
    if not path.exists():
        path.write_bytes(payload)
    return code, {"file": path.name, "bytes": len(payload), "sha256": files.sha(payload), "url": url}


def download(spec):
    frozen = files.load(previous.FROZEN)
    arm = frozen["results"]["decision/576/shared"]
    if not any(a != train.KEEP for a in arm["decisions"].values()):
        raise ValueError("Philadelphia receiver requires a frozen, nonempty scope")
    with ThreadPoolExecutor(max_workers=2) as workers:
        retrieved = dict(workers.map(acquire, spec["codes"].items()))
    study.scope.recorded(MANIFEST, {"scope_sha256": files.sha(previous.FROZEN.read_bytes()), "assets": retrieved})
    print(f"Pinned {len(retrieved)} Philadelphia Fed workbooks after the scope freeze")


def editions(code, entry, release_codes):
    path = archive.verify(entry)
    book = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        sheet = book.active
        rows = iter(sheet.values)
        release_names = [code + t for t in release_codes]
        positions = {str(x).upper().strip(): j for j, x in enumerate(next(rows)) if x is not None}
        columns = {name: positions[name] for name in release_names}
        numeric = {name: {} for name in release_names}
        for row_index, row in enumerate(rows, 2):
            q = archive.quarter(str(row[0]).replace(":", " "))
            if q is None:
                continue
            for name, col in columns.items():
                datum = row[col]
                if type(datum) in (int, float):
                    address = f"{sheet.title}!{get_column_letter(col + 1)}{row_index}"
                    numeric[name][q] = (Decimal(str(datum)), address)
        for name, column in numeric.items():
            growth = {}
            for q, (value, location) in sorted(column.items()):
                if q < 1997 * 4 or q - 4 not in column:
                    continue
                former, from_location = column[q - 4]
                if former <= 0:
                    raise ValueError("This published level cannot support a positive-base growth rate")
                ratio = (100 * (value / former - 1)).quantize(Decimal("0.0001"))
                growth[q] = archive.Observation(ratio, f"{location},{from_location}")
            axes = tuple(growth)
            if not axes or any(b != a + 1 for a, b in pairwise(axes)):
                raise ValueError(f"Quarterly growth has gaps in the pinned {name} vintage")
            yield archive.Archive(f"20{name[-4:]}", axes, {code: growth}, False)
    finally:
        book.close()


def evaluate(spec):
    frozen = files.load(previous.FROZEN)
    scope = frozen["results"]["decision/576/shared"]
    meta = files.load(MANIFEST)
    if (meta["scope_sha256"] != files.sha(previous.FROZEN.read_bytes()) or set(meta["assets"]) != set(spec["codes"])):
        raise ValueError("Receiver must match the frozen billing-only scope")
    lifecycle_spec = files.load(study.PROTOCOL)["receiver"]
    parent = dict(study.cohort.candidates())[files.load(study.cohort.FROZEN)["fitted"]]

    def rule(view):
        return scope["decisions"].get(train.scope(view), train.KEEP)

    totals, paths = defaultdict(Counter), {}
    for code, entry in meta["assets"].items():
        snapshots = list(editions(code, entry, spec["vintages"]))
        for load, seed, contract in product(study.cohort.DEMANDS, study.cohort.data.SEEDS, study.cohort.CONTRACTS):
            path = study.cohort.prepare_lifecycle(snapshots, load, seed, contract)
            modes = {"registered": (path, (1, 3)), "repeated": (path, (1, 2, 3, 4, 5)),
                     "aligned_shift": (calendar.rotate_tariffs(path), (2, 4))}
            cases = {}
            for (mode, (world, anchors)), iface in product(modes.items(), lifecycle_spec["interfaces"]):
                fitted = study.deploy(world, rule, parent, iface, anchors)
                baseline = study.deploy(world, lambda _: train.KEEP, parent, iface, anchors)
                base, actual = sum(x["cost"] for x in baseline), sum(x["cost"] for x in fitted)
                events = sum(x["changed"] for x in fitted)
                cases[f"{mode}/{iface}"] = {"factual": base, "learned": actual, "edits": events}
                for group in ("all", code):
                    totals[f"{group}/{mode}/{iface}"].update(
                        incumbent=base, edited=actual, changes=events, cases=1,
                        wins=int(actual < base), losses=int(actual > base),
                    )
            paths[f"{code}/{load}/{seed}/{contract}"] = cases
    result = {"paths": paths, "totals": dict(totals), "fixed_teaching_cost": scope["paid"]}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--download", action="store_true")
    mode.add_argument("--record", action="store_true")
    args = parser.parse_args()
    specification = files.load(PROTOCOL)
    if args.download:
        download(specification)
    else:
        result = evaluate(specification)
        study.scope.recorded(OUT, result)
        paths = [PROTOCOL, MANIFEST, OUT, previous.SEAL, study.cohort.writers.ROOT / "vintage_intervention_philadelphia.py"]
        paths += [archive.RAW / p["file"] for p in files.load(MANIFEST)["assets"].values()]
        stamps = {str(p.relative_to(study.cohort.writers.ROOT)): files.sha(p.read_bytes()) for p in paths}
        if args.record:
            study.scope.recorded(SEAL, stamps)
        elif files.load(SEAL) != stamps:
            raise ValueError("Philadelphia Fed lifecycle replay differs from the pinned result")
        print(f"Verified a frozen British intervention on {len(result['paths'])} US vintage lifecycles")
