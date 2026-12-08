"""Check whether a pinned external financial workbook corpus supports exact replay."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parent
REPORT = ROOT / "data" / "market_receipts" / "finch_revalidation_preflight.json"
ORIGIN = "https://huggingface.co/datasets/FinWorkBench/Finch"
REVISION = "530700c"
WORKFLOWS_SHA256 = "0c8379da255b46c8e5022643d54fe4d448cde3ce8406e964744a9be651ba7c1f"
PILOT = ("0", "2")
SOURCE = "source_files_urls"
REFERENCE = "reference_file_urls"


def workbook(path):
    book = load_workbook(path, read_only=True, data_only=False, keep_links=False)
    try:
        sheets = {}
        for sheet in book.worksheets:
            populated = {}
            for row in sheet.iter_rows():
                for cell in row:
                    if cell.value is not None:
                        value = cell.value
                        if cell.data_type == "f" and not isinstance(value, str):
                            value = dict(value)
                        populated[cell.coordinate] = (cell.data_type, value)
            sheets[sheet.title] = populated
        return sheets
    finally:
        book.close()


def stats(source, reference):
    result = Counter()
    for name in sorted(set(source) | set(reference)):
        before, after = source.get(name, {}), reference.get(name, {})
        shared = before.keys() & after.keys()
        stable = sum(before[cell] == after[cell] for cell in shared)
        result.update(sheets=1, shared_sheets=name in source and name in reference,
                      stable=stable, changed=len(shared) - stable,
                      added=len(after.keys() - before.keys()), removed=len(before.keys() - after.keys()),
                      source_formulas=sum(cell[0] == "f" for cell in before.values()),
                      reference_formulas=sum(cell[0] == "f" for cell in after.values()))
    return result


def pinned_books(row, category):
    urls = [url for url in row[category] if url.lower().endswith(".xlsx")]
    return [url.replace("/resolve/main/", f"/resolve/{REVISION}/", 1) for url in urls]


def measure(index, directory):
    payload = index.read_bytes()
    if sha256(payload).hexdigest() != WORKFLOWS_SHA256:
        raise ValueError("The public source index no longer matches the pinned bytes")
    rows = [json.loads(line) for line in payload.splitlines()]
    candidates = [r for r in rows if pinned_books(r, SOURCE) and pinned_books(r, REFERENCE)]
    validation = [r for r in candidates if "Validation / Review" in r["task_type"]]
    selected = {}
    for row in validation:
        if row["id"] not in PILOT:
            continue
        urls = [*pinned_books(row, SOURCE), *pinned_books(row, REFERENCE)]
        if len(urls) != 2:
            raise ValueError("Pilot case lost its registered one-to-one workbook pairing")
        paths = [directory / Path(url).name for url in urls]
        files = [dict(url=url, sha256=sha256(path.read_bytes()).hexdigest()) for path, url in zip(paths, urls)]
        selected[row["id"]] = dict(task_type=row["task_type"], files=files, delta=stats(*map(workbook, paths)))
    if set(selected) != set(PILOT):
        raise ValueError("Pilot task missing from the registered source revision")
    return dict(origin=ORIGIN, revision=REVISION, license="CC BY 3.0", workflows_sha256=WORKFLOWS_SHA256,
                tasks=len(rows), workbook_pairs=len(candidates), validation_pairs=len(validation), pilot=selected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    result = measure(args.index, args.directory)
    if args.record and not REPORT.exists():
        REPORT.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    elif json.loads(REPORT.read_text()) != result:
        raise ValueError("The FINCH preflight report did not reproduce")
    print(json.dumps({k: v["delta"] for k, v in result["pilot"].items()}, indent=2))
