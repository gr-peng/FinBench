"""Acquire the pinned FINCH input/reference workbook pairs used by the release benchmark."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import io
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

from finch_revalidation_preflight import ORIGIN, REVISION, SOURCE, REFERENCE, WORKFLOWS_SHA256, pinned_books

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "market_receipts"
PROTOCOL = DATA / "finch_release_protocol.json"
MANIFEST = DATA / "finch_release_assets.json"
ASSETS = ROOT / "data" / "finch_release_assets"
INDEX = f"{ORIGIN}/resolve/{REVISION}/finch_workflows_test.jsonl"


def fetch(url, limit):
    with urlopen(url, timeout=30) as response:
        data = response.read(limit + 1)
    if len(data) > limit:
        raise ValueError("Remote asset exceeds the registered limit")
    return data


def pairs(index):
    data = index.read()
    if sha256(data).hexdigest() != WORKFLOWS_SHA256:
        raise ValueError("The source index differs from the pinned catalog")
    for raw in data.splitlines():
        row = json.loads(raw)
        if ("Validation / Review" in row["task_type"]
                and all(len(row[k]) == 1 and len(pinned_books(row, k)) == 1 for k in (SOURCE, REFERENCE))):
            yield row["id"], row["business_type"], [pinned_books(row, key)[0] for key in (SOURCE, REFERENCE)]


def receive(url, limit):
    name = Path(url).name
    address = ASSETS / name
    if not address.exists():
        for attempt in range(3):
            try:
                data = fetch(url, limit)
                break
            except OSError:
                if attempt == 2:
                    raise
        with NamedTemporaryFile(dir=ASSETS, delete=False) as tmp:
            tmp.write(data)
        Path(tmp.name).replace(address)
    data = address.read_bytes()
    if len(data) > limit or not data.startswith(b"PK"):
        raise ValueError(f"Corrupt or oversized workbook {name}")
    return dict(url=url, sha256=sha256(data).hexdigest(), bytes=len(data), name=name)


def acquire(index=None):
    ASSETS.mkdir(parents=True, exist_ok=True)
    source = index.open("rb") if index else io.BytesIO(fetch(INDEX, 500_000))
    with source:
        registered = list(pairs(source))
    limit = json.loads(PROTOCOL.read_text())["limits"]["download_bytes_per_workbook"]
    assets = {case: {"business_type": kind, "workbooks": []} for case, kind, _ in registered}
    unavailable = {}
    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = [(case, url, pool.submit(receive, url, limit)) for case, _, urls in registered for url in urls]
        for case, url, future in futures:
            try:
                assets[case]["workbooks"].append(future.result())
            except (OSError, ValueError) as error:
                unavailable.setdefault(case, []).append(dict(url=url, reason=type(error).__name__))
    return dict(source=INDEX, index_sha256=WORKFLOWS_SHA256, cases=assets, unavailable=unavailable)


def verify():
    manifest = json.loads(MANIFEST.read_text())
    if manifest["index_sha256"] != WORKFLOWS_SHA256:
        raise ValueError("The acquisition manifest uses a different source index")
    for row in manifest["cases"].values():
        for link in row["workbooks"]:
            data = (ASSETS / link["name"]).read_bytes()
            if len(data) != link["bytes"] or sha256(data).hexdigest() != link["sha256"]:
                raise ValueError(f"Recorded workbook changed: {link['name']}")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path)
    parser.add_argument("--acquire", action="store_true")
    args = parser.parse_args()
    if args.acquire:
        result = acquire(args.index)
        if MANIFEST.exists() and result != json.loads(MANIFEST.read_text()):
            raise ValueError("The pinned asset set changed")
        MANIFEST.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n")
    else:
        result = verify()
    print(f"{len(result['cases']) - len(result['unavailable'])} verified workbook pairs")
