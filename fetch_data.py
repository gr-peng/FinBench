"""Freeze public source files with byte hashes. Existing snapshots are reused."""

import gzip
import hashlib
import json
import os
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
FED = "https://www.philadelphiafed.org/-/media/FRBP/Assets/Surveys-And-Data/real-time-data/data-files/xlsx/"
FIRMS = {
    "AAPL": 320193,
    "MSFT": 789019,
    "GOOG": 1652044,
    "AMZN": 1018724,
    "META": 1326801,
    "NVDA": 1045810,
    "INTC": 50863,
    "IBM": 51143,
    "ORCL": 1341439,
    "CSCO": 858877,
    "COST": 909832,
    "PEP": 77476,
    "KO": 21344,
    "MCD": 63908,
    "XOM": 34088,
    "CVX": 93410,
    "JNJ": 200406,
    "WMT": 104169,
    "PFE": 78003,
    "AMD": 2488,
}


def download(name, url, expected=None):
    path = RAW / name
    if not path.exists():
        for attempt in range(3):
            try:
                headers = (
                    {}
                    if name.endswith(".csv")
                    else {
                        "User-Agent": "Academic Financial Harness Benchmark/0.1 (public financial archive research)"
                    }
                )
                response = requests.get(
                    url, timeout=(12, 20 if name.endswith(".csv") else 75), headers=headers
                )
                response.raise_for_status()
                body = response.content
                if expected and hashlib.sha256(body).hexdigest() != expected["source_sha256"]:
                    raise RuntimeError(
                        f"The upstream source has changed since the frozen release: {name}"
                    )
                if name.endswith(".gz"):
                    if "facts" not in json.loads(body):
                        raise ValueError(f"Unexpected SEC JSON for {url}")
                    body = gzip.compress(body, mtime=0)
                elif name.endswith(".csv"):
                    if not body.startswith(b"observation_date,UNRATE_"):
                        raise ValueError(f"Unexpected ALFRED CSV for {url}")
                elif not body.startswith(b"PK"):
                    raise ValueError(f"Unexpected workbook format for {url}")
                temp = path.with_suffix(path.suffix + f".{os.getpid()}.part")
                temp.write_bytes(body)
                temp.replace(path)
                break
            except (requests.RequestException, ValueError):
                if attempt == 2:
                    raise
                time.sleep(1 + attempt)
    packed = path.read_bytes()
    body = gzip.decompress(packed) if name.endswith(".gz") else packed
    entry = {
        "file": name,
        "url": url,
        "source_bytes": len(body),
        "source_sha256": hashlib.sha256(body).hexdigest(),
        "file_sha256": hashlib.sha256(packed).hexdigest(),
    }
    if expected and entry != expected:
        raise RuntimeError(f"Existing snapshot differs from its manifest: {name}")
    return entry


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    targets = [(x, FED + x) for x in ("rucQvMd.xlsx", "ROUTPUTQvQd.xlsx")]
    for vintage in ("1990-02-02", "1996-03-08", "1996-04-05"):
        url = (
            "https://alfred.stlouisfed.org/graph/alfredgraph.csv?id=UNRATE&vintage_date=" + vintage
        )
        targets.append(
            ("alfred_UNRATE_" + vintage + ".csv", url + "&cosd=1990-01-01&coed=1990-01-01")
        )
    targets += [
        (f"{ticker}.json.gz", f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json")
        for ticker, cik in FIRMS.items()
    ]
    manifest_path = ROOT / "data" / "sources.json"
    pinned = {}
    if manifest_path.exists():
        pinned = {e["file"]: e for e in json.loads(manifest_path.read_text())}
    manifest = []
    for name, url in targets:
        entry = download(name, url, pinned.get(name))
        manifest.append(entry)
        print(name, entry["source_bytes"], entry["source_sha256"][:12], flush=True)
        time.sleep(0.15)
    tmp_manifest = manifest_path.with_suffix(f".{os.getpid()}.tmp")
    tmp_manifest.write_text(json.dumps(manifest, indent=2) + "\n")
    tmp_manifest.replace(manifest_path)


if __name__ == "__main__":
    main()
