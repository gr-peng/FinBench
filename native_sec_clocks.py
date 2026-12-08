"""Archive actual SEC filing/acceptance metadata for the next native-tool assessment."""

import argparse
import collections
import datetime as dt
import gzip
import hashlib
import json
import time
from zoneinfo import ZoneInfo

import requests

from build_data import DATA
from fetch_data import FIRMS

FOLDER = DATA / "native_sec"
FORMS = {"10-K", "10-K/A", "10-Q", "10-Q/A", "8-K", "8-K/A"}
ET = ZoneInfo("America/New_York")
HOST = "https://data.sec.gov/submissions/"


def snapshot(path, url):
    if path.exists():
        return gzip.decompress(path.read_bytes())
    last = None
    for attempt in range(3):
        try:
            with requests.get(
                url,
                headers={
                    "Accept-Encoding": "identity",
                    "User-Agent": "Academic Financial Harness Benchmark/0.1 (public financial archive research)",
                },
                timeout=(8, 16),
            ) as reply:
                reply.raise_for_status()
                data = reply.content
            json.loads(data)
            break
        except (requests.RequestException, ValueError) as error:
            last = error
            time.sleep(attempt + 1)
    else:
        raise RuntimeError(f"Could not read {url}: {type(last).__name__}") from last
    temp = path.with_suffix(".partial")
    temp.write_bytes(gzip.compress(data, mtime=0))
    temp.replace(path)
    return data


def extract(firm, document, source):
    columns = ("accessionNumber", "filingDate", "reportDate", "acceptanceDateTime", "form")
    recent = document["filings"]["recent"]
    for accession, filed, period, accepted, form in zip(*(recent[c] for c in columns), strict=True):
        if form not in FORMS or not accepted or not period or not "2018" <= filed < "2026-11":
            continue
        stamp = dt.datetime.fromisoformat(accepted.replace("Z", "+00:00"))
        if stamp.tzinfo is None:
            raise ValueError(f"Missing official timezone for {accession}")
        local_date = stamp.astimezone(ET).date().isoformat()
        yield {
            "firm": firm,
            "form": form,
            "accession": accession,
            "report_date": period,
            "filing_date": filed,
            "accepted_at": accepted,
            "accepted_local_date": local_date,
            "timing_relation": (
                "acceptance_before_filing_date"
                if local_date < filed
                else "acceptance_after_filing_date" if local_date > filed else "same_date"
            ),
            "source": source,
        }


def run(download=False):
    FOLDER.mkdir(exist_ok=True)
    manifest, records, unavailable = [], [], []
    old_manifest = FOLDER / "sources.json"
    pinned = (
        {row["source"]: row["sha256"] for row in json.loads(old_manifest.read_text())}
        if old_manifest.exists()
        else {}
    )
    for firm, cik in FIRMS.items():
        label = f"CIK{cik:010d}.json.gz"
        path = FOLDER / label
        url = HOST + label.removesuffix(".gz")
        if not download and not path.exists():
            if label in pinned:
                raise ValueError(f"Missing pinned source {label}")
            continue
        try:
            data = snapshot(path, url)
        except RuntimeError:
            unavailable.append(firm)
            print(f"SEC snapshot temporarily unavailable for {firm}", flush=True)
            continue
        digest = hashlib.sha256(data).hexdigest()
        if label in pinned and digest != pinned[label]:
            raise ValueError(f"Pinned SEC snapshot changed: {label}")
        records.extend(extract(firm, json.loads(data), label))
        manifest.append({"source": label, "url": url, "sha256": digest})
        if download:
            time.sleep(0.15)
    records.sort(key=lambda r: (r["filing_date"], r["accession"]))
    summary = collections.Counter((r["form"], r["timing_relation"]) for r in records)
    # Replay cases use only explicit metadata semantics, never inferred public availability.
    witnesses = []
    for row in records:
        if row["timing_relation"] == "same_date":
            continue
        cutoff = min(row["filing_date"], row["accepted_local_date"])
        witnesses.append(
            {
                "accession": row["accession"],
                "source": row["source"],
                "issuer": row["firm"],
                "form": row["form"],
                "cutoff_eastern_date": cutoff,
                "accepted_by_cutoff": row["accepted_local_date"] <= cutoff,
                "filing_date_on_or_before_cutoff": row["filing_date"] <= cutoff,
            }
        )
    (FOLDER / "sources.json").write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n")
    (FOLDER / "events.jsonl").write_text(
        "".join(json.dumps(r, sort_keys=True) + "\n" for r in records)
    )
    (FOLDER / "date_witnesses.jsonl").write_text(
        "".join(json.dumps(r, sort_keys=True) + "\n" for r in witnesses)
    )
    summary = {
        "files": len(manifest),
        "records": len(records),
        "unavailable": unavailable,
        "paired_date_witnesses": len(witnesses),
        "counts": {" | ".join(k): v for k, v in sorted(summary.items())},
        "reference": "SEC Submissions API fields; acceptance timestamp is not asserted to be public dissemination time",
    }
    (FOLDER / "summary.json").write_text(json.dumps(summary, sort_keys=True, indent=2) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true")
    run(parser.parse_args().download)
