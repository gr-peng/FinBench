"""Freeze primary Item 4.02 amendments and their possible predecessor notices from EDGAR."""

import gzip
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from hashlib import sha256
from pathlib import Path

import requests

from build_data import DATA

ROOT = DATA / "notice_amendments"
WINDOWS = (("2025-01-01", "2025-12-31"), ("2026-01-01", "2026-11-30"))
EFTS = "https://efts.sec.gov/LATEST/search-index"
META = "https://data.sec.gov/submissions/"
FIELDS = ("accessionNumber", "form", "filingDate", "reportDate", "acceptanceDateTime", "primaryDocument", "items")
gate = threading.Lock()
last_read = 0.0


def fetch(url, **params):
    global last_read
    for attempt in range(3):
        with gate:
            time.sleep(max(0, .16 - (time.monotonic() - last_read)))
            last_read = time.monotonic()
        response = requests.get(url, params=params or None, timeout=25,
                                headers={"User-Agent": "Financial research analyst contact research@example.org"})
        if response.status_code not in {429, 500, 502, 503, 504}:
            response.raise_for_status()
            return response
        time.sleep(attempt + 1)
    response.raise_for_status()


def index(start, end, *, phrase='"non-reliance"'):
    params = dict(dateRange="custom", forms="8-K/A", startdt=start, enddt=end, size=100)
    if phrase is not None:
        params["q"] = phrase
    result, offset = [], 0
    while True:
        response = fetch(EFTS, **params, **{"from": offset})
        hits = response.json()["hits"]
        total = hits["total"]["value"]
        result.extend(hits["hits"])
        if len(result) >= total:
            break
        if not hits["hits"]:
            raise ValueError("Incomplete EDGAR search page")
        offset = len(result)
    rows = {}
    if len({h["_id"] for h in result}) != len(result):
        raise ValueError("Repeated hit across EDGAR search pages")
    for hit in result:
        source = hit["_source"]
        if (source.get("file_type") == "8-K/A" and "4.02" in source.get("items", ())
                and len(source["ciks"]) == 1):
            accession = hit["_id"].split(":")[0]
            rows[accession] = {"cik": int(source["ciks"][0]), "filed": source["file_date"],
                               "period": source["period_ending"]}
    return {"query": response.url, "total_hits": len(result), "primary": rows}


def records(raw):
    return [dict(zip(FIELDS, vals, strict=True)) for vals in zip(*(raw[f] for f in FIELDS), strict=True)]


def candidates(job):
    cik, amendments = job
    url = META + f"CIK{cik:010}.json"
    source = fetch(url).json()
    filing_data = source["filings"]
    recent = records(filing_data["recent"])
    selected = {r["accessionNumber"] for r in recent}
    earliest = min(v["filed"] for v in amendments.values())
    oldest = (date.fromisoformat(earliest) - timedelta(days=760)).isoformat()
    for archive in filing_data["files"]:
        if archive["filingTo"] < oldest or archive["filingFrom"] > max(r["filed"] for r in amendments.values()):
            continue
        for row in records(fetch(META + archive["name"]).json()):
            if row["accessionNumber"] not in selected:
                recent.append(row)
                selected.add(row["accessionNumber"])
    if not amendments.keys() <= selected:
        raise ValueError(f"Unmatched SEC submissions for {cik}")
    def eligible(row):
        if row["accessionNumber"] in amendments:
            return True
        if row["form"] not in ("8-K", "8-K/A"):
            return False
        return any(
            oldest <= row["filingDate"] <= seed["filed"]
            and (row["reportDate"] == seed["period"] or "4.02" in row["items"].split(","))
            for seed in amendments.values()
        )
    return [dict(row, cik=cik, company=source["name"], metadata_source=url)
            for row in recent if eligible(row)]


def save_filing(row, root=ROOT):
    accession = row["accessionNumber"].replace("-", "")
    cik = row["cik"]
    filename = row["primaryDocument"]
    url = f"https://www.sec.gov/Archives/edgar/data/{cik}/{accession}/{filename}"
    mirror = f"https://cdn.yahoofinance.com/prod/sec-filings/{cik:010}/{accession}/{filename}"
    dest = root / (accession + ".htm.gz")
    for location in (url, mirror):
        try:
            raw = fetch(location).content
            if b"<html" not in raw[:8000].lower() or len(raw) < 1800:
                continue
        except requests.RequestException:
            continue
        dest.write_bytes(gzip.compress(raw, mtime=0))
        return dict(row, file=dest.name, sha256=sha256(raw).hexdigest(), sec_url=url, downloaded_from=location)
    raise ValueError(f"Missing archived HTML {url}")


def main():
    ROOT.mkdir(exist_ok=True)
    searches = [index(a, b) for a, b in WINDOWS]
    by_issuer = {}
    for search in searches:
        for accession, value in search["primary"].items():
            by_issuer.setdefault(value["cik"], {})[accession] = value
    with ThreadPoolExecutor(max_workers=3) as pool:
        groups = list(pool.map(candidates, sorted(by_issuer.items())))
        filings = list(pool.map(save_filing, [row for group in groups for row in group]))
    dest = ROOT / "manifest.json"
    dest.write_text(json.dumps({"searches": searches, "filings": {f["accessionNumber"]: f for f in filings}},
                               indent=2, sort_keys=True) + "\n")
    print(f"{len(by_issuer)} issuers, {sum(len(s['primary']) for s in searches)} amendments, {len(filings)} candidate filings")


if __name__ == "__main__":
    main()
