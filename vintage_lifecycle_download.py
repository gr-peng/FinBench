"""Pin the official numeric receiver CSVs after the maintenance policies have been frozen."""

from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import date
from io import StringIO
from urllib.parse import urlencode

import requests

import vintage_lifecycle_experiment as study

DATES = ("2025-03-28", "2025-06-30", "2025-09-30", "2025-12-22", "2026-03-31", "2026-06-30", "2026-09-30")
STARTING_VERSION = {"A25J": 36, "IHYN": 39}


def acquire(job):
    series, idx = job
    day = DATES[idx]
    uri = f"/economy/grossdomesticproductgdp/timeseries/{series.lower()}/qna"
    if idx < len(DATES) - 1:
        uri += f"/previous/v{STARTING_VERSION[series] + idx}"
    url = "https://www.ons.gov.uk/generator?" + urlencode({"format": "csv", "uri": uri})
    path = study.paired.source.RAW / f"ons_{series.lower()}_lifecycle_{day.replace('-', '')}.csv"
    if path.exists():
        payload = path.read_bytes()
    else:
        with requests.Session() as cli:
            cli.trust_env = False
            cli.mount("https://www.ons.gov.uk/", requests.adapters.HTTPAdapter(max_retries=2))
            response = cli.get(url, timeout=(12, 35), allow_redirects=False)
            response.raise_for_status()
            payload = response.content
    if not 100 < len(payload) < 100000:
        raise ValueError("ONS response did not resemble a time series CSV")
    r = list(csv.reader(StringIO(payload.decode("utf-8-sig"))))
    label = date.fromisoformat(day).strftime("%d-%m-%Y")
    if r[1] != ["CDID", series] or r[2] != ["Source dataset ID", "QNA"] or r[5] != ["Release date", label]:
        raise ValueError(f"{series} filename differs from the official {day} CSV record")
    if not path.exists():
        path.write_bytes(payload)
    return series, dict(date=day, label=label, file=path.name, bytes=len(payload),
                        sha256=study.writers.files.sha(payload), url=url)


def download():
    specification = study.writers.files.load(study.FROZEN)
    if specification["protocol_sha256"] != study.writers.files.sha(study.author.PROTOCOL.read_bytes()):
        raise ValueError("Fresh receiver retrieval requires a frozen fit")
    jobs = [(series, i) for series in STARTING_VERSION for i in range(len(DATES))]
    assets = {s: [] for s in STARTING_VERSION}
    with ThreadPoolExecutor(max_workers=3) as workers:
        for series, version in workers.map(acquire, jobs):
            assets[series].append(version)
    result = {"sources": assets, "selection_sha256": study.writers.files.sha(study.FROZEN.read_bytes()),
              "model_programs_sha256": study.writers.files.sha(study.author.FROZEN.read_bytes())}
    if study.MANIFEST.exists() and study.writers.files.load(study.MANIFEST) != result:
        raise ValueError("Existing immutable receiver manifest differs")
    study.writers.files.save(study.MANIFEST, result)
    print(f"Pinned all {len(jobs)} official publication versions")


if __name__ == "__main__":
    download()
