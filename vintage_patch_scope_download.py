"""Retrieve the official numeric archive only after the patch and supported contexts are frozen."""

import csv
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from io import StringIO
from itertools import product
from urllib.parse import urlencode

import requests

import vintage_patch_scope as scope


def acquire(series, ordinal, day, first, total, *, study="patch_scope"):
    uri = f"/economy/grossdomesticproductgdp/timeseries/{series.lower()}/qna"
    if ordinal < total - 1:
        uri += f"/previous/v{first + ordinal}"
    url = "https://www.ons.gov.uk/generator?" + urlencode({"format": "csv", "uri": uri})
    path = scope.cohort.paired.source.RAW / f"ons_{series.lower()}_{study}_{day.replace('-', '')}.csv"
    if path.exists():
        payload = path.read_bytes()
    else:
        with requests.Session() as conn:
            conn.trust_env = False
            conn.mount("https://www.ons.gov.uk/", requests.adapters.HTTPAdapter(max_retries=2))
            response = conn.get(url, timeout=(12, 35), allow_redirects=False)
            response.raise_for_status()
            payload = response.content
    if not 100 < len(payload) < 100_000:
        raise ValueError("Official source did not resemble a time series CSV")
    rows = list(csv.reader(StringIO(payload.decode("utf-8-sig"))))
    label = date.fromisoformat(day).strftime("%d-%m-%Y")
    if (len(rows) < 7 or rows[1] != ["CDID", series] or rows[2] != ["Source dataset ID", "QNA"]
            or rows[5] != ["Release date", label]):
        raise ValueError(f"ONS did not return {series} for the specified {day} release")
    if not path.exists():
        path.write_bytes(payload)
    return series, {"file": path.name, "label": label, "sha256": scope.files.sha(payload),
                    "bytes": len(payload), "url": url, "date": day}


def download():
    fixed = scope.files.load(scope.FROZEN)
    if (fixed["protocol_sha256"] != scope.files.sha(scope.PROTOCOL.read_bytes())
            or fixed["paired_sha256"] != scope.files.sha(scope.paired.FROZEN.read_bytes())):
        raise ValueError("The learning protocol must be frozen before retrieving additional ONS versions")
    spec = scope.files.load(scope.PROTOCOL)["receiver"]
    versions = list(enumerate(spec["dates"]))
    receiver = {code: [] for code in spec["codes"]}
    with ThreadPoolExecutor(max_workers=3) as conn:
        fetched = [conn.submit(acquire, code, ordinal, day, spec["first_numbered_version"], len(versions))
                   for code, (ordinal, day) in product(receiver, versions)]
        for task in fetched:
            code, source = task.result()
            receiver[code].append(source)
    scope.recorded(scope.MANIFEST, {"frozen_sha256": scope.files.sha(scope.FROZEN.read_bytes()), "sources": receiver})
    print(f"Pinned {sum(map(len, receiver.values()))} official versions for the frozen scoped edit")


if __name__ == "__main__":
    download()
