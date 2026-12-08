"""Pin public QuantLib artifacts and obtain native date adjustments in isolated processes."""

import argparse
import calendar
import gzip
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import uuid
from datetime import date, timedelta
from pathlib import Path
from zipfile import ZipFile

import requests
from packaging.tags import sys_tags
from packaging.utils import parse_wheel_filename

ROOT = Path(__file__).resolve().parent / "data" / "quantlib_calendar"
SPEC = json.loads((ROOT / "protocol.json").read_text())
MANIFEST = ROOT / "sources.json"
SOURCE = ROOT / "calendar-1.38.cpp"
DEV = ROOT / "development.json"
PANEL = ROOT / "native_panel.json.gz"
MUTATIONS = ROOT / "native_mutations.json.gz"
PROBES = ("isBusinessDay", "isHoliday", "isWeekend", "isEndOfMonth", "isStartOfMonth")
CACHE = Path(
    os.environ.get(
        "FIN_HARNESS_WHEELS", str(ROOT.parents[2] / ".research-tmp" / "quantlib")
    )
)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def save(path, obj):
    raw = (
        json.dumps(
            obj,
            indent=None if path.suffix == ".gz" else 2,
            sort_keys=True,
            ensure_ascii=False,
        )
        + "\n"
    ).encode()
    content = gzip.compress(raw, mtime=0) if path.suffix == ".gz" else raw
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("xb") as stream:
            stream.write(content)
        if path.exists():
            temporary.chmod(path.stat().st_mode & 0o777)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def load(path):
    data = path.read_bytes()
    return json.loads(gzip.decompress(data) if path.suffix == ".gz" else data)


def fetch(url):
    response = requests.get(url, timeout=(12, 100))
    response.raise_for_status()
    return response.content


def fetch_artifacts():
    CACHE.mkdir(parents=True, exist_ok=True)
    records = load(MANIFEST) if MANIFEST.exists() else {}
    local_tags = list(sys_tags())
    for v in SPEC["releases"]:
        if v not in records:
            url = f"https://pypi.org/pypi/QuantLib/{v}/json"
            candidates = []
            for artifact in json.loads(fetch(url))["urls"]:
                if artifact["packagetype"] != "bdist_wheel":
                    continue
                tags = parse_wheel_filename(artifact["filename"])[3]
                compatible = [i for i, tag in enumerate(local_tags) if tag in tags]
                if compatible:
                    candidates.append((min(compatible), artifact["filename"], artifact))
            _, filename, artifact = min(candidates)
            records[v] = {
                "file": filename,
                "url": artifact["url"],
                "sha256": artifact["digests"]["sha256"],
                "uploaded": artifact["upload_time_iso_8601"],
                "metadata": url,
            }
        row = records[v]
        dest = CACHE / row["file"]
        if not dest.exists() or sha(dest.read_bytes()) != row["sha256"]:
            data = fetch(row["url"])
            if sha(data) != row["sha256"]:
                raise ValueError("QuantLib wheel digest mismatch")
            dest.write_bytes(data)
    upstream = "https://raw.githubusercontent.com/lballabio/QuantLib/v1.38/ql/time/calendar.cpp"
    if not SOURCE.exists():
        SOURCE.write_bytes(fetch(upstream))
    digest = sha(SOURCE.read_bytes())
    if "source" in records and records["source"]["sha256"] != digest:
        raise ValueError("Changed QuantLib source")
    records["source"] = {"file": SOURCE.name, "url": upstream, "sha256": digest}
    adjust_sources = {}
    for version in SPEC["releases"]:
        uri = f"https://raw.githubusercontent.com/lballabio/QuantLib/v{version}/ql/time/calendar.cpp"
        if version != "1.38" and version in records.get("adjust_sources", {}):
            adjust_sources[version] = records["adjust_sources"][version]
            continue
        content = SOURCE.read_bytes() if version == "1.38" else fetch(uri)
        start = content.index(b"    Date Calendar::adjust(")
        end = content.index(b"    Date Calendar::advance(", start)
        adjust_sources[version] = {
            "url": uri,
            "file_sha256": sha(content),
            "adjust_sha256": sha(content[start:end]),
        }
    records["adjust_sources"] = adjust_sources
    if not (ROOT / "LICENSE-QuantLib.txt").exists():
        with ZipFile(CACHE / records["1.38"]["file"]) as archive:
            license_file = next(
                n
                for n in archive.namelist()
                if n.endswith("/LICENSE.TXT") or n.lower().endswith("/license")
            )
            (ROOT / "LICENSE-QuantLib.txt").write_bytes(archive.read(license_file))
    save(MANIFEST, records)
    print("Pinned native wheels", ", ".join(SPEC["releases"]), flush=True)


def ordinal(value):
    return value.to_date().toordinal()


def qdate(ql, serial):
    value = date.fromordinal(serial)
    return ql.Date(value.day, value.month, value.year)


def native_worker(version, action):
    record = load(MANIFEST)[version]
    wheel = CACHE / record["file"]
    if not wheel.exists() or sha(wheel.read_bytes()) != record["sha256"]:
        raise ValueError("Run --fetch to restore the pinned wheel")
    with tempfile.TemporaryDirectory(prefix="fhb-quantlib-") as folder:
        with ZipFile(wheel) as library:
            library.extractall(folder)
        call = subprocess.run(
            [sys.executable, __file__, "--worker", folder, version, action],
            capture_output=True,
            text=True,
        )
        if call.returncode:
            raise RuntimeError(call.stderr[-1800:])
    return json.loads(call.stdout)


def make(ql, market):
    name, *args = SPEC["markets"][market]
    cls = getattr(ql, name)
    return cls(*(getattr(cls, s) for s in args))


def observed(cal, dates):
    values = {}
    for name in PROBES:
        method = getattr(cal, name, None)
        if method is not None:
            values[name] = "".join(
                "1" if method(d.weekday() if name == "isWeekend" else d) else "0"
                for d in dates
            )
    return values


def native_release(ql):
    first, last = [date.fromisoformat(v).toordinal() for v in SPEC["period"]]
    offset = first - 45
    dates = [qdate(ql, n) for n in range(offset, last + 46)]
    request_dates = dates[first - offset : last - offset + 1]
    rows = {}
    for market in SPEC["markets"]:
        cal = make(ql, market)
        answers = {
            c: [
                ordinal(cal.adjust(d, getattr(ql, c))) - ordinal(d)
                for d in request_dates
            ]
            for c in SPEC["conventions"]
        }
        rows[market] = {"observed": observed(cal, dates), "answers": answers}
    return {"first": first, "last": last, "offset": offset, "markets": rows}


def toggle(cal, d):
    if cal.isBusinessDay(d):
        cal.addHoliday(d)
    else:
        cal.removeHoliday(d)


def one_mutation(ql, cal, x, edit, conventions):
    dates = [qdate(ql, n) for n in range(x - 45, x + 46)]
    request = qdate(ql, x)

    def snapshot():
        answers = {
            c: ordinal(cal.adjust(request, getattr(ql, c))) - x for c in conventions
        }
        return {"observed": observed(cal, dates), "answers": answers}

    pre = snapshot()
    try:
        toggle(cal, qdate(ql, edit))
        post = snapshot()
    finally:
        cal.resetAddedAndRemovedHolidays()
    return {"x": x, "edit": edit, "offset": x - 45, "before": pre, "after": post}


def development(ql):
    x = date(2022, 1, 15).toordinal()
    ds = one_mutation(ql, ql.WeekendsOnly(), x, x + 1, ["Nearest"])
    api = {
        n: str(getattr(ql.Calendar, n).__doc__ or "").split("\n")[0][:210]
        for n in dir(ql.Calendar)
        if not n.startswith("_") and n != "thisown"
    }
    return {"api": api, "trace": ds, "calendar": "WeekendsOnly"}


def interventions(ql):
    rows = []
    for market in ("NYSE", "Shanghai", "Tokyo"):
        cal = make(ql, market)
        for month in range(1, 13):
            first = date(2024, month, 1)
            saturday = first + timedelta(days=(5 - first.weekday()) % 7)
            anchors = {
                first,
                saturday,
                first.replace(day=15),
                first.replace(day=calendar.monthrange(2024, month)[1]),
            }
            for anchor in sorted(anchors):
                x = anchor.toordinal()
                for edit in range(x - 3, x + 4):
                    rows.append(
                        {
                            "market": market,
                            **one_mutation(ql, cal, x, edit, SPEC["conventions"]),
                        }
                    )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--fetch", action="store_true")
    group.add_argument("--development", action="store_true")
    group.add_argument("--receive", action="store_true")
    group.add_argument("--worker", nargs=3, metavar=("DIR", "VERSION", "STAGE"))
    args = parser.parse_args()
    if args.worker:
        directory, version, action = args.worker
        sys.path.insert(0, directory)
        import QuantLib as ql

        if ql.__version__ != version or not Path(ql.__file__).is_relative_to(directory):
            raise ValueError("Unexpected QuantLib import")
        if action == "induce":
            from quantlib_observer_induction import train_native

            payload = train_native(ql)
        elif action == "design":
            from quantlib_observer_design import fit_schedules

            payload = fit_schedules(ql)
        elif action == "rank":
            from rank_transfer_data import native_source

            payload = native_source(ql)
        else:
            payload = {
                "dev": development,
                "release": native_release,
                "mutation": interventions,
            }[action](ql)
        print(json.dumps(payload))
    elif args.fetch:
        fetch_artifacts()
    elif args.development:
        save(DEV, native_worker(SPEC["releases"][0], "dev"))
    else:
        from quantlib_observer_transfer import FROZEN

        if not FROZEN.exists():
            raise ValueError(
                "Freeze all maintenance policies before opening the receivers"
            )
        save(PANEL, {v: native_worker(v, "release") for v in SPEC["releases"]})
        save(MUTATIONS, native_worker(SPEC["releases"][-1], "mutation"))


if __name__ == "__main__":
    main()
