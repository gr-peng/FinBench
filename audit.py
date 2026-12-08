"""Independently trace normalized rows to frozen official files and check splits."""

import collections
import csv
import gzip
import hashlib
import json
import re
from decimal import Decimal

import openpyxl

from benchmark import ROOT, episodes, load_records, public_input
from harness import timeline
from sql_experiment import cases


def verify():
    data = ROOT / "data"
    raw = data / "raw"
    manifest = json.loads((data / "sources.json").read_text())
    books, sec, alfred = {}, {}, {}
    for m in manifest:
        payload = (raw / m["file"]).read_bytes()
        assert hashlib.sha256(payload).hexdigest() == m["file_sha256"]
        source = gzip.decompress(payload) if m["file"].endswith(".gz") else payload
        assert (
            len(source) == m["source_bytes"]
            and hashlib.sha256(source).hexdigest() == m["source_sha256"]
        )
        if m["file"].endswith(".xlsx"):
            books[m["file"]] = openpyxl.load_workbook(
                raw / m["file"], read_only=False, data_only=True
            ).active
        elif m["file"].endswith(".csv"):
            header, obs = list(csv.reader(source.decode().splitlines()))
            vintage = m["file"].removeprefix("alfred_UNRATE_").removesuffix(".csv")
            assert (
                header == ["observation_date", "UNRATE_" + vintage.replace("-", "")]
                and obs[0] == "1990-01-01"
            )
            alfred[vintage] = obs[1]
        else:
            index = set()
            for tag, content in json.loads(source)["facts"]["us-gaap"].items():
                for r in content.get("units", {}).get("USD", []):
                    if "start" in r:
                        index.add(
                            (
                                tag,
                                r["start"],
                                r["end"],
                                r["filed"],
                                r["accn"],
                                Decimal(str(r["val"])),
                            )
                        )
            sec[m["file"].split(".")[0]] = index
    records = load_records()
    entries = 0
    for r in records:
        for e in r["entries"]:
            entries += 1
            if r["source"] == "SEC":
                start, end = e["period"].split("/")
                assert (r["metric"], start, end, e["at"], e["ref"], Decimal(e["value"])) in sec[
                    r["entity"]
                ]
            else:
                file, locator = e["ref"].split("#")
                sheet, cells = locator.split("!")
                book = books[file]
                addresses = cells.split("/")
                cell = book[addresses[0]]
                assert book.title == sheet and str(book.cell(cell.row, 1).value) == r["period"]
                y, q = re.search(r"(\d\d)Q([1-4])$", book.cell(1, cell.column).value).groups()
                assert e["at"] == f"{'19' if int(y)>=65 else '20'}{y}-Q{q}"
                v = Decimal(str(cell.value))
                if len(addresses) == 2:
                    previous = book[addresses[1]]
                    assert previous.row == cell.row - 1 and previous.column == cell.column
                    v = ((v / Decimal(str(previous.value)) - 1) * 100).quantize(Decimal("0.0001"))
                assert v == Decimal(e["value"])
    eps = episodes(records)
    twins = collections.defaultdict(dict)
    for e in eps:
        inc, peer = e["rec"], e["peer"]
        decision, notice = timeline(inc, e["arm"])
        assert max(r["at"] for r in peer["entries"]) < decision
        assert all(
            min(x["at"] for x in r["entries"]) > notice for r in e["transfer"] + e["healthy"]
        )
        assert len({inc["id"], peer["id"], *[r["id"] for r in e["transfer"] + e["healthy"]]}) == 6
        assert all(r["entity"] != inc["entity"] for r in e["transfer"] if inc["source"] == "SEC")
        twins[inc["id"]][e["arm"]] = json.dumps(public_input(e, []), sort_keys=True)
    pairs = 0
    for group in twins.values():
        if len(group) > 1:
            assert group["revision"] == group["stale"] and group["cancelled"] == group["healthy"]
            pairs += 2
    sql = cases()
    assert not {c["entity"] for c in sql if c["split"] == "development"} & {
        c["entity"] for c in sql if c["split"] == "holdout"
    }
    assert max(c["params"]["cutoff"] for c in sql if c["split"] == "development") < min(
        c["params"]["cutoff"] for c in sql if c["split"] == "holdout"
    )
    sql_rows = 0
    for c in sql:
        for r in [c["reference"], c["annual"], c["interim"], *c["rows"]]:
            assert (
                c["metric"],
                r["start"],
                r["end"],
                r["filed"],
                r["accession"],
                Decimal(r["value"]),
            ) in sec[c["entity"]]
            sql_rows += 1
        if not c["direct_at_cutoff"]:
            assert c["reference"]["filed"] > c["params"]["cutoff"]
            assert c["annual"]["value"] - c["interim"]["value"] == c["reference"]["value"]
    assert alfred["1990-02-02"] == "5.3" and alfred["1996-03-08"] == "5.4"
    result = {
        "source_files": len(manifest),
        "source_bytes": sum(m["source_bytes"] for m in manifest),
        "alfred_external_anchor": alfred,
        "sec_issuers_downloaded": len(sec),
        "records": len(records),
        "source_entries_checked": entries,
        "episodes": len(eps),
        "matched_alert_pairs": pairs,
        "incident_records": len(twins),
        "test_records_actually_queried": len(
            {r["id"] for e in eps for r in e["transfer"] + e["healthy"]}
        ),
        "sql_cases": len(sql),
        "sql_source_row_appearances_checked": sql_rows,
        "sql_development_issuers": sorted(
            {c["entity"] for c in sql if c["split"] == "development"}
        ),
        "sql_holdout_issuers": sorted({c["entity"] for c in sql if c["split"] == "holdout"}),
    }
    (ROOT / "results" / "audit.json").write_text(
        json.dumps(result, sort_keys=True, indent=2) + "\n"
    )
    return result


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2))
