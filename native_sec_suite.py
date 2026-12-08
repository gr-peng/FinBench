"""Build native two-clock tasks and quantify same-day benchmark blind spots."""

import collections
import datetime as dt
import json
import sqlite3

from native_sec_clocks import FOLDER

QUERY_ACCEPTED = "SELECT accepted_local_date <= :cutoff FROM filings WHERE accession = :accession"
QUERY_FILED = "SELECT filing_date <= :cutoff FROM filings WHERE accession = :accession"


def suite():
    records = [json.loads(line) for line in (FOLDER / "events.jsonl").read_text().splitlines()]
    result = []
    for r in records:
        different = r["accepted_local_date"] != r["filing_date"]
        first = min(r["accepted_local_date"], r["filing_date"])
        later = max(r["accepted_local_date"], r["filing_date"])
        boundaries = {
            "before": (dt.date.fromisoformat(first) - dt.timedelta(days=1)).isoformat(),
            "boundary": first,
            "after": later,
        }
        for point, cutoff in boundaries.items():
            for question, date in (
                ("accepted", r["accepted_local_date"]),
                ("filing_date", r["filing_date"]),
            ):
                result.append(
                    {
                        "issuer": r["firm"],
                        "form": r["form"],
                        "question": question,
                        "accession": r["accession"],
                        "point": point,
                        "cutoff": cutoff,
                        "event_dates_differ": different,
                        "eligible": int(date <= cutoff),
                    }
                )
    return records, result


def run():
    records, tasks = suite()
    counts = collections.Counter()
    fields = ("accession", "accepted_local_date", "filing_date")
    with sqlite3.connect(":memory:") as conn:
        conn.execute(
            "CREATE TABLE filings(accession TEXT PRIMARY KEY, accepted_local_date TEXT, filing_date TEXT)"
        )
        conn.executemany(
            "INSERT INTO filings VALUES(?,?,?)", [tuple(r[k] for k in fields) for r in records]
        )
        for task in tasks:
            outputs = {
                "acceptance_only": QUERY_ACCEPTED,
                "filing_date_only": QUERY_FILED,
                "follow_question": (
                    QUERY_ACCEPTED if task["question"] == "accepted" else QUERY_FILED
                ),
            }
            slice_name = (
                "date_boundary"
                if task["event_dates_differ"] and task["point"] == "boundary"
                else "agree"
            )
            for method, query in outputs.items():
                item = conn.execute(query, task).fetchone()
                counts[method, slice_name, "n"] += 1
                counts[method, slice_name, "ok"] += int(item == (task["eligible"],))
    result = {
        method: {
            group: {key: counts[method, group, key] for key in ("n", "ok")}
            for group in ("date_boundary", "agree")
        }
        for method in ("acceptance_only", "filing_date_only", "follow_question")
    }
    (FOLDER / "tasks.jsonl").write_text(
        "".join(json.dumps(r, sort_keys=True) + "\n" for r in tasks)
    )
    (FOLDER / "task_scores.json").write_text(json.dumps(result, sort_keys=True, indent=2) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    run()
