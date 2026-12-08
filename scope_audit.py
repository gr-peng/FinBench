"""Trace every scope-holdout observation to the audited primary-source files."""

import gzip
import itertools
import json
from collections import defaultdict
from decimal import Decimal

from benchmark import load_records
from build_data import RAW
from scope_bench import OUT, build, matched, reserve_ids


def audit():
    legacy = {r["id"] for r in load_records()}
    families = {
        "dev": build("dev", 3),
        "holdout": build("holdout", 10),
        "stream": build("shift", 8),
    }
    seen_by_cohort = {}
    from_scope = defaultdict(set)
    for split, cohort in families.items():
        seen_by_cohort[split] = {k: len(v) for k, v in reserve_ids(cohort).items()}
        for family in cohort:
            for record in itertools.chain(
                [family.incident], family.probe_records.values(), *family.test_records.values()
            ):
                if record["id"] not in legacy:
                    for entry in record["entries"]:
                        from_scope[record["entity"]].add(
                            (
                                record["metric"],
                                entry["period"],
                                entry["at"],
                                entry["ref"],
                                Decimal(entry["value"]),
                            )
                        )
            worlds = matched(family)
            assert len({json.dumps(c.family.public(), sort_keys=True) for c in worlds}) == 1
            assert len({tuple(sorted(c.affected)) for c in worlds}) == 4
    for firm, needed in from_scope.items():
        with gzip.open(RAW / f"{firm}.json.gz", "rt") as handle:
            facts = json.load(handle)["facts"]["us-gaap"]
        observed = set()
        for tag in {row[0] for row in needed}:
            for fact in facts[tag]["units"]["USD"]:
                if "start" in fact:
                    observed.add(
                        (
                            tag,
                            fact["start"] + "/" + fact["end"],
                            fact["filed"],
                            fact["accn"],
                            Decimal(str(fact["val"])),
                        )
                    )
        if not needed.issubset(observed):
            raise ValueError(f"Unmatched normalized SEC data for {firm}")
    intersections = {}
    for left, right in itertools.combinations(families, 2):
        a, b = reserve_ids(families[left]), reserve_ids(families[right])
        intersections[f"{left}/{right}"] = {k: len(a[k] & b[k]) for k in a}
    assert all(n == 0 for n in intersections["dev/holdout"].values())
    assert all(n == 0 for n in intersections["dev/stream"].values())
    assert intersections["holdout/stream"]["incident"] == 0
    report = {
        "unique_records_by_cohort": seen_by_cohort,
        "intersections": intersections,
        "new_scope_sec_entries_verified": sum(len(v) for v in from_scope.values()),
    }
    (OUT / "audit.json").write_text(json.dumps(report, sort_keys=True, indent=2) + "\n")
    return report


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2, sort_keys=True))
