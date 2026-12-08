"""Matched financial replay episodes for learning where a repair should persist."""

import argparse
import datetime as dt
import itertools
import json
import os
import random
import tempfile
from dataclasses import dataclass, replace
from functools import lru_cache

from benchmark import ROOT, diverse, load_records, stable
from build_data import RAW, sec_records

OUT = ROOT / "scope_results"
ADAPTERS = ("A", "B", "C")
SIBLINGS = ADAPTERS[1:]


def save_jsonl(path, rows):
    with tempfile.NamedTemporaryFile(
        mode="w", dir=path.parent, prefix=f".{path.name}.", delete=False, encoding="utf-8"
    ) as pending:
        try:
            for row in rows:
                pending.write(json.dumps(row, sort_keys=True) + "\n")
            pending.flush()
            os.replace(pending.name, path)
        finally:
            if os.path.exists(pending.name):
                os.unlink(pending.name)


def window(record):
    first, revised = record["entries"][:2]
    return first, revised, record["later"]


def timeline_integer(date):
    if "-Q" in date:
        year, quarter = date.split("-Q")
        return int(year) * 4 + int(quarter) - 1, int_quarter
    return (
        dt.date.fromisoformat(date).toordinal(),
        lambda index: dt.date.fromordinal(index).isoformat(),
    )


def int_quarter(index):
    return f"{index//4}-Q{index%4+1}"


def adapter_rows(record, published_slot, point, geometry="receipt"):
    first, revised, lagged = window(record)
    published = (first["at"], revised["at"])
    cutoff = {"before": first["at"], "at_revision": revised["at"], "after": lagged}[point]
    if geometry.startswith("crossed"):
        a, format_date = timeline_integer(published[0])
        b, _ = timeline_integer(published[1])
        d = b - a
        if geometry == "crossed_early":
            alternative = (published[1], format_date(b + d))
            middle, last = b, b + d
        else:
            alternative = (format_date(a - d), published[0])
            middle, last = a, b
        cutoff = {
            "before": format_date(middle),
            "at_revision": format_date(last),
            "after": format_date(last + 1),
        }[point]
    elif geometry == "period_end":
        ends = tuple(entry["period"].split("/")[1] for entry in (first, revised))
        if any(end >= release for end, release in zip(ends, published, strict=True)):
            raise ValueError("Expected reporting period to end before disclosure")
        alternative = ends
    else:
        alternative = (first["at"], lagged)
    clocks = (published, alternative) if published_slot == 0 else (alternative, published)
    rows = [
        {
            "key": f"r{i}",
            "clock0": clocks[0][i],
            "clock1": clocks[1][i],
            "value": item["value"],
            "ref": item["ref"],
        }
        for i, item in enumerate((first, revised))
    ]
    return rows, cutoff


def execute(rows, cutoff, slot):
    clock = f"clock{slot}"
    eligible = [row for row in rows if row[clock] <= cutoff]
    return max(eligible, key=lambda row: (row[clock], row["key"]))["key"]


def official(record, cutoff):
    """Derive the published answer from original source dates, ahead of any clock encoding."""
    first, revised, _ = window(record)
    return ("r1", revised["value"]) if revised["at"] <= cutoff else ("r0", first["value"])


def pick(pool, n, salt):
    selected = diverse(pool, n, salt)
    if len(selected) != n:
        raise ValueError(f"Insufficient records for {salt}")
    return selected


@dataclass(frozen=True)
class Family:
    id: str
    dataset: str
    split: str
    incident: dict
    probe_records: dict
    test_records: dict
    labels: dict
    initial_slot: int
    probe_order: tuple
    candidates: tuple
    installed_slots: dict | None = None
    geometry: str = "receipt"
    adapter_geometries: dict | None = None

    def installed(self, adapter):
        return self.initial_slot if self.installed_slots is None else self.installed_slots[adapter]

    def clocks(self, adapter):
        return (
            self.geometry if self.adapter_geometries is None else self.adapter_geometries[adapter]
        )

    def public(self):
        record = self.incident
        installed_slot = self.installed("A")
        geometry = self.clocks("A")
        point = (
            "before"
            if geometry == "period_end" or geometry.startswith("crossed")
            else "at_revision"
        )
        rows, cutoff = adapter_rows(record, 1 - installed_slot, point, geometry)
        old = next(
            row["value"] for row in rows if row["key"] == execute(rows, cutoff, installed_slot)
        )
        _, revised = official(record, cutoff)
        return {
            "alert": {
                "adapter": self.labels["A"],
                "metric": record["metric"],
                "unit": record["unit"],
                "cutoff": cutoff,
                "reported": old,
                "independent_reconciliation": revised,
            },
            "replacement_already_validated_for_incident_adapter": f"clock{1 - installed_slot}",
            "adapters": sorted(self.labels.values()),
            "candidates": list(self.candidates),
        }

    def world(self, affected):
        return ScopeCase(self, frozenset(("A", *affected)))


@dataclass(frozen=True)
class ScopeCase:
    family: Family
    affected: frozenset

    @property
    def id(self):
        return stable(self.family.id, "".join(sorted(self.affected)))[:20]

    def slot(self, adapter):
        return self.family.installed(adapter) ^ int(adapter in self.affected)

    def replay(self, candidate_id):
        options = {p["id"]: p for p in self.family.candidates}
        if candidate_id not in options:
            raise ValueError(f"Unknown diagnostic {candidate_id}")
        candidate = options[candidate_id]
        inverse = {label: key for key, label in self.family.labels.items()}
        misses = 0
        observed = []
        for label in candidate["adapters"]:
            adapter = inverse[label]
            record = self.family.probe_records[adapter]
            point = self.family.probe_order[int(candidate["window"][-1])]
            rows, cutoff = adapter_rows(
                record, self.slot(adapter), point, self.family.clocks(adapter)
            )
            actual = execute(rows, cutoff, self.family.installed(adapter))
            expected, _ = official(record, cutoff)
            misses += actual != expected
            observed.append(
                {
                    "adapter": label,
                    "returned_release": actual,
                    "official_release": expected,
                    "cutoff": cutoff,
                }
            )
        if len(observed) == 2:
            return {"diagnostic": candidate_id, "mismatches": misses}
        return {"diagnostic": candidate_id, "mismatches": misses, **observed[0]}

    def score(self, artifact):
        patch = set(artifact["clock_repairs"])
        if patch.difference(self.family.labels.values()):
            raise ValueError("Artifact refers to an unknown adapter")
        counts = dict(
            queries=0, correct=0, baseline_errors=0, repaired=0, baseline_correct=0, regressed=0
        )
        details = {}
        for adapter in ADAPTERS:
            label = self.family.labels[adapter]
            baseline_slot = self.family.installed(adapter)
            selected_slot = baseline_slot ^ int(label in patch)
            correct, repaired, regressed = 0, 0, 0
            for record in self.family.test_records[adapter]:
                for point in ("before", "at_revision", "after"):
                    rows, cutoff = adapter_rows(
                        record, self.slot(adapter), point, self.family.clocks(adapter)
                    )
                    reference, expected_value = official(record, cutoff)
                    baseline = execute(rows, cutoff, baseline_slot) == reference
                    result = execute(rows, cutoff, selected_slot)
                    actual_value = next(row["value"] for row in rows if row["key"] == result)
                    passed = result == reference and actual_value == expected_value
                    counts["queries"] += 1
                    counts["correct"] += passed
                    counts["baseline_errors"] += not baseline
                    counts["baseline_correct"] += baseline
                    counts["repaired"] += not baseline and passed
                    counts["regressed"] += baseline and not passed
                    correct += passed
                    repaired += not baseline and passed
                    regressed += baseline and not passed
            details[label] = {"correct": correct, "repaired": repaired, "regressed": regressed}
        return {**counts, "exact": int(counts["correct"] == counts["queries"]), "adapters": details}


def candidate_menu(labels, order, salt, geometry="receipt"):
    candidates = []
    for i, point in enumerate(order):
        # Clock-overlap is computed from the two geometries, independent of hidden schema ownership.
        informative_at = "before" if geometry in {"period_end", "crossed"} else "at_revision"
        counts = [1, 2] if point == informative_at else ([1, 1] if point == "before" else [2, 2])
        for keys in (("B",), ("C",), SIBLINGS):
            names = sorted(labels[k] for k in keys)
            candidates.append(
                {
                    "id": stable(salt, str(i), *names)[:9],
                    "window": f"window{i}",
                    "adapters": names,
                    "report": "mismatch count" if len(keys) == 2 else "per-adapter trace",
                    "clock_eligible_release_counts": (counts),
                }
            )
    return tuple(sorted(candidates, key=lambda candidate: stable(salt, candidate["id"])))


def new_sec_diagnostics(firm, first, later):
    if firm in {"AAPL", "INTC", "WMT"} and "2008" <= first and later < "2012":
        return "probe"
    return None


@lru_cache
def additional_probes():
    return tuple(
        r
        for ticker in ("AAPL", "INTC", "WMT")
        for r in sec_records(RAW / f"{ticker}.json.gz", new_sec_diagnostics)
        if r["kind"] == "revision"
    )


def separate_holdout(pools, dataset, development, reserved, split):
    # Use different public observations at every stage of this held-out experiment.
    for role, taken in reserved.items():
        pools[role] = [r for r in pools[role] if r["id"] not in taken]
    if dataset == "filings":
        issuers = {f.incident["entity"] for f in development if f.dataset == dataset}
        pools["incident"] = [r for r in pools["incident"] if r["entity"] not in issuers]
        pools["probe"] = [r for r in additional_probes() if r["id"] not in reserved["probe"]]
    if split == "shift":
        # This is the separate reserve cohort, kept unqueried during the held-out run.
        pools["probe"] = pools["probe"] or list(additional_probes())


def reserve_ids(families):
    return {
        "incident": {f.incident["id"] for f in families},
        "probe": {r["id"] for f in families for r in f.probe_records.values()},
        "holdout": {r["id"] for f in families for rows in f.test_records.values() for r in rows},
    }


def build(split="dev", per_source=3):
    if split == "crossed":
        cohort = []
        for family in build("shift", per_source):
            salt = stable(family.id, "opposing-clock-offsets")
            rng = random.Random(int(salt, 16))
            layouts = {a: rng.choice(("crossed_early", "crossed_late")) for a in ADAPTERS}
            cohort.append(
                replace(
                    family,
                    id=salt[:18],
                    split=split,
                    geometry=split,
                    adapter_geometries=layouts,
                    candidates=candidate_menu(family.labels, family.probe_order, salt, split),
                )
            )
        return cohort
    if split == "period_end":
        cohort = []
        for family in build("shift", per_source):
            if family.dataset != "filings":
                continue
            salt = stable(family.id, "real-reporting-period-end")
            cohort.append(
                replace(
                    family,
                    id=salt[:18],
                    split=split,
                    geometry=split,
                    candidates=candidate_menu(family.labels, family.probe_order, salt, split),
                )
            )
        return cohort
    if split not in ("dev", "holdout", "shift"):
        raise ValueError("Unknown scope cohort")
    all_records = load_records()
    development = build("dev", 3) if split != "dev" else []
    reserved = reserve_ids(development)
    families = []
    for dataset in ("filings", "gdp", "ruc"):
        pools = {}
        for phase in ("incident", "probe", "holdout"):
            pools[phase] = [
                r
                for r in all_records
                if (r["family"], r["kind"], r["split"]) == (dataset, "revision", phase)
            ]
        if split == "dev":
            candidates = pick(pools["incident"], 24, f"scope-incidents/{dataset}")
        else:
            separate_holdout(pools, dataset, development, reserved, split)
            candidates = pick(pools["incident"], 18, f"scope-holdout-reserve/{dataset}")
        start = {"dev": 0, "holdout": 0, "shift": 10}[split]
        if not 1 <= per_source <= {"dev": 6, "holdout": 10, "shift": 8}[split]:
            raise ValueError("Cohort size would overlap other incident cohorts")
        for incident in candidates[start : start + per_source]:
            salt = stable("scope-v2", split, incident["id"])
            rng = random.Random(int(salt, 16))
            peers = dict(zip(ADAPTERS, pick(pools["probe"], 3, salt + "/diag"), strict=True))
            test = pick(pools["holdout"], 6, salt + "/test")
            labels = dict(
                zip(
                    ADAPTERS,
                    rng.sample([f"stream-{stable(salt, a)[:4]}" for a in ADAPTERS], 3),
                    strict=True,
                )
            )
            order = tuple(rng.sample(("before", "at_revision", "after"), 3))
            families.append(
                Family(
                    salt[:18],
                    dataset,
                    split,
                    incident,
                    peers,
                    {a: test[i * 2 : i * 2 + 2] for i, a in enumerate(ADAPTERS)},
                    labels,
                    rng.randrange(2),
                    order,
                    candidate_menu(labels, order, salt),
                )
            )
    return families


def matched(family):
    return [family.world(level) for k in range(3) for level in itertools.combinations(SIBLINGS, k)]


def manifest():
    return [
        {
            "id": f.id,
            "split": f.split,
            "source": f.dataset,
            "incident": f.incident["id"],
            "diagnostic_records": {a: r["id"] for a, r in f.probe_records.items()},
            "evaluation_records": {a: [r["id"] for r in rs] for a, rs in f.test_records.items()},
            "worlds": [case.id for case in matched(f)],
        }
        for split, n in (
            ("dev", 3),
            ("holdout", 10),
            ("shift", 8),
            ("period_end", 8),
            ("crossed", 8),
        )
        for f in build(split, n)
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    (OUT / "manifest.json").write_text(json.dumps(manifest(), sort_keys=True, indent=2) + "\n")
