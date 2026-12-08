"""Verify saved artifacts with a fresh harness and summarize matched outcomes."""

import collections
import csv
import json
import random
import statistics

from scope_bench import OUT, build, matched, reserve_ids
from scope_experiment import candidates, entropy, viable


def delta_interval(before, after):
    grouped = collections.defaultdict(list)
    for a, b in zip(before, after, strict=True):
        if (a["case"], a["family"]) != (b["case"], b["family"]):
            raise ValueError("Unmatched comparisons")
        grouped[a["family"]].append(b["exact"] - a["exact"])
    differences = [statistics.mean(d) for d in grouped.values()]
    rng = random.Random(6267)
    samples = sorted(
        statistics.mean(rng.choices(differences, k=len(differences))) for _ in range(4000)
    )
    return {
        "delta": statistics.mean(differences),
        "ci95": [samples[99], samples[3899]],
        "clusters": len(differences),
    }


def summarize(rows, worlds):
    counts = collections.Counter()
    for row in rows:
        case = worlds[row["case"]]
        rescore = case.score(row["artifact"])
        if any(row[k] != truth for k, truth in rescore.items()):
            raise ValueError("Saved artifact no longer reproduces")
        assert len(row["probes"]) <= row["budget"]
        assert all(p == case.replay(p["diagnostic"]) for p in row["probes"])
        menu = candidates(case.family.public())
        public = case.family.public()
        selected = set(row["artifact"]["clock_repairs"]) - {public["alert"]["adapter"]}
        remaining = viable(public, row["probes"])
        counts["identified"] += len(remaining) == 1
        counts["evidence_compatible"] += selected in remaining
        counts["failed_after_identification"] += len(remaining) == 1 and not rescore["exact"]
        for i, obs in enumerate(row["probes"]):
            counts["uninformative_at_selection"] += (
                entropy(menu[obs["diagnostic"]], viable(public, row["probes"][:i])) < 1e-10
            )
        for key in (
            "queries",
            "correct",
            "baseline_errors",
            "repaired",
            "baseline_correct",
            "regressed",
            "exact",
        ):
            counts[key] += rescore[key]
        counts["api_probes"] += len(row["probes"])
        counts["raw_inspections"] += len(row.get("raw_inspections", []))
        counts["backend_replays"] += sum(
            len(menu[p["diagnostic"]]["adapters"]) for p in row["probes"]
        )
        counts["model_calls"] += len(row["model_calls"])
        counts["parse_errors"] += len(row["parse_errors"])
        counts["verification_interventions"] += len(row.get("verification_interventions", []))
    return {
        "cases": len(rows),
        **{
            k: counts[k]
            for k in (
                "queries",
                "correct",
                "baseline_errors",
                "repaired",
                "baseline_correct",
                "regressed",
                "exact",
                "api_probes",
                "backend_replays",
                "model_calls",
                "parse_errors",
                "identified",
                "evidence_compatible",
                "failed_after_identification",
                "uninformative_at_selection",
                "verification_interventions",
                "raw_inspections",
            )
        },
    }


def run():
    dev = build("dev", 3)
    test = build("holdout", 10)
    for role, d in reserve_ids(dev).items():
        assert not d.intersection(reserve_ids(test)[role]), role
    world_index = {}
    out, comparisons, files = {}, {}, {}
    for path in sorted(OUT.glob("*-b[0-9].jsonl")):
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        split, size, _ = path.name.split("-", 2)
        key = (split, int(size))
        if key not in world_index:
            world_index[key] = {case.id: case for family in build(*key) for case in matched(family)}
        worlds = world_index[key]
        if set(worlds) != {r["case"] for r in rows} or len(worlds) != len(rows):
            raise ValueError(f"Incomplete cohort in {path.name}")
        files[path.stem] = rows
        out[path.stem] = summarize(rows, worlds)
    for budget in (1, 2):
        for a, b in [
            ("flash_active", "flash_compact"),
            ("flash_blind", "flash_information"),
            ("flash_information", "flash_compact"),
            ("flash_information", "flash_annotated"),
            ("single_only", "information_gain"),
        ]:
            left = f"holdout-10-{a}-b{budget}"
            right = f"holdout-10-{b}-b{budget}"
            if left in files and right in files:
                comparisons[f"{b}-minus-{a}/budget-{budget}"] = delta_interval(
                    files[left], files[right]
                )
    (OUT / "summary.json").write_text(
        json.dumps({"results": out, "paired": comparisons}, sort_keys=True, indent=2) + "\n"
    )
    with (OUT / "summary.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=["experiment", *next(iter(out.values()))])
        writer.writeheader()
        writer.writerows({"experiment": key, **row} for key, row in out.items())
    for exp, row in out.items():
        if exp.startswith("holdout") and ("flash_" in exp or "information_gain" in exp):
            print(
                exp,
                row["exact"],
                "/",
                row["cases"],
                "repairs",
                row["repaired"],
                "regressions",
                row["regressed"],
                "calls",
                row["api_probes"],
                "errors",
                row["parse_errors"],
            )


if __name__ == "__main__":
    run()
