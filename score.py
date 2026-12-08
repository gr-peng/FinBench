"""Reload only persisted artifacts, score each query, and aggregate matched outcomes."""

import argparse
import collections
import csv
import gzip
import json
import random
import statistics

from benchmark import ROOT, episodes, load_records, score

RESULTS = ROOT / "results"


def metric(rows):
    n = len(rows)
    return {
        "n": n,
        "ok": sum(r["ok"] for r in rows),
        "value_ok": sum(r["value_ok"] for r in rows),
        "was_wrong": sum(not r["seed_ok"] for r in rows),
        "repaired": sum(not r["seed_ok"] and r["ok"] for r in rows),
        "was_right": sum(r["seed_ok"] for r in rows),
        "damaged": sum(r["seed_ok"] and not r["ok"] for r in rows),
    }


def bootstrap(differences):
    rng = random.Random(613)
    values = sorted(
        statistics.mean(rng.choices(differences, k=len(differences))) for _ in range(2000)
    )
    return [values[49], values[1949]]


def main(n=8):
    cases = {e["id"]: e for e in episodes(load_records(), n)}
    frozen = {"rules": {}, "facts": {}, "unversioned_memory": False}
    originals = {k: score(ep, frozen) for k, ep in cases.items()}
    all_rows, summaries, episode_scores = [], {}, {}
    for file in sorted(RESULTS.glob("artifacts_*.jsonl")):
        outputs = [json.loads(line) for line in file.read_text().splitlines()]
        name = file.stem.removeprefix("artifacts_")
        if len(outputs) != len(cases) or {o["episode"] for o in outputs} != set(cases):
            raise ValueError(f"Incomplete or mismatched cohort: {file.name}")
        start = len(all_rows)
        episode_scores[name] = {}
        for out in outputs:
            ep = cases[out["episode"]]
            rows = score(ep, out["artifact"])
            for r, old in zip(rows, originals[ep["id"]], strict=True):
                r.update(
                    policy=name,
                    episode=ep["id"],
                    incident=ep["rec"]["id"],
                    arm=ep["arm"],
                    family=ep["rec"]["family"],
                    seed_ok=old["ok"],
                )
            all_rows.extend(rows)
            episode_scores[name][ep["id"]] = statistics.mean(r["ok"] for r in rows)
        subset = all_rows[start:]
        counts = {}
        for field in ("group", "arm", "family"):
            counts[field] = {
                k: metric([r for r in subset if r[field] == k])
                for k in sorted({r[field] for r in subset})
            }
        summaries[name] = {
            "episodes": len(outputs),
            "invalid": sum(x["error"] is not None for x in outputs),
            "probe_reads": sum(len(x["reads"]) for x in outputs),
            "overall": metric(subset),
            **counts,
        }
    report = {"per_family": n, "policies": summaries}
    for prefix in ("", "gpt-4o_"):
        probe, blind = prefix + "model_probe", prefix + "model_blind"
        if probe not in summaries or blind not in summaries:
            continue
        clusters = collections.defaultdict(list)
        for eid, ep in cases.items():
            clusters[ep["rec"]["id"]].append(
                episode_scores[probe][eid] - episode_scores[blind][eid]
            )
        differences = [statistics.mean(v) for v in clusters.values()]
        report[prefix + "probe_minus_blind"] = {
            "clusters": len(clusters),
            "cluster_macro_delta": statistics.mean(differences),
            "cluster_bootstrap_95": bootstrap(differences),
        }
    (RESULTS / "scores.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    with (RESULTS / "scores.csv").open("w") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "policy",
                "subset",
                "n",
                "ok",
                "value_ok",
                "was_wrong",
                "repaired",
                "was_right",
                "damaged",
            ],
        )
        writer.writeheader()
        for name, stats in summaries.items():
            writer.writerow({"policy": name, "subset": "all", **stats["overall"]})
            for field in ("group", "arm", "family"):
                for k, v in stats[field].items():
                    writer.writerow({"policy": name, "subset": f"{field}/{k}", **v})
    data = "".join(json.dumps(r, sort_keys=True) + "\n" for r in all_rows).encode()
    (RESULTS / "scored_queries.jsonl.gz").write_bytes(gzip.compress(data, mtime=0))
    for k, v in summaries.items():
        print(k, v["overall"], "invalid", v["invalid"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--per-family", type=int, default=8)
    main(p.parse_args().per_family)
