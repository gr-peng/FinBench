"""Evaluate online financial evidence actions under shared caches, tariffs and unknown horizons."""

import argparse
from collections import Counter, defaultdict

import vintage_notice_bench as notice
import vintage_probe_writer as writers
import vintage_stream_data as workload
import vintage_stream_engine as runtime

OUT = writers.OUT / "vintage_stream_evaluation.json.gz"
SUMMARY = writers.OUT / "vintage_stream_summary.json"
SEAL = writers.OUT / "vintage_stream_sha256.json"
MENUS = {
    "main": runtime.Tariffs(snapshot=64, block=1, index=8),
    "snapshot_csv": runtime.Tariffs(snapshot=4, block=1, index=8),
    "snapshot_cheap": runtime.Tariffs(snapshot=16, block=1, index=8),
    "snapshot_expensive": runtime.Tariffs(snapshot=160, block=1, index=8),
    "regional_standard": runtime.Tariffs(snapshot=64, block=4, index=32),
    "regional_expensive": runtime.Tariffs(snapshot=64, block=8, index=64),
}
FIXED = ("shared_points", "shared_hybrid", "snapshot", "regional", "index_upfront", "index_on_demand")
WRAPPERS = {"point_break_even": "shared_points", "hybrid_break_even": "shared_hybrid", "regional_break_even": "regional"}


def play_stream(source, earlier, requests, prices, strategy):
    actor = runtime.Stream(source, earlier, prices, strategy)
    points = set()
    timelines = {}
    for i, req in enumerate(requests, 1):
        actor.run(req)
        points.update(req.keys)
        if i in workload.PREFIXES or i == len(requests):
            timelines[str(i)] = dict(actor.metrics, cost=actor.cost, raw_cached=len(actor.raw),
                                     distinct_paid_points=len(actor.read_keys), distinct_eligible_keys=len(points),
                                     queries_cached=len(actor.answers))
    if actor.metrics["wrong"] or actor.metrics["unsupported"]:
        raise ValueError("Stream used an uncertified answer")
    return timelines


def certify_wrappers(replays, prices):
    for wrapper, base in WRAPPERS.items():
        for n, row in replays[wrapper].items():
            rent = replays[base][n]["cost"]
            if row["cost"] > 2 * min(rent, prices.snapshot):
                raise ValueError("Threshold wrapper violated the causal two-action bound")
            if rent < prices.snapshot and row != replays[base][n]:
                raise ValueError("Threshold wrapper changed the rent strategy before crossing the price")


def compare(replays):
    out = {}
    for n in replays["snapshot"]:
        oracle = min(replays[tag][n]["cost"] for tag in FIXED)
        best = [tag for tag in FIXED if replays[tag][n]["cost"] == oracle]
        out[n] = dict(fixed_lookahead_cost=oracle, fixed_winners=best)
    return out


def freeze():
    record = {}
    for key, old, new, candidates in workload.editions():
        data = runtime.Source(old, new)
        for family in workload.FAMILIES:
            for seed in workload.SEEDS:
                requests, audit = workload.schedule(candidates, family, seed)
                earlier = workload.earlier_reads(old, audit)
                sets = {}
                for tariff, prices in MENUS.items():
                    replays = {method: play_stream(data, earlier, requests, prices, flags)
                               for method, flags in runtime.STRATEGIES.items()}
                    certify_wrappers(replays, prices)
                    sets[tariff] = dict(policies=replays, hindsight=compare(replays))
                count_distinct = len({q.result_key for q in requests})
                start = dict(source_cells=len(new), old_available=len(old), prior_cells=len(earlier.raw),
                             prior_audit_cost=earlier.cost, prior_paid_points=earlier.points,
                             prior_full_answers=earlier.full_answers, prior_certificates=len(earlier.receipts),
                             length=len(requests), distinct_queries=count_distinct)
                record[f"{key}/{family}/{seed}"] = dict(workload=start, tariffs=sets)
    return record


def summary(records):
    totals = defaultdict(Counter)
    wins = defaultdict(Counter)
    crosses = defaultdict(Counter)
    sizes = defaultdict(list)
    for label, entry in records.items():
        family = label.split("/")[-2]
        for tariff, step in entry["tariffs"].items():
            for n, rating in step["hindsight"].items():
                key = f"{family}/{tariff}/{n}"
                sizes[key].append(entry["workload"]["prior_cells"])
                totals[key]["traces"] += 1
                totals[key]["fixed_lookahead_cost"] += rating["fixed_lookahead_cost"]
                for method, scores in step["policies"].items():
                    row = scores[n]
                    totals[key][method] += row["cost"]
                    totals[key][method + "/points"] += row.get("point", 0)
                    totals[key][method + "/regions"] += row.get("region", 0)
                    totals[key][method + "/indices"] += row.get("index", 0)
                    totals[key][method + "/snapshots"] += row.get("snapshot", 0)
                    totals[key][method + "/answer_hits"] += row.get("answer_hits", 0)
                    totals[key][method + "/prior_stops"] += row.get("prior_answer_stops", 0)
                    for action in rating["fixed_winners"]:
                        if action == method:
                            wins[key][action] += 1
                for left, right in (("regional", "shared_hybrid"), ("regional", "regional_request_only"),
                                    ("regional", "regional_no_old_answer"), ("snapshot", "shared_hybrid"),
                                    ("index_upfront", "regional")):
                    a, b = (step["policies"][method][n]["cost"] for method in (left, right))
                    direction = "less" if a < b else "more" if a > b else "same"
                    crosses[key][f"{left}/{right}/{direction}"] += 1
    return dict(totals=totals, fixed_wins=wins, paired_comparisons=crosses, prior_raw_sizes=sizes)


def run():
    panels = freeze()
    writers.files.save(OUT, dict(streams=panels, fees={k: v.__dict__ for k, v in MENUS.items()}, point_fee=workload.POINT))
    writers.files.save(SUMMARY, summary(panels))
    return len(panels)


def signatures():
    paths = [OUT, SUMMARY, workload.PROTOCOL, notice.SEAL,
             *(writers.ROOT / x for x in ("vintage_stream_engine.py", "vintage_stream_data.py", "vintage_stream_experiment.py"))]
    return {str(p.relative_to(writers.ROOT)): writers.files.sha(p.read_bytes()) for p in paths}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    opts = parser.parse_args()
    n = run()
    digests = signatures()
    if opts.record:
        if SEAL.exists():
            raise ValueError("Stream experiment reference already exists")
        writers.files.save(SEAL, digests)
    elif SEAL.exists() and digests != writers.files.load(SEAL):
        raise ValueError("Stream workload replay differs")
    print(f"Replayed {n} registered workload walks at six tariffs and checked snapshot thresholds")
