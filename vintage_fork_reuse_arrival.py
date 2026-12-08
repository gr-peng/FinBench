"""Replay whether public arrival shapes justify recalibrating a frozen reuse forecast."""

from collections import Counter
from dataclasses import replace
from decimal import Decimal
from fractions import Fraction
from random import Random
from statistics import mean

import vintage_fork_reuse_value_experiment as study
from vintage_paired_sources import Observation


OUTPUT = study.SUMMARY.with_name("vintage_fork_reuse_arrival_summary.json")
PREFIX_SIZES = (4, 12)
SHUFFLES = (29, 47)
PRIOR_WEIGHT = 2


def histogram(demand):
    output = Counter()
    for row in demand:
        output[row.notice, row.changed, row.channel] += row.count
    return output


def projected(original, prefix, future_count, weight):
    if not future_count:
        return ()
    mass = histogram(prefix)
    source = histogram(original)
    total = sum(source.values())
    for label, count in source.items():
        mass[label] += Fraction(weight * count, total)
    support = sum(mass.values())
    expected = {label: Fraction(count, support) * future_count for label, count in mass.items() if count}
    counts = {label: int(count) for label, count in expected.items()}
    leftover = future_count - sum(counts.values())
    priority = sorted(expected, key=lambda label: (counts[label] - expected[label], label))
    for label in priority[:leftover]:
        counts[label] += 1
    return tuple(study.value.PairDemand(*label, count) for label, count in sorted(counts.items()) if count)


def realized_pairs(cfg, case, layout, code, log):
    world = study.study.registered_world(case)
    threshold = Decimal(cfg["strict_revision_threshold_points"] if layout == "strict_revision"
                        else cfg["revision_threshold_points"])
    for i, row in enumerate(log):
        demand = study.value.PairDemand(**row["demand"])
        points = [Observation(Decimal(s), a) for s, a in zip(row["growth_points"], row["workbook_cells"], strict=True)]
        segment = (*row["releases"], row["period"], *points)
        visits, _ = study.client_pair(code, i, demand, segment, world, threshold)
        yield demand, visits


def score(partial, pairs, fees):
    total = Counter()
    for _, visits in pairs:
        summary, _ = study.policy.apply(visits, partial["patch"], fees["quote"], fees["stamp"])
        total.update(summary)
    if any(total[k] for k in ("wrong_scope", "stale", "wrong_bit", "harm_vs_fresh")):
        raise ValueError("Public-demand recalibration caused an unsafe deployment")
    return dict(cost=partial["cost"], gross=total["saved_vs_fresh"], net=total["saved_vs_fresh"] - partial["cost"],
                reuse=total["reuse"], wrong_bit=total["wrong_bit"])


def run():
    cfg = study.files.load(study.PROTOCOL)
    fit = study.files.load(study.FIT)
    raw = study.files.load(study.OUT)
    fees = cfg["fee"]
    tests = study.probe.catalog(fees["joint_probe"])
    belief = study.probe.Belief(tests)
    cached = {}
    detail = {}
    for key, archive_log in raw.items():
        name, layout, code, _ = key.split("/")
        case = cfg["cases"][name]
        original = tuple(study.value.PairDemand(*row) for row in cfg["public_profiles"][case["profile"]])
        realized = tuple(realized_pairs(cfg, case, layout, code, archive_log))
        world = study.study.registered_world(case)
        fixed = fit["acquisition"][name]["lookahead_value"]
        detail[key] = {}
        for seed in SHUFFLES:
            order = Random(f"{key}/{seed}").sample(realized, len(realized))
            for k in PREFIX_SIZES:
                prefix, tail = order[:k], order[k:]
                tail_size = len(tail)
                index = f"{seed}/{k}"
                detail[key][index] = {"immediate": score(fixed, order, fees)}
                # Only the public notice, request field differences and delivery channel from the completed prefix enter.
                preview = tuple(pair[0] for pair in prefix)
                revealed_later = tuple(replace(pair[0], count=1) for pair in tail)
                candidates = {
                    "wait_only": projected(original, (), tail_size, PRIOR_WEIGHT),
                    "learn_arrivals": projected(original, tuple(replace(d, count=1) for d in preview), tail_size, PRIOR_WEIGHT),
                    "know_all_shapes": projected(original, revealed_later, tail_size, 0),
                }
                for mode, demand in candidates.items():
                    cache_key = (name, demand)
                    if cache_key not in cached:
                        forecast = study.value.Forecast(belief, tests, demand, cfg["forecast_stable_fraction"], fees["quote"], fees["stamp"])
                        cap = cfg["partial_budget"]
                        cached[cache_key] = study.value.acquire(world, tests, belief, cap, forecast,
                                                               study.value.forecast_selector(forecast, 2), cap)
                    cut = cached[cache_key]
                    detail[key][index][mode] = score(cut, tail, fees) | dict(probes=[r["id"] for r in cut["trace"]],
                                                                          projected=[d.describes() for d in demand])
    stats = {}
    for layout in cfg["layouts"]:
        for k in PREFIX_SIZES:
            scores = [a for key, sub in detail.items() if key.split("/")[1] == layout
                      for index, a in sub.items() if index.endswith(f"/{k}")]
            stats[f"{layout}/{k}"] = {method: dict(mean_net=mean(x[method]["net"] for x in scores),
                                                   losses=sum(x[method]["net"] < 0 for x in scores),
                                                   replications=len(scores))
                                      for method in scores[0]}
    sources = {p.name: study.files.sha(p.read_bytes()) for p in (study.SEAL, study.OUT, study.FIT)}
    study.record(OUTPUT, dict(binding=sources, net_by_layout=stats, detail=detail))
    print(f"Replayed public-demand calibration on {len(detail)} archived deployments", flush=True)


if __name__ == "__main__":
    run()
