"""Compare precommitted and feedback-dependent native experiments at identical per-stratum cost."""

import argparse
import json
import random
from collections import defaultdict

import quantlib_calendar_data as data
import quantlib_observer_induction as induction
import quantlib_observer_transfer as transfer
from native_route_bench import OUT as RESULTS

FROZEN = RESULTS / "quantlib_design_policies.json"
OUT = RESULTS / "quantlib_observer_design.json"
PROTOCOL = data.ROOT / "design_protocol.json"
SEEDS = range(16)


def batch_plan(pool, budget):
    if not 0 <= budget <= len(pool):
        raise ValueError("Design budget exceeds the available query pool")
    unique = {}
    for mask, case in pool:
        unique.setdefault(mask, case)
    blocks = [induction.MASK]
    selected = []
    for _ in range(budget):

        def separates(mask):
            total = 0
            for block in blocks:
                yes = (block & mask).bit_count()
                total += yes * (block.bit_count() - yes)
            return total

        best = max(unique, key=separates) if unique else None
        if best is None or separates(best) == 0:
            used = {case for _, case in selected}
            remaining = [p for p in pool if p[1] not in used]
            selected.extend(remaining[: budget - len(selected)])
            break
        selected.append((best, unique.pop(best)))
        blocks = [
            part for block in blocks for part in (block & best, block & ~best) if part
        ]
    return selected


def fit_schedules(ql):
    active = data.load(induction.FROZEN)
    budget = {k: v["labels"] for k, v in active["arms"]["active"]["8"].items()}
    cal = ql.WeekendsOnly()
    groups, cold_calls = induction.training_pool(ql, cal)
    rankings, schedules = {}, defaultdict(dict)
    for key, contexts in sorted(groups.items()):
        pool, rankings[key] = induction.pool_masks(contexts)
        schedules["fixed_pair_coverage"][key] = batch_plan(pool, budget[key])
        for seed in SEEDS:
            order = random.Random(f"observer-design/{seed}/{key}")
            schedules[f"random_{seed:02d}"][key] = order.sample(pool, budget[key])
    fingerprint = data.sha(
        json.dumps(schedules, sort_keys=True, separators=(",", ":")).encode()
    )
    measured, arms = {}, {}
    try:
        for method, groups in schedules.items():
            rules = {}
            for key, queries in groups.items():
                left = induction.MASK
                for mask, case in queries:
                    x, y, convention, mode, edit = case
                    if case not in measured:
                        induction.stage(ql, cal, x, mode)
                        data.toggle(cal, data.qdate(ql, edit))
                        measured[case] = data.ordinal(
                            cal.adjust(data.qdate(ql, x), getattr(ql, convention))
                        )
                    left &= mask if measured[case] != y else induction.MASK ^ mask
                best = next(i for i in rankings[key] if left & (1 << i))
                rules[key] = {
                    "rule": induction.program(best),
                    "labels": len(queries),
                    "remaining": left.bit_count(),
                }
            arms[method] = {"8": rules}
    finally:
        cal.resetAddedAndRemovedHolidays()
    return {
        "arms": arms,
        "schedule_sha256": fingerprint,
        "scheduled_labels_per_method": sum(budget.values()),
        "old_native_query_calls": cold_calls,
        "unique_interventions_across_designs": len(measured),
        "probe": active["probe"],
        "fallback": active["fallback"],
    }


def freeze():
    trained = data.native_worker("1.38", "design")
    trained.update(
        protocol_sha256=data.sha(PROTOCOL.read_bytes()),
        parent_sha256=data.sha(induction.FROZEN.read_bytes()),
    )
    data.save(FROZEN, trained)


def run():
    trained = data.load(FROZEN)
    if trained["protocol_sha256"] != data.sha(PROTOCOL.read_bytes()) or trained[
        "parent_sha256"
    ] != data.sha(induction.FROZEN.read_bytes()):
        raise ValueError("Fixed-design inputs differ from their calibration archive")
    panel = induction.score(transfer.releases(data.load(data.PANEL)), trained)
    flips = induction.score(transfer.changes(data.load(data.MUTATIONS)), trained)
    data.save(
        OUT,
        {
            "natural": panel,
            "controlled": flips,
            "policy_sha256": data.sha(FROZEN.read_bytes()),
            "scheduled_labels_per_method": trained["scheduled_labels_per_method"],
        },
    )
    for results in (panel, flips):
        print(
            {
                m: (v["unsafe_reuse"], v["unnecessary_refresh"])
                for m, v in results["methods"].items()
            },
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", action="store_true")
    flags = parser.parse_args()
    freeze() if flags.freeze else run()
