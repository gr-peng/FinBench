"""Induce query-relative date observations from budgeted native calendar interventions."""

import argparse
import itertools
import random
from collections import Counter, defaultdict
from datetime import date
from functools import lru_cache

import quantlib_calendar_data as data
import quantlib_observer_transfer as transfer
from native_route_bench import OUT as RESULTS

FROZEN = RESULTS / "quantlib_induced_policies.json"
OUT = RESULTS / "quantlib_observer_induction.json"
PROTOCOL = data.ROOT / "probe_protocol.json"
BUDGETS = (0, 1, 2, 4, 8)
OFFSETS = (*range(-7, 8), -40, -30, -20, -15, -10, 10, 15, 20, 30, 40)
BASES = ("x", "y", "s", "m", "e", "x+x-y")
TERMS = tuple((base, shift) for base in BASES for shift in (0, -1, 1))
HYPOTHESES = (None, *itertools.combinations_with_replacement(range(len(TERMS)), 2))
MASK = (1 << len(HYPOTHESES)) - 1


def stratum(x, y, c):
    return (
        c
        + "/"
        + ("before" if y < x else "after" if y > x else "same")
        + "/"
        + ("first" if x <= transfer.boundaries(x)[1] else "second")
    )


@lru_cache(maxsize=10000)
def endpoints(x, y):
    s, m, e = transfer.boundaries(x)
    base = (x, y, s, m, e, 2 * x - y)
    return tuple(v + shift for v in base for shift in (0, -1, 1))


def program(index):
    pair = HYPOTHESES[index]
    if pair is None:
        return "[]"

    def term(i):
        base, shift = TERMS[i]
        return base + (f"{shift:+d}" if shift else "")

    return f"[({term(pair[0])}, {term(pair[1])})]"


def stage(ql, cal, x, mode):
    cal.resetAddedAndRemovedHolidays()
    if mode == "close_neighborhood":
        for n in range(x - 2, x + 3):
            cal.addHoliday(data.qdate(ql, n))
    elif mode == "open_weekends":
        for step in (-1, 1):
            n = x + step
            while date.fromordinal(n).weekday() < 5:
                n += step
            cal.removeHoliday(data.qdate(ql, n))


def training_pool(ql, cal):
    groups = defaultdict(list)
    n = 0
    for x in range(date(2021, 1, 1).toordinal(), date(2021, 7, 1).toordinal()):
        d = data.qdate(ql, x)
        for mode in ("regular", "close_neighborhood", "open_weekends"):
            stage(ql, cal, x, mode)
            for c in transfer.CONVENTIONS:
                y = data.ordinal(cal.adjust(d, getattr(ql, c)))
                groups[stratum(x, y, c)].append((x, y, c, mode))
                n += 1
    cal.resetAddedAndRemovedHolidays()
    return groups, n


def pool_masks(contexts):
    pool, cumulative = [], [0] * len(HYPOTHESES)
    for x, y, c, mode in contexts:
        vals = endpoints(x, y)
        intervals = [None] + [
            tuple(sorted((vals[a], vals[b]))) for a, b in HYPOTHESES[1:]
        ]
        for i, span in enumerate(intervals[1:], 1):
            cumulative[i] += span[1] - span[0] + 1
        candidates = sorted(
            {x + o for o in OFFSETS}
            | {k + o for k in transfer.boundaries(x) for o in (-1, 0, 1)}
        )
        for edit in candidates:
            mask = sum(
                1 << i
                for i, span in enumerate(intervals)
                if span and span[0] <= edit <= span[1]
            )
            pool.append((mask, (x, y, c, mode, edit)))

    def complexity(i):
        if i == 0:
            return (0, 0, 0)
        return (
            sum(
                1 + 2 * (TERMS[t][0] == "x+x-y") + int(TERMS[t][1] != 0)
                for t in set(HYPOTHESES[i])
            ),
            cumulative[i],
            i,
        )

    return pool, sorted(range(len(HYPOTHESES)), key=complexity)


def train_native(ql):
    cal = ql.WeekendsOnly()
    groups, cold_calls = training_pool(ql, cal)
    arm = {
        p: {str(b): {} for b in BUDGETS} for p in ("active", "fixed", "matched_fixed")
    }
    traces = {}
    measured = {}

    def oracle(case):
        if case not in measured:
            x, y, c, mode, edit = case
            stage(ql, cal, x, mode)
            data.toggle(cal, data.qdate(ql, edit))
            new = data.ordinal(cal.adjust(data.qdate(ql, x), getattr(ql, c)))
            measured[case] = new
        return measured[case]

    try:
        for key, contexts in sorted(groups.items()):
            pool, ranking = pool_masks(contexts)
            # Equal predictions on every candidate give the same possible native query split.
            unique = {}
            for mask, case in pool:
                unique.setdefault(mask, case)
            shuffle = list(pool)
            random.Random("calendar-control/" + key).shuffle(shuffle)
            paths = {}
            for name in ("active", "fixed"):
                left, path, trace = MASK, [], []
                for step in range(max(BUDGETS) + 1):
                    best = next((i for i in ranking if left & (1 << i)), None)
                    if best is None:
                        raise ValueError(
                            "No interval explains the acquired interventions"
                        )
                    path.append(
                        {
                            "rule": program(best),
                            "remaining": left.bit_count(),
                            "labels": len(trace),
                        }
                    )
                    if step == max(BUDGETS):
                        break
                    if name == "active":
                        n = left.bit_count()

                        def split(mask):
                            yes = (left & mask).bit_count()
                            return min(yes, n - yes)

                        mask = max(unique, key=split)
                        if split(mask) == 0:
                            path.extend([path[-1]] * (max(BUDGETS) - step))
                            break
                        case = unique[mask]
                    else:
                        mask, case = shuffle[step]
                    new = oracle(case)
                    changed = new != case[1]
                    left &= mask if changed else MASK ^ mask
                    trace.append(
                        {
                            "x": case[0],
                            "old": case[1],
                            "convention": case[2],
                            "starting_state": case[3],
                            "flipped": case[4],
                            "new": new,
                            "changed": changed,
                        }
                    )
                paths[name] = path
                traces.setdefault(key, {})[name] = trace
                for b in BUDGETS:
                    arm[name][str(b)][key] = path[b]
            for b in BUDGETS:
                arm["matched_fixed"][str(b)][key] = paths["fixed"][
                    paths["active"][b]["labels"]
                ]
    finally:
        cal.resetAddedAndRemovedHolidays()
    return {
        "arms": arm,
        "traces": traces,
        "strata": {k: len(v) for k, v in groups.items()},
        "old_native_query_calls": cold_calls,
        "unique_native_interventions_executed": len(measured),
    }


def freeze():
    base = data.load(transfer.FROZEN)["policies"]["interface"]["policy"]
    if base is None:
        raise ValueError("No frozen target observer to attach")
    result = data.native_worker("1.38", "induce")
    result.update(
        probe=base["probe"],
        fallback=base,
        protocol_sha256=data.sha(PROTOCOL.read_bytes()),
        original_sha256=data.sha(transfer.FROZEN.read_bytes()),
    )
    data.save(FROZEN, result)
    print(
        "Strata",
        len(result["strata"]),
        "old requests",
        result["old_native_query_calls"],
        "total unique post-intervention native calls",
        result["unique_native_interventions_executed"],
        flush=True,
    )


def score(panel, trained):
    methods = {
        f"{method}_{budget}": rules
        for method, group in trained["arms"].items()
        for budget, rules in group.items()
        if not (method != "active" and budget == "0")
    }
    totals = defaultdict(Counter)
    by_convention = defaultdict(lambda: defaultdict(Counter))
    failures = defaultdict(list)
    probe = trained["probe"]
    for transition, market, offset, old, new, queries in panel:
        delta = {
            i + offset
            for i, (a, b) in enumerate(zip(old[probe], new[probe], strict=True))
            if a != b
        }
        for x, c, y, z in queries:
            group = stratum(x, y, c)
            changed = y != z
            old_rule = trained["fallback"]["rules"][c]
            old_action = bool(delta.intersection(transfer.days_for(old_rule, x, y)))
            for name, rules in methods.items():
                selected = rules.get(group)
                rule = selected["rule"] if selected else old_rule
                days = transfer.days_for(rule, x, y)
                action = bool(delta.intersection(days))
                count = {
                    "n": 1,
                    "changed": changed,
                    "unsafe_reuse": changed and not action,
                    "unnecessary_refresh": action and not changed,
                    "correct": action == changed,
                    "receipt_observations": len(days),
                    "unseen_stratum": selected is None,
                    "gains": old_action != changed and action == changed,
                    "regressions": old_action == changed and action != changed,
                }
                totals[name].update(count)
                by_convention[c][name].update(count)
                if action != changed and len(failures[name]) < 3:
                    failures[name].append(
                        {
                            "transition": transition,
                            "market": market,
                            "x": x,
                            "old": y,
                            "new": z,
                            "convention": c,
                            "rule": rule,
                            "stratum": group,
                        }
                    )
    return {"methods": totals, "by_convention": by_convention, "examples": failures}


def run():
    trained = data.load(FROZEN)
    if trained["protocol_sha256"] != data.sha(PROTOCOL.read_bytes()) or trained[
        "original_sha256"
    ] != data.sha(transfer.FROZEN.read_bytes()):
        raise ValueError("Calibration program differs from its frozen parent")
    costs = {
        f"{m}_{b}": sum(v["labels"] for v in rules.values())
        for m, group in trained["arms"].items()
        for b, rules in group.items()
    }
    natural = score(transfer.releases(data.load(data.PANEL)), trained)
    controlled = score(transfer.changes(data.load(data.MUTATIONS)), trained)
    data.save(
        OUT,
        {
            "natural": natural,
            "controlled": controlled,
            "paid_native_interventions": costs,
            "training_sha256": data.sha(FROZEN.read_bytes()),
            "old_native_query_calls": trained["old_native_query_calls"],
        },
    )
    print(
        {
            n: {
                k: (costs[k], v["unsafe_reuse"], v["unnecessary_refresh"])
                for k, v in s["methods"].items()
                if k
                in (
                    "active_0",
                    "active_2",
                    "active_4",
                    "active_8",
                    "fixed_8",
                    "matched_fixed_8",
                )
            }
            for n, s in (("natural", natural), ("controlled", controlled))
        },
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", action="store_true")
    flags = parser.parse_args()
    freeze() if flags.freeze else run()
