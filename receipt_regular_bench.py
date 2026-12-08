"""Compile verified financial monitors into exact maintenance policies for old count records."""

from collections import Counter, defaultdict
from functools import lru_cache
from itertools import product

import quantlib_calendar_data as files
import receipt_legacy_data as data
import receipt_legacy_scaling as scaling
import receipt_order_graph as graph
import receipt_regular_specs as spec

OUT = spec.FROZEN.parent / "receipt_regular_benchmark.json"
METHODS = ("initial", "blind", "verified", "control")


@lru_cache(maxsize=65536)
def move(machine, states, column):
    return tuple(machine.moves[s][(column >> j) & 1] for j, s in enumerate(states))


def feasible(machine, n, count, paid, edits):
    times = sorted(paid)
    cap = (1 << (count + 1)) - 1
    frontier = {(machine.start,) * (len(times) + 1): 1}
    peak = 1
    for options in scaling.history_columns(n, paid, edits):
        following = {}
        for states, counts in frontier.items():
            for col in options:
                newcounts = (counts << (col & 1)) & cap
                if not newcounts:
                    continue
                dest = move(machine, states, col)
                following[dest] = following.get(dest, 0) | newcounts
        frontier = following
        peak = max(peak, len(frontier))
    outcomes = {
        s[-1] in machine.accepting
        for s, counts in frontier.items()
        if (counts >> count) & 1
        and all((s[i] in machine.accepting) == paid[t] for i, t in enumerate(times))
    }
    if not outcomes:
        raise ValueError("No historical sign table matches the public observations")
    return outcomes, peak


def native(task, ep, predicate=spec.truth):
    return [predicate(task, tuple(int(x > ep.threshold) for x in v)) for v in ep.rows]


def receiver(machine, ep, view, labels, check=False):
    n = len(ep.rows[0])
    count = ep.mask(ep.rows[0]).bit_count()
    last = labels[0]
    paid = {0: last}
    edits = []
    queries = []
    stats = Counter()
    for t, (touch, old, new, _) in enumerate(ep.changes(), 1):
        cross = old ^ new
        if view == "crossings_only":
            touch = cross
            old &= touch
            new &= touch
        edits.append((touch, old, new))
        if not check and not cross:
            outcomes = {last}
        else:
            outcomes, peak = feasible(machine, n, count, paid, edits)
            stats["max_frontier"] = max(stats["max_frontier"], peak)
        if labels[t] not in outcomes:
            raise ValueError("Submitted equivalent monitor excluded a real update")
        if len(outcomes) > 1:
            paid[t] = labels[t]
            queries.append(t)
            last = labels[t]
        else:
            last = next(iter(outcomes))
        stats.update(
            queries=1,
            lookup=len(outcomes) > 1,
            direct=len(outcomes) == 1,
            on_crossing_lookups=bool(cross),
            hold_seed_wrong=labels[0] != labels[t],
            flag_flips=labels[t - 1] != labels[t],
        )
    return queries, stats


def audit():
    checked = Counter()
    for task in spec.TASKS:
        machine = spec.reference(task)
        for n in range(11):
            for w in product((0, 1), repeat=n):
                if machine.flag(w) != spec.truth(task, w):
                    raise ValueError(
                        "Reference monitor differs from independent definition"
                    )
                checked["single_table_labels"] += 1
        tables = [graph.bits(x, 3) for x in range(8)]
        for seq in product(tables, repeat=3):
            ep = data.Episode("audit", "all", 0, seq)
            labels = native(task, ep)
            scheduled, _ = receiver(
                machine, ep, "all_numeric_edits", labels, check=True
            )
            old_count = sum(seq[0])
            possible = {
                x
                for x in range(8)
                if x.bit_count() == old_count
                and spec.truth(task, graph.bits(x, 3)) == labels[0]
            }
            direct = []
            for t, (touched, old, new, _) in enumerate(ep.changes(), 1):
                possible = {
                    (x & ~touched) | new for x in possible if (x & touched) == old
                }
                if len({spec.truth(task, graph.bits(x, 3)) for x in possible}) > 1:
                    direct.append(t)
                    possible = {
                        x
                        for x in possible
                        if spec.truth(task, graph.bits(x, 3)) == labels[t]
                    }
            if scheduled != direct:
                raise ValueError(
                    "Generic migration disagrees with independent enumeration"
                )
            checked["two_update_episodes"] += 1
    return checked


def run():
    archive = files.load(spec.FROZEN)
    if archive["protocol_sha256"] != files.sha(spec.PROTOCOL.read_bytes()):
        raise ValueError("Monitor protocol changed")
    frozen = archive["programs"]
    audited = audit()
    grouped = defaultdict(lambda: defaultdict(list))
    errors = {}
    for label, row in frozen.items():
        task = label.split("/")[0]
        for method in METHODS:
            key = f"{label}/{method}"
            try:
                machine = spec.parse(row[method]["source"])
            except ValueError as e:
                errors[key] = str(e)
                continue
            grouped[task][machine].append(key)
    deployed = {}
    for task in spec.TASKS:
        for method in ("initial", "verified", "blind", "control"):
            for v in (0, 1):
                label = f"{task}/{v}"
                if frozen[label][method]["equivalent"]:
                    deployed[task] = (
                        f"{label}/{method}",
                        spec.parse(frozen[label][method]["source"]),
                    )
                    break
            if task in deployed:
                break
        if task not in deployed:
            deployed[task] = ("reference_only", spec.reference(task))
    result = defaultdict(lambda: defaultdict(Counter))
    raw = defaultdict(Counter)
    meta = {}
    for ep in data.history(meta, (12, 36), (1, 7), (-5000, 0, 2500, 10000)):
        bits = [tuple(int(x > ep.threshold) for x in s) for s in ep.rows]
        for task in spec.TASKS:
            labels = native(task, ep)
            for machine, names in grouped[task].items():
                wrong = sum(
                    machine.flag(b) != label
                    for b, label in zip(bits[1:], labels[1:], strict=True)
                )
                for name in names:
                    raw[name].update(queries=len(labels) - 1, wrong=wrong)
            group = f"{task}/{ep.group}/{len(ep.rows[0])}"
            for view in scaling.VIEWS:
                _, stats = receiver(deployed[task][1], ep, view, labels)
                peak = stats.pop("max_frontier", 0)
                res = result[group][view]
                res.update(stats)
                res["max_frontier"] = max(res["max_frontier"], peak)
    exact = {m: sum(row[m]["equivalent"] for row in frozen.values()) for m in METHODS}
    outcomes = {
        task: {
            method: [frozen[f"{task}/{i}"][method]["equivalent"] for i in (0, 1)]
            for method in METHODS
        }
        for task in spec.TASKS
    }
    files.save(
        OUT,
        dict(
            semantic_equivalence=exact,
            by_task=outcomes,
            deployed={t: r[0] for t, r in deployed.items()},
            raw_financial_flags=raw,
            invalid_programs=errors,
            migration=result,
            archives=meta,
            independent_audit=audited,
            frozen_sha256=files.sha(spec.FROZEN.read_bytes()),
        ),
    )
    print(
        "Exact compiled monitors",
        exact,
        "deployment",
        {k: x[0] for k, x in deployed.items()},
        dict(audited),
        flush=True,
    )
    for task in spec.TASKS:
        print(
            task,
            {
                view: tuple(
                    sum(
                        v[view][k]
                        for g, v in result.items()
                        if g.startswith(task + "/")
                    )
                    for k in (
                        "queries",
                        "lookup",
                        "on_crossing_lookups",
                        "flag_flips",
                        "hold_seed_wrong",
                    )
                )
                for view in scaling.VIEWS
            },
            flush=True,
        )


if __name__ == "__main__":
    run()
