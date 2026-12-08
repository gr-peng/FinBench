"""Compute exact legacy-memory decisions by scanning months, without enumerating histories."""

from collections import Counter, defaultdict
from itertools import product

import quantlib_calendar_data as files
import receipt_legacy_controls as controls
import receipt_legacy_data as data
import receipt_legacy_migration as legacy
import receipt_order_graph as graph

PROTOCOL = legacy.PROTOCOL.parent / "legacy_scaling_protocol.json"
OUT = legacy.OUT.parent / "receipt_legacy_scaling_benchmark.json"
VIEWS = ("all_numeric_edits", "crossings_only")


def history_columns(n, observed_flags, edits):
    """For every month yield its possible joint sign histories at just the observed times and now."""
    if 0 not in observed_flags or not edits:
        raise ValueError("Missing initial verified flag or current edit")
    if any(not 0 <= t < len(edits) for t in observed_flags):
        raise ValueError("A flag observation must precede the requested release")
    known = initial = running = 0
    for touch, old, new in edits:
        if (
            min(touch, old, new) < 0
            or touch >> n
            or (old | new) & ~touch
            or (running ^ old) & touch & known
        ):
            raise ValueError("Inconsistent indexed edit transcript")
        initial |= old & touch & ~known
        running = (running & ~touch) | new
        known |= touch
    times = sorted(observed_flags)
    times.append(len(edits))
    chosen = set(times)
    snapshots = [initial]
    state = initial
    for j, (touch, _, new) in enumerate(edits, 1):
        state = (state & ~touch) | new
        if j in chosen:
            snapshots.append(state)
    temporal_mask = (1 << len(times)) - 1
    for i in range(n):
        bit = 1 << i
        if known & bit:
            yield (sum(int(bool(s & bit)) << k for k, s in enumerate(snapshots)),)
        else:
            yield (0, temporal_mask)


def feasible(n, initial_count, observed_flags, edits):
    """Return every possible current adjacency flag and the peak number of frontier keys."""
    if not 0 <= initial_count <= n:
        raise ValueError("Invalid initial count")
    times = sorted(observed_flags)
    yes = sum(int(observed_flags[t]) << i for i, t in enumerate(times))
    last_bit = 1 << len(times)
    no = (last_bit - 1) ^ yes
    count_mask = (1 << (initial_count + 1)) - 1
    # Values are bitsets of attainable initial counts for this last column and flag history.
    frontier = {(0, 0): 1}
    peak = 1
    for options in history_columns(n, observed_flags, edits):
        following = {}
        for (previous, seen), counts in frontier.items():
            for column in options:
                flags = seen | (previous & column)
                if flags & no:
                    continue
                possible = (counts << (column & 1)) & count_mask
                if possible:
                    key = column, flags
                    following[key] = following.get(key, 0) | possible
        frontier = following
        peak = max(peak, len(frontier))
    answers = {
        bool(flags & last_bit)
        for (_, flags), counts in frontier.items()
        if (flags & yes) == yes and (counts >> initial_count) & 1
    }
    if not answers:
        raise ValueError("No history matches the verified legacy observations")
    return answers, peak


def simulate(ep, view, shortcut=True):
    n = len(ep.rows[0])
    seed = ep.mask(ep.rows[0])
    initial_count = seed.bit_count()
    last = graph.flag(seed)
    paid = {0: last}
    edits = []
    steps = []
    stats = Counter()
    for t, (touch, old, new, actual) in enumerate(ep.changes(), 1):
        crossing = old ^ new
        if view == "crossings_only":
            touch = crossing
            old &= touch
            new &= touch
        edits.append((touch, old, new))
        if shortcut and not crossing:
            outcomes = {last}
            stats["unchanged_sign_shortcuts"] += 1
        else:
            outcomes, peak = feasible(n, initial_count, paid, edits)
            stats["dp_invocations"] += 1
            stats["peak_frontier_keys"] = max(stats["peak_frontier_keys"], peak)
        truth = graph.flag(actual)
        if truth not in outcomes:
            raise ValueError("Exact migration excluded a realized future")
        prediction = next(iter(outcomes)) if len(outcomes) == 1 else None
        if prediction is None:
            paid[t] = truth
        last = truth if prediction is None else prediction
        steps.append(
            dict(
                t=t,
                truth=truth,
                prediction=prediction,
                lookup=prediction is None,
                invalid=False,
                exact_word=False,
            )
        )
    return steps, stats


def audit():
    checked = Counter()
    for n in (3, 4):
        tables = [graph.bits(x, n) for x in range(1 << n)]
        for x, y, z in product(tables, repeat=3):
            ep = data.Episode(f"binary-{n}", "audit", 0, (x, y, z))
            direct, _ = simulate(ep, "all_numeric_edits", shortcut=False)
            ref = legacy.simulate(ep, "persistent")
            if [s["prediction"] for s in direct] != [s["prediction"] for s in ref]:
                raise ValueError("Finite state and period-scan answers diverged")
            checked[str(n)] += 1
    numeric = data.Episode(
        "audit",
        "sign-preserving",
        0,
        ((1, -3, 2, -1), (3, -3, 2, -1), (3, 4, 2, -1), (-2, 4, 2, 0)),
    )
    for view in VIEWS:
        direct, _ = simulate(numeric, view, shortcut=False)
        ref = legacy.simulate(numeric, "persistent", view=view)
        if [s["prediction"] for s in direct] != [s["prediction"] for s in ref]:
            raise ValueError("Numeric side information audits diverged")
    return checked


def run():
    checked = audit()
    summaries = defaultdict(lambda: defaultdict(Counter))
    costs = defaultdict(Counter)
    source = defaultdict(Counter)
    meta = {}
    for ep in data.history(
        meta, (24, 60, 120), (2, 8), (*data.index.THRESHOLDS, 15000, 20000, 30000)
    ):
        n = len(ep.rows[0])
        group = f"{ep.group}/{n}"
        source[group].update(
            episodes=1,
            queries=len(ep.rows) - 1,
            upfront_rows=n,
            flips=sum(
                graph.flag(ep.mask(a)) != graph.flag(ep.mask(b))
                for a, b in zip(ep.rows, ep.rows[1:])
            ),
        )
        for view in VIEWS:
            rows, stats = simulate(ep, view)
            cost = costs[f"{group}/{view}"]
            cost.update({k: v for k, v in stats.items() if k != "peak_frontier_keys"})
            cost["peak_frontier_keys"] = max(
                cost["peak_frontier_keys"], stats["peak_frontier_keys"]
            )
            for name in ("dp", "hold_seed", "on_crossing", "count_and_neighbors"):
                results = rows if name == "dp" else controls.cheap(ep, name, view)
                m = controls.metrics(results)
                del m["word_at_end"]
                summaries[group][f"{view}/{name}"].update(m)
    files.save(
        OUT,
        dict(
            audit=checked,
            archives=meta,
            cohort=source,
            results=summaries,
            computation=costs,
            protocol_sha256=files.sha(PROTOCOL.read_bytes()),
        ),
    )
    print("Period-scan versus explicit-state audits", dict(checked), flush=True)
    for g, arms in summaries.items():
        print(
            g,
            source[g],
            {k: (v["wrong"], v["lookups"]) for k, v in arms.items()},
            flush=True,
        )


if __name__ == "__main__":
    run()
