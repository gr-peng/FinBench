"""Learn when to request fresh evidence from equivalence classes of finitely executed rankings."""

import argparse
import itertools
import json
import math
import random
from collections import Counter, defaultdict

import quantlib_calendar_data as files
import rank_companyfacts as sec
import rank_evidence_bounds as bounds
import rank_observer_transfer as benchmark
import rank_selective_agent as selective
import rank_transfer_data as data
from native_route_bench import OUT as RESULTS

PROTOCOL = data.ROOT / "finite_world_protocol.json"
FROZEN = RESULTS / "rank_world_policies.json"
OUT = RESULTS / "rank_world_induction.json"
TAGS = ("Liabilities", "StockholdersEquity")
RANKS = (2, 4, 6, 7, 9, 10)
STATES = (
    (-1, 1),
    (1, -1),
    (0, 1),
    (-1, 0),
    (1, 0),
    (None, -1),
    (None, 1),
    (-1, None),
    (1, None),
    (0, None),
)


def sign(v):
    return int(v > 0) - int(v < 0)


def features(edits, old_size, p, representation):
    old, new = p["old_score"], p["new_score"]
    target, i = p["k"] - 1, p["pivot"]
    old_ahead = sum(a is not None and (a, j) > (old, i) for j, a, b in edits)
    new_ahead = sum(
        b is not None and new is not None and (b, j) > (new, i) for j, a, b in edits
    )
    stable = old_size - sum(a is not None for j, a, b in edits)
    values = {
        "move": 2 if new is None else sign(new - old),
        "value": p["value_required"],
    }
    if representation == "ordinal":
        quantities = {
            "zero": 0,
            "stable": stable,
            "old_required": target - old_ahead,
            "new_required": target - new_ahead,
        }
        for (a, v), (b, w) in itertools.combinations(quantities.items(), 2):
            values[a + "~" + b] = sign(v - w)
    values.update(
        rank=p["k"],
        size=old_size,
        changed_old_ahead=old_ahead,
        changed_new_ahead=new_ahead,
        stable=stable,
    )
    return values


def simulate():
    groups = defaultdict(Counter)
    pivot = 4
    for stable_ids in ((), (1,), (5,), (1, 5), (2, 8), (1, 5, 8)):
        plain = [
            dict(zip(stable_ids, vs, strict=True))
            for vs in itertools.product(range(-2, 3), repeat=len(stable_ids))
        ]
        for count in (0, 1, 2):
            for change in itertools.product(STATES, repeat=count):
                before_edits = {
                    10 + i: a for i, (a, b) in enumerate(change) if a is not None
                }
                after_edits = {
                    10 + i: b for i, (a, b) in enumerate(change) if b is not None
                }
                for pivot_new in (-1, 0, 1, None):
                    before_base = {pivot: 0} | before_edits
                    after_base = (
                        {} if pivot_new is None else {pivot: pivot_new}
                    ) | after_edits
                    edits = tuple(
                        (i, before_base.get(i), after_base.get(i))
                        for i in sorted(before_base.keys() | after_base.keys())
                        if before_base.get(i) != after_base.get(i)
                    )
                    for hidden in plain:
                        old, new = before_base | hidden, after_base | hidden
                        old_sort = sorted(old, key=lambda i: (old[i], i), reverse=True)
                        k = 1 + old_sort.index(pivot)
                        new_id = data.winner(new, k)
                        for require in (0, 1):
                            keep = new_id == pivot and (
                                not require or new[pivot] == old[pivot]
                            )
                            groups[(edits, len(old), pivot_new, k, require)][
                                int(keep)
                            ] += 1
    return groups


def entropy(labels):
    total = sum(labels.values())
    return -sum(n / total * math.log2(n / total) for n in labels.values() if n)


def tree(samples, columns, depth=0):
    labels = Counter(y for x, y in samples)
    if len(labels) == 1:
        return {"action": next(iter(labels))}
    if not columns or depth >= 10:
        return {"action": -1}
    total = len(samples)
    best, best_gain = None, 0
    initial = entropy(labels)
    for col in columns:
        splits = defaultdict(Counter)
        for row, answer in samples:
            splits[row[col]][answer] += 1
        gain = round(
            initial
            - sum(
                sum(counts.values()) / total * entropy(counts)
                for counts in splits.values()
            ),
            12,
        )
        if gain > best_gain:
            best, best_gain = col, gain
    if best is None:
        return {"action": -1}
    split = defaultdict(list)
    for row, label in samples:
        split[str(row[best])].append((row, label))
    rest = [c for c in columns if c != best]
    return {
        "feature": best,
        "branches": {
            k: tree(group, rest, depth + 1) for k, group in sorted(split.items())
        },
    }


def predict(policy, x):
    while "feature" in policy:
        child = policy["branches"].get(str(x[policy["feature"]]))
        if child is None:
            return None
        policy = child
    value = policy["action"]
    return None if value == -1 else bool(value)


def freeze():
    groups = simulate()
    keys = sorted(groups, key=lambda k: json.dumps(k))
    rng = random.Random("finite-ordinal-training/v1")
    rng.shuffle(keys)
    rows = []
    for key in keys:
        edits, size, pivot_new, k, require = key
        p = {
            "pivot": 4,
            "old_score": 0,
            "new_score": pivot_new,
            "k": k,
            "value_required": require,
        }
        votes = groups[key]
        n = sum(votes.values())
        single = int(rng.randrange(n) < votes[1])
        paired = -1 if len(votes) == 2 else next(iter(votes))
        rows.append((edits, size, p, single, paired, n))
    policies = {}
    for representation in ("counts", "ordinal"):
        for method, label_index in (("single", 3), ("worlds", 4)):
            samples = [
                (features(*row[:3], representation), row[label_index]) for row in rows
            ]
            for budget in (64, 256, 1024, len(rows)):
                subset = samples[:budget]
                name = f"{representation}/{method}/{budget}"
                policies[name] = {
                    "tree": tree(subset, list(subset[0][0])),
                    "representation": representation,
                    "groups": len(subset),
                    "outcome_queries": len(subset)
                    if method == "single"
                    else sum(r[5] for r in rows[:budget]),
                }
    files.save(
        FROZEN,
        {
            "programs": policies,
            "visible_groups": len(rows),
            "underlying_contract_queries": sum(r[5] for r in rows),
            "ambiguous_training_groups": sum(r[4] == -1 for r in rows),
            "protocol_sha256": files.sha(PROTOCOL.read_bytes()),
        },
    )


def run():
    trained = files.load(FROZEN)
    if trained["protocol_sha256"] != files.sha(PROTOCOL.read_bytes()):
        raise ValueError("Training protocol differs from its frozen policy")
    large = files.load(selective.LARGE_FROZEN)
    sqls = {
        "flash_initial": large["initial"]["sql"],
        "flash_paired_two_updates": large["branches"]["paired"][-1]["sql"],
        "always_read": "SELECT NULL",
        "never_read_log": benchmark.FIXED["log_only"],
        "pivot_gate": selective.PIVOT_GATE,
        "analytic_bounds": bounds.VISIBLE,
    }
    days, sources, nraw = sec.extract(TAGS)
    counts, releases = defaultdict(Counter), set()
    metrics = defaultdict(lambda: defaultdict(Counter))
    windows = 0
    for w in sec.replay(days, min_size=max(RANKS)):
        windows += 1
        releases.add(w.release)
        store = benchmark.Evidence(w, delta_only=True)
        full = benchmark.Evidence(w)
        edits = w.changes()
        try:
            for k, require in itertools.product(RANKS, (False, True)):
                p = data.request(w, k, require)
                expected, _ = bounds.bounds_from_feed(edits, len(w.before), p)
                want = data.correct(w, p)
                fallback, _, _, error = full.query(benchmark.FIXED["indexed_range"], p)
                if error or fallback is not want:
                    raise ValueError(
                        "Indexed disambiguation conflicts with the directly sorted answer"
                    )
                if expected is not None and expected is not want:
                    raise ValueError(
                        "Delta-only certificate conflicts with directly sorted new table"
                    )
                actions = {}
                memo = {}
                for name, sql in sqls.items():
                    if sql not in memo:
                        memo[sql] = store.query(sql, p | {"old_size": len(w.before)})
                    action, _, _, err = memo[sql]
                    if err or (name == "analytic_bounds" and action is not expected):
                        raise ValueError(f"Frozen baseline failed in {w.key()} {name}")
                    actions[name] = action
                inputs = {
                    rep: features(edits, len(w.before), p, rep)
                    for rep in ("counts", "ordinal")
                }
                actions.update(
                    {
                        n: predict(v["tree"], inputs[v["representation"]])
                        for n, v in trained["programs"].items()
                    }
                )
                for name, action in actions.items():
                    ask = action is None
                    answer = fallback if ask else action
                    row = {
                        "n": 1,
                        "ambiguous": expected is None,
                        "strict_correct": action is expected,
                        "unjustified_certainty": not ask and expected is None,
                        "wrong_when_determined": not ask
                        and expected is not None
                        and action is not expected,
                        "second_reads": ask,
                        "avoidable_reads": ask and expected is not None,
                        "after_read_correct": answer is want,
                        "unsafe_reuse": answer is True and not want,
                        "unnecessary_refresh": answer is False and want,
                    }
                    counts[name].update(row)
                    metrics[w.precision][name].update(row)
        finally:
            store.close()
            full.close()
    files.save(
        OUT,
        {
            "methods": counts,
            "by_metric": metrics,
            "release_days": len(releases),
            "windows": windows,
            "sources": sources,
            "raw_sec_observations": nraw,
            "programs_sha256": files.sha(FROZEN.read_bytes()),
        },
    )
    print(
        "Additional corporate ranks",
        len(releases),
        windows,
        {
            n: (
                v["n"],
                v["strict_correct"],
                v["unjustified_certainty"],
                v["avoidable_reads"],
                v["after_read_correct"],
            )
            for n, v in counts.items()
            if n in sqls or n.endswith("/" + str(trained["visible_groups"]))
        },
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", action="store_true")
    flags = parser.parse_args()
    freeze() if flags.freeze else run()
