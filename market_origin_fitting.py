"""Learn a finite active-feature-acquisition policy on one stock's morning executions."""

from collections import Counter
from functools import lru_cache
from itertools import product

import market_origin_acquisition as bench
import market_origin_data as data

FIT = data.origin.data.RESULTS / "origin_acquisition_fit.json"
SUPPORT = tuple(
    (m, h, y)
    for m, h, y in product((-1, 0, 1, 2), (-1, 0, 1), (0, 1))
    if (h, y) != (1, 1)
)
OPTIONS = tuple(product((30, 120, 300), (False, True), (10, 50)))
SOURCES = {"none": (), "market": (2,), "history": (3,), "both": (2, 3)}
COST = {2: 1, 3: 3}
PRIORITY = {0: 0, 1: 1, 4: 2, 3: 3, 2: 4}


def category(qty):
    if qty <= 100:
        return int(qty == 100)
    return 2 if qty % 100 == 0 else 3


def key(elapsed, qty, width, with_size):
    return f"{elapsed // width}/{category(qty) if with_size else 0}"


def collect(train, width, with_size):
    groups = {}
    overall = Counter()
    for fill in train:
        label = fill.label
        if label is None:
            continue
        obs = (fill.move, fill.history, label)
        if obs not in SUPPORT:
            raise ValueError(
                "A later admission conflicts with the same ID's earlier execution"
            )
        elapsed = (fill.time % data.QUARTER) // 1_000_000_000
        k = key(elapsed, fill.shares, width, with_size)
        groups.setdefault(k, Counter())[obs] += 1
        overall[obs] += 1
    return dict(
        global_counts=[overall[s] for s in SUPPORT],
        groups={k: [c[s] for s in SUPPORT] for k, c in groups.items()},
    )


def bellman(masses, penalty, allowed):
    @lru_cache(maxsize=None)
    def plan(m, h):
        rows = [
            (s, w)
            for s, w in zip(SUPPORT, masses)
            if (m is None or m == s[0]) and (h is None or h == s[1])
        ]
        total = sum(w for _, w in rows)
        if not total:
            raise ValueError("Inconsistent observation state")
        old = sum(w for s, w in rows if s[2] == 0)
        options = [
            (penalty * (total - old) / total, 0),
            (penalty * old / total, 1),
            (20.0, 4),
        ]
        for act in allowed:
            if (act == 2 and m is not None) or (act == 3 and h is not None):
                continue
            weights = Counter()
            for s, w in rows:
                weights[s[act - 2]] += w
            value = (
                COST[act]
                + sum(
                    w * (plan(v, h) if act == 2 else plan(m, v))[0]
                    for v, w in weights.items()
                )
                / total
            )
            options.append((value, act))
        return min(options, key=lambda p: (round(p[0], 10), PRIORITY[p[1]]))

    return plan


def policy(stats, settings, penalty, allowed):
    width, with_size, pseudo = settings
    counts = stats["global_counts"]
    weight = sum(counts) + len(SUPPORT) * 0.5
    prior = tuple(pseudo * (c + 0.5) / weight for c in counts)

    @lru_cache(maxsize=None)
    def planner(k):
        obs = stats["groups"].get(k, (0,) * len(SUPPORT))
        return bellman(tuple(a + b for a, b in zip(prior, obs)), penalty, allowed)

    def choose(fields):
        k = key(fields["elapsed"], fields["shares"], width, with_size)
        m = fields["move"] if fields["have_market"] else None
        h = fields["history"] if fields["have_history"] else None
        return planner(k)(m, h)[1]

    return choose


def fit():
    train, valid = data.development()
    known = [r for r in valid if r.label is not None]
    if not known:
        raise ValueError("Missing morning validation labels")
    stats = {
        f"{w}/{int(sz)}": collect(train, w, sz)
        for w, sz in product((30, 120, 300), (False, True))
    }
    chosen = {}
    grid = {}
    for penalty in bench.PENALTIES:
        choices = {}
        detail = {}
        for arm, allowed in SOURCES.items():
            scores = []
            for w, sz, a in OPTIONS:
                choose = policy(stats[f"{w}/{int(sz)}"], (w, sz, a), penalty, allowed)
                score = bench.evaluate(known, penalty, choose)
                scores.append(
                    dict(
                        known_loss=score["known_loss"],
                        reads_cost=score["known_cost"],
                        wrong=score["wrong"],
                    )
                )
            best = min(range(len(OPTIONS)), key=lambda j: scores[j]["known_loss"])
            choices[arm] = best
            detail[arm] = scores
        chosen[str(penalty)] = choices
        grid[str(penalty)] = detail
    original = data.origin.data.BASE / "sources.json"
    data.files.save(
        FIT,
        dict(
            options=OPTIONS,
            chosen=chosen,
            validation=grid,
            stats=stats,
            train_known=sum(r.label is not None for r in train),
            train_all=len(train),
            valid_known=len(known),
            valid_all=len(valid),
            protocol_sha256=data.files.sha(data.PROTOCOL.read_bytes()),
            lobster_manifest_sha256=data.files.sha(original.read_bytes()),
        ),
    )
    print("Frozen morning fit", len(train), len(valid), flush=True)


def load_fitted():
    run = data.files.load(FIT)
    if run["protocol_sha256"] != data.files.sha(data.PROTOCOL.read_bytes()) or run[
        "lobster_manifest_sha256"
    ] != data.files.sha((data.origin.data.BASE / "sources.json").read_bytes()):
        raise ValueError("Fit and data protocols differ")
    result = {}
    for pen, arms in run["chosen"].items():
        policies = {}
        for name, idx in arms.items():
            w, sz, a = run["options"][idx]
            policies[name] = policy(
                run["stats"][f"{w}/{int(sz)}"], (w, sz, a), int(pen), SOURCES[name]
            )
        result[int(pen)] = policies
    return result


if __name__ == "__main__":
    fit()
