"""Price one-month inspections against full-flag lookups during live memory migration."""

from collections import Counter, defaultdict
from fractions import Fraction
from functools import cache
from itertools import product

import quantlib_calendar_data as files
import receipt_legacy_data as data
import receipt_legacy_migration as legacy
import receipt_order_graph as graph

PROTOCOL = legacy.PROTOCOL.parent / "migration_action_protocol.json"
OUT = legacy.OUT.parent / "receipt_migration_actions.json"
PRICES = (Fraction(1, 4), Fraction(1), Fraction(2))
ZERO = (Fraction(), Fraction())


@cache
def partition(states, action):
    if action == "flag":
        first = frozenset(x for x in states if not graph.flag(x))
    else:
        first = frozenset(x for x in states if not (x >> action) & 1)
    return first, states - first


def weighted(items):
    rows = flags = Fraction()
    total = 0
    for n, (r, f) in items:
        rows += n * r
        flags += n * f
        total += n
    return rows / total, flags / total


class Solver:
    def __init__(self, width, price, rows=True):
        self.width = width
        self.price = price
        self.rows = rows
        self.arrive = cache(self._arrive)
        self.decide = cache(self._decide)

    def _arrive(self, states, remaining):
        if not remaining:
            return ZERO
        branches = []
        for i in range(self.width):
            for group in partition(states, i):
                if group:
                    changed = frozenset(x ^ (1 << i) for x in group)
                    branches.append((len(group), self.decide(changed, remaining)[0]))
        return weighted(branches)

    def _decide(self, states, remaining):
        zero, one = partition(states, "flag")
        if not zero or not one:
            return self.arrive(states, remaining - 1), None
        choices = []
        for action in ("flag", *range(self.width)) if self.rows else ("flag",):
            groups = partition(states, action)
            if not all(groups):
                continue
            rows, flags = weighted(
                (len(g), self.decide(g, remaining)[0]) for g in groups
            )
            rows += action != "flag"
            flags += action == "flag"
            order = (
                self.price * rows + flags,
                rows,
                0 if action == "flag" else 1 + action,
            )
            choices.append((order, (rows, flags), action))
        _, counts, action = min(choices, key=lambda x: x[0])
        return counts, action

    def initial(self, horizon):
        groups = defaultdict(set)
        for x in range(1 << self.width):
            groups[x.bit_count(), graph.flag(x)].add(x)
        return weighted(
            (len(v), self.arrive(frozenset(v), horizon)) for v in groups.values()
        )

    def clear(self):
        self.arrive.cache_clear()
        self.decide.cache_clear()


def verify_by_rollouts(solver):
    n = solver.width
    rows = flags = trajectories = 0
    for actual0, i, j in product(range(1 << n), range(n), range(n)):
        actual = actual0
        states = legacy.seeds(n, actual.bit_count(), graph.flag(actual))
        for remaining, pos in ((2, i), (1, j)):
            before = actual
            actual ^= 1 << pos
            states = frozenset(
                x ^ (1 << pos) for x in states if ((x ^ before) & (1 << pos)) == 0
            )
            while True:
                _, action = solver.decide(states, remaining)
                if action is None:
                    break
                if action == "flag":
                    flags += 1
                    states = frozenset(
                        x for x in states if graph.flag(x) == graph.flag(actual)
                    )
                else:
                    rows += 1
                    states = frozenset(
                        x for x in states if ((x ^ actual) & (1 << action)) == 0
                    )
            if {graph.flag(x) for x in states} != {graph.flag(actual)}:
                raise ValueError("Policy returned an unsupported live flag")
        trajectories += 1
    return Fraction(rows, trajectories), Fraction(flags, trajectories)


def pack(counts, price):
    return dict(
        month_probes=str(counts[0]),
        flag_lookups=str(counts[1]),
        weighted_cost=str(price * counts[0] + counts[1]),
    )


def greedy_choice(states, n, price, force):
    choices = []
    for i in range(n):
        groups = partition(states, i)
        if not all(groups):
            continue
        unresolved = sum(len(g) for g in groups if all(partition(g, "flag")))
        choices.append((unresolved, sum(len(g) ** 2 for g in groups), i))
    if not choices:
        raise ValueError("No distinguishing month for an ambiguous flag")
    residual, _, chosen = min(choices)
    return chosen if force or price + Fraction(residual, len(states)) < 1 else None


def historical(ep, price, mode):
    x = ep.mask(ep.rows[0])
    n = len(ep.rows[0])
    states = legacy.seeds(n, x.bit_count(), graph.flag(x))
    outcomes = Counter(episodes=1, queries=0, month_probes=0, flag_lookups=0, wrong=0)
    for touch, old, new, actual in ep.changes():
        states = legacy.propagate(states, touch, old, new)
        if all(partition(states, "flag")) and mode != "flag_only":
            chosen = greedy_choice(states, n, price, mode == "always_one_month")
            if chosen is not None:
                outcomes["month_probes"] += 1
                states = partition(states, chosen)[(actual >> chosen) & 1]
        if all(partition(states, "flag")):
            outcomes["flag_lookups"] += 1
            states = partition(states, "flag")[int(graph.flag(actual))]
        outcomes.update(
            queries=1, wrong={graph.flag(x) for x in states} != {graph.flag(actual)}
        )
    return outcomes


def run():
    exact = {}
    audited = {}
    for n in (4, 5):
        single = Solver(n, Fraction(1), False)
        for price in PRICES:
            solver = Solver(n, price)
            for h in (1, 2, 4, 8):
                optimum = solver.initial(h)
                alternative = single.initial(h)
                if price * optimum[0] + optimum[1] > alternative[1]:
                    raise ValueError(
                        "Additional instrument raised optimal expected cost"
                    )
                exact[f"{n}/{price}/{h}"] = dict(
                    optimal=pack(optimum, price), flag_only=pack(alternative, price)
                )
                if h == 2 and n == 4:
                    direct = verify_by_rollouts(solver)
                    if direct != optimum:
                        raise ValueError(
                            "Independent rollout and Bellman expectations differ"
                        )
                    audited[str(price)] = pack(direct, price)
            solver.clear()
        single.clear()
    historical_results = defaultdict(lambda: defaultdict(Counter))
    for ep in data.history({}):
        for label, price, mode in (
            ("flag_only", 1, "flag_only"),
            ("always_one_month", 1, "always_one_month"),
            *((f"greedy/{p}", p, "greedy") for p in PRICES),
        ):
            historical_results[ep.group][label].update(historical(ep, price, mode))
    files.save(
        OUT,
        dict(
            exact=exact,
            simulation=audited,
            financial=historical_results,
            protocol_sha256=files.sha(PROTOCOL.read_bytes()),
        ),
    )
    for price in PRICES:
        print("Width five, eight steps", price, exact[f"5/{price}/8"], flush=True)
    print(
        "Financial tool choices",
        {
            g: {
                k: (a["month_probes"], a["flag_lookups"], a["wrong"])
                for k, a in v.items()
            }
            for g, v in historical_results.items()
        },
        flush=True,
    )


if __name__ == "__main__":
    run()
