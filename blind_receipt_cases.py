"""Construct same-disclosure counterfactuals without examining a candidate memory writer."""

import hashlib
import itertools
import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

import rank_companyfacts as sec

ROOT = Path(__file__).resolve().parent / "data" / "receipt_discovery"
PROTOCOL = ROOT / "protocol.json"
TAGS = ("AssetsCurrent", "LiabilitiesCurrent", "CashAndCashEquivalentsAtCarryingValue")
BASKETS = (
    ("AAPL", "MSFT", "GOOG", "META"),
    ("AMD", "NVDA", "INTC", "CSCO"),
    ("WMT", "COST", "PEP", "KO"),
)
SHARES = ((1, 5), (1, 4), (1, 3))


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


@dataclass(frozen=True)
class Incident:
    key: str
    tag: str
    before: tuple
    after: tuple
    weights: tuple
    target: int = -1
    fraction: tuple = ()

    def truth(self, rows):
        if self.target < 0:
            span = len(rows) // 2
            return Fraction(sum(rows[span:]), span) > Fraction(sum(rows[:span]), span)
        if min(rows) < 0 or not sum(rows):
            raise ValueError("The concentration screen requires a positive total")
        return Fraction(rows[self.target], sum(rows)) > Fraction(*self.fraction)

    def revised(self, rows):
        return tuple(
            a if a != b else old
            for old, b, a in zip(rows, self.before, self.after, strict=True)
        )

    @property
    def edits(self):
        return tuple(
            (i, x, y)
            for i, (x, y) in enumerate(zip(self.before, self.after, strict=True))
            if x != y
        )

    def valid(self, rows, opposite):
        after = self.revised(rows)
        return (
            self.truth(rows) == self.truth(self.before)
            and (self.truth(after) != self.truth(self.after)) == opposite
            and self.edits
            == tuple(
                (i, x, y)
                for i, (x, y) in enumerate(zip(rows, after, strict=True))
                if x != y
            )
        )


@lru_cache(maxsize=128)
def directions(stable):
    out = []
    for i in stable:
        for step in (-1, 1):
            out.append(((i, step),))
    for i, j in itertools.combinations(stable, 2):
        for a, b in itertools.product((-3, -2, -1, 1, 2, 3), repeat=2):
            if math.gcd(abs(a), abs(b)) == 1:
                out.append(((i, a), (j, b)))
    return out


def ceil_div(a, b):
    return -((-a) // b)


def constrain(lo, hi, intercept, slope, positive):
    # Intersect integer step lengths with intercept+slope*step > 0 or <= 0.
    if not positive:
        intercept, slope = 1 - intercept, -slope
    if slope > 0:
        lo = max(lo, ceil_div(1 - intercept, slope))
    elif slope < 0:
        hi = min(hi, (intercept - 1) // (-slope))
    elif intercept < 1:
        hi = lo - 1
    return lo, hi


@dataclass(frozen=True)
class Probe:
    rows: tuple
    opposite: bool
    support: int
    distance: int


def proposals(case):
    x, y, t = case.before, case.after, case.weights
    old, current = dot(t, x), dot(t, y)
    if (old > 0) != case.truth(x) or (current > 0) != case.truth(y):
        raise ValueError(
            "Independent business arithmetic disagrees with the linear predicate"
        )
    if (old > 0 and current >= old) or (old <= 0 and current <= old):
        return []
    stable = tuple(i for i, (a, b) in enumerate(zip(x, y, strict=True)) if a == b)
    shock = max((abs(b - a) for a, b in zip(x, y, strict=True)), default=0)
    cap = max(16, 2 * max(*x, *y) + 2 * shock)
    scale = max(1, shock // max(1, sum(abs(i) for i in t)))
    groups = defaultdict(dict)
    for direction in directions(stable):
        slope = sum(t[i] * d for i, d in direction)
        limit = min((cap - x[i]) // d if d > 0 else x[i] // (-d) for i, d in direction)
        lo, hi = constrain(1, limit, old, slope, old > 0)
        for opposite in (True, False):
            lower, upper = constrain(lo, hi, current, slope, (current > 0) != opposite)
            if lower > upper:
                continue
            n = lower if opposite else min(upper, max(lower, scale))
            vals = list(x)
            for i, d in direction:
                vals[i] += n * d
            rows = tuple(vals)
            if case.target >= 0 and (not sum(rows) or not sum(case.revised(rows))):
                continue
            groups[opposite, len(direction)][rows] = Probe(
                rows, opposite, len(direction), n * sum(abs(d) for _, d in direction)
            )
    return limit_proposals(case, groups)


def limit_proposals(case, groups):
    result = []
    for opp, cap_n in ((True, 10), (False, 4)):
        entries = []
        for support in (1, 2):
            pool = list(groups[opp, support].values())
            pool.sort(key=lambda p: digest(f"{case.key}|{p.rows}"))
            entries.append(pool)
        ordered = [
            p
            for batch in itertools.zip_longest(*entries)
            for p in batch
            if p is not None
        ]
        result.extend(ordered[:cap_n])
    if not any(p.opposite for p in result):
        return []
    if any(not case.valid(p.rows, p.opposite) for p in result):
        raise ValueError("Constructed probe changed an input or native answer")
    return result


def development():
    rng = random.Random(131219)
    selected = []
    attempts = 0
    while len(selected) < 18:
        attempts += 1
        x = tuple(rng.randrange(2, 18) for _ in range(4))
        y = list(x)
        j = rng.randrange(4)
        y[j] = max(0, y[j] + rng.choice((-7, -4, -2, 2, 4, 7)))
        case = Incident(f"development/{attempts}", "mean", x, tuple(y), (-1, -1, 1, 1))
        opts = proposals(case)
        if opts:
            selected.append((case, opts))
    return selected


def corporate():
    days, sources, raw = sec.extract(TAGS)
    identifiers = {m["file"].split(".")[0]: int(k) for k, m in sources.items()}
    baskets = [tuple(identifiers[name] for name in names) for names in BASKETS]
    library = defaultdict(lambda: defaultdict(list))
    populations = defaultdict(Counter)
    for w in sec.replay(days, min_size=4):
        for bi, ids in enumerate(baskets):
            if not all(i in w.before and i in w.after for i in ids):
                continue
            old, new = tuple(w.before[i] for i in ids), tuple(w.after[i] for i in ids)
            if old == new or min(*old, *new) < 0 or not sum(old) or not sum(new):
                continue
            key = f"{bi}/{w.precision}"
            populations[key]["changed_basket_days"] += 1
            for j, (r, s) in itertools.product(range(4), SHARES):
                weights = tuple(s - r if i == j else -r for i in range(4))
                name = f"{w.release}/{key}/{j}/{r}-{s}"
                case = Incident(name, w.precision, old, new, weights, j, (r, s))
                flip = case.truth(old) != case.truth(new)
                populations[key].update(screens=1, flips=flip)
                opts = proposals(case)
                if not opts:
                    continue
                populations[key].update(eligible=1, eligible_flips=flip)
                library[key][w.release].append((flip, case))
    sampled = []
    for key, by_day in sorted(library.items()):
        populations[key]["eligible_days"] = len(by_day)
        representatives = []
        for date, choices in by_day.items():
            representatives.append(
                min(choices, key=lambda c: (not c[0], digest(c[1].key)))
            )
        representatives.sort(key=lambda c: digest("filing/" + c[1].key))
        chosen = [c for c in representatives if c[0]][:3]
        chosen.extend(c for c in representatives if not c[0])
        chosen.extend(c for c in representatives if c not in chosen)
        for _, case in chosen[:6]:
            sampled.append((case, proposals(case)))
    return sampled, {
        "groups": populations,
        "raw_records": raw,
        "baskets": BASKETS,
        "tags": TAGS,
        "sources": sources,
    }
