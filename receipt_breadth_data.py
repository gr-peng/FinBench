"""A nonlinear, count-based financial operation with exactly replayable macroeconomic revisions."""

import random
from collections import Counter, defaultdict
from dataclasses import dataclass

import blind_receipt_cases as base
import macro_reader_repair as repair
import macro_receipt as macro
import rank_transfer_data as ranked

PROTOCOL = base.ROOT / "forgetting_protocol.json"


@dataclass(frozen=True)
class Breadth(base.Incident):
    threshold: int = 0
    count: int = 1
    quantum: int = 1
    lower: int = -1_000_000
    upper: int = 5_000_000

    def truth(self, rows):
        # Native order statistic is an independent check on counting threshold crossings.
        return sorted(rows, reverse=True)[self.count - 1] > self.threshold

    def public(self):
        return {
            "threshold": self.threshold,
            "k": self.count,
            "n": len(self.before),
            "old_flag": int(self.truth(self.before)),
        }


def proposals(case):
    x, y, t = case.before, case.after, case.threshold
    b0 = sum(v > t for v in x)
    b1 = sum(v > t for v in y)
    if b0 == b1 or (b0 >= case.count and b1 >= b0) or (b0 < case.count and b1 <= b0):
        return []
    stable = tuple(i for i, (a, b) in enumerate(zip(x, y, strict=True)) if a == b)
    groups = defaultdict(dict)
    q = case.quantum
    common = max(
        1, max((abs(a - b) for a, b in zip(x, y, strict=True)), default=q) // (2 * q)
    )
    for direction in base.directions(stable):
        limit = min(
            (case.upper - x[i]) // (d * q) if d > 0 else (x[i] - case.lower) // (-d * q)
            for i, d in direction
        )
        if limit <= 0:
            continue
        steps = {1, min(common, limit), limit}
        for i, d in direction:
            cut = (t - x[i]) // (d * q)
            steps.update(n for n in (cut - 1, cut, cut + 1, cut + 2) if 1 <= n <= limit)
        options = {True: [], False: []}
        for n in steps:
            vals = list(x)
            for i, d in direction:
                vals[i] += d * q * n
            r = tuple(vals)
            if case.truth(r) != case.truth(x):
                continue
            opposite = case.truth(case.revised(r)) != case.truth(y)
            options[opposite].append((n, r))
        for opp, items in options.items():
            if not items:
                continue
            n, r = min(items, key=lambda z: z[0] if opp else (abs(z[0] - common), z[0]))
            groups[opp, len(direction)][r] = base.Probe(
                r, opp, len(direction), q * n * sum(abs(d) for _, d in direction)
            )
    return base.limit_proposals(case, groups)


def development():
    rng = random.Random(190703)
    found = []
    for i in range(2000):
        old = tuple(rng.randrange(0, 16) for _ in range(4))
        new = list(old)
        j = rng.randrange(4)
        new[j] = rng.randrange(0, 16)
        case = Breadth(
            f"breadth-dev/{i}",
            "synthetic",
            old,
            tuple(new),
            (1, 1, 1, 1),
            threshold=rng.choice((3, 6, 9)),
            count=rng.choice((1, 2, 3, 4)),
            lower=0,
            upper=24,
        )
        opts = proposals(case)
        if opts:
            found.append((case, opts))
        if len(found) == 18:
            return found
    raise ValueError("Insufficient eligible synthetic development cases")


def source():
    streams = {}
    summary = {}
    sources = (
        (
            "output",
            repair.output_windows(1970, 2026),
            4,
            range(-10000, 60001, 5000),
            1,
            -1_000_000,
            5_000_000,
        ),
        (
            "unemployment",
            macro.windows(1970, 2026),
            6,
            range(3_000_000, 10_000_001, 100_000),
            100_000,
            0,
            100_000_000,
        ),
    )
    for family, windows, width, thresholds, q, low, high in sources:
        counts = Counter()
        by_release = defaultdict(list)
        full_dates = set()
        for w in windows:
            if w.width != width:
                continue
            full_dates.add(w.release)
            x = tuple(w.before[j] for j in range(width - 4, width))
            y = tuple(w.after[j] for j in range(width - 4, width))
            if x == y:
                continue
            counts["changed_windows"] += 1
            if min(*x, *y) < low or max(*x, *y) > high:
                counts["out_of_range_windows"] += 1
                continue
            if family == "unemployment" and any(v % q for v in (*x, *y)):
                counts["non_tenth_windows"] += 1
                continue
            for t in thresholds:
                n = sum(v > t for v in x)
                m = sum(v > t for v in y)
                counts["screens"] += 4
                counts["actual_flips"] += abs(n - m)
                if n == m:
                    continue
                for k in range(1, 5):
                    if (n >= k and m >= n) or (n < k and m <= n):
                        continue
                    case = Breadth(
                        f"{w.release}/{w.skip}/{t}/{k}",
                        family,
                        x,
                        y,
                        (1, 1, 1, 1),
                        threshold=t,
                        count=k,
                        quantum=q,
                        lower=low,
                        upper=high,
                    )
                    by_release[w.release].append(case)

        def quarter(r):
            suffix = r.split("->")[1].split("Q")[0][-2:]
            year = ranked.vintage_year("ROUTPUT" + suffix + "Q1")
            return year, int(r[-1])

        eligible = []
        for date, options in sorted(
            by_release.items(), key=lambda item: quarter(item[0])
        ):
            for case in sorted(options, key=lambda c: base.digest(c.key)):
                opts = proposals(case)
                if opts:
                    eligible.append((case, opts))
                    break
        n = min(48, len(eligible))
        sample = (
            [round(i * (len(eligible) - 1) / (n - 1)) for i in range(n)]
            if n > 1
            else list(range(n))
        )
        streams[family] = [eligible[i] for i in sample]
        counts.update(
            available_vintages=len(full_dates),
            eligible_vintages=len(eligible),
            sampled=len(sample),
        )
        summary[family] = counts
    return streams, summary
