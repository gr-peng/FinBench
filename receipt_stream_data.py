"""Chronological financial screens with raw balance sources and strictly causal writer feedback."""

import itertools
from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction

import blind_receipt_cases as data
import rank_companyfacts as sec

BASKETS = (
    ("ALL", "MET", "PRU"),
    ("AMZN", "IBM", "ORCL", "T"),
    ("CVX", "XOM", "GE", "SIF"),
)
TAGS = ("Assets", "Liabilities", "StockholdersEquity")
SHARES = ((1, 4), (1, 3), (1, 2))
PROTOCOL = data.ROOT / "stream_protocol.json"


@dataclass(frozen=True)
class BasketScreen(data.Incident):
    members: tuple = ()

    def truth(self, rows):
        if min(rows) < 0 or not sum(rows):
            raise ValueError("Outside the specified balance domain")
        return Fraction(sum(rows[i] for i in self.members), sum(rows)) > Fraction(
            *self.fraction
        )


def public(case):
    if isinstance(case, BasketScreen):
        mask = sum(1 << i for i in case.members)
        r, s = case.fraction
    else:
        mask = sum(1 << i for i, v in enumerate(case.weights) if v > 0)
        r, s = 1, 2
    return {
        "num": r,
        "den": s,
        "mask": mask,
        "n": len(case.before),
        "old_flag": int(case.truth(case.before)),
    }


def source(*, include_population=False):
    days, sources, raw = sec.extract(TAGS)
    ids = {m["file"].split(".")[0]: int(k) for k, m in sources.items()}
    baskets = [tuple(ids[n] for n in ns) for ns in BASKETS]
    by_basket = defaultdict(lambda: defaultdict(list))
    counts = defaultdict(Counter)
    # rank_companyfacts.replay ordinarily starts in 2020; the stream requires earlier releases.
    for w in sec.replay(days, min_size=3, first_date="2016-01-01"):
        for bi, names in enumerate(baskets):
            n = len(names)
            if not all(i in w.before and i in w.after for i in names):
                continue
            old, new = (
                tuple(w.before[i] for i in names),
                tuple(w.after[i] for i in names),
            )
            if old == new:
                continue
            counts[bi]["changed_basket_metric_days"] += 1
            if min(*old, *new) < 0 or min(sum(old), sum(new)) <= 0:
                counts[bi]["excluded_value_domain"] += 1
                continue
            subsets = [(j,) for j in range(n)]
            if n == 4:
                subsets.extend((j, j + 1) for j in range(n - 1))
            for members, (r, s) in itertools.product(subsets, SHARES):
                weights = tuple(s - r if i in members else -r for i in range(n))
                name = f"{w.release}/{bi}/{w.precision}/{'-'.join(map(str, members))}/{r}-{s}"
                case = BasketScreen(
                    name, w.precision, old, new, weights, members[0], (r, s), members
                )
                counts[bi].update(screens=1, flips=case.truth(old) != case.truth(new))
                by_basket[bi][w.release].append(case)
    streams = {}
    for bi, dates in sorted(by_basket.items()):
        eligible = []
        for day, options in sorted(dates.items()):
            for case in sorted(options, key=lambda c: data.digest(c.key)):
                probes = data.proposals(case)
                if probes:
                    eligible.append((case, probes))
                    break
        counts[bi]["eligible_dates"] = len(eligible)
        n = min(32, len(eligible))
        idx = (
            [round(i * (len(eligible) - 1) / (n - 1)) for i in range(n)]
            if n > 1
            else list(range(n))
        )
        streams["/".join(BASKETS[bi])] = [eligible[i] for i in idx]
    metadata = {
        "groups": counts,
        "baskets": BASKETS,
        "raw_records": raw,
        "sources": sources,
        "tags": TAGS,
    }
    if include_population:
        return (
            streams,
            metadata,
            [
                c
                for dates in by_basket.values()
                for queries in dates.values()
                for c in queries
            ],
        )
    return streams, metadata
