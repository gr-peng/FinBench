"""Which changes to a market simulator can an agent identify from observed quotes alone?"""

from collections import Counter, defaultdict, deque

import market_lot_data as feed
import market_lot_transfer as transfer

PROTOCOL = feed.data.BASE / "lot_learning_protocol.json"
OUT = feed.data.RESULTS / "market_lot_learning_benchmark.json"
METHODS = ("finest", "coarse_lifetime", "coarse_daily", "coarse_rolling", "notice")


class Choices:
    def __init__(self):
        self.ever_seen_small = False
        self.window = deque(maxlen=60)
        self.last_minute = None

    def start_day(self, day):
        self.day = day
        self.day_seen_small = False
        self.stats = Counter()
        self.extremes = {}
        self.hist = {m: Counter() for m in METHODS}
        self.pair = None

    def observe(self, minute, stamp, bid, ask):
        self.stats["minutes"] += 1
        utc_minute = stamp // 60_000_000
        if self.last_minute is not None and utc_minute - self.last_minute > 60:
            self.window.clear()
        self.last_minute = utc_minute
        violates = bool(bid % 100 or ask % 100)
        self.window.append(violates)
        if violates:
            self.stats["nonmultiple_minutes"] += 1
            self.extremes.setdefault("first", minute)
            self.extremes["last"] = minute
            self.ever_seen_small = True
            self.day_seen_small = True
        recent = any(self.window)
        self.units = (
            1,
            1 if self.ever_seen_small else 100,
            1 if self.day_seen_small else 100,
            1 if recent else 100,
            feed.unit(self.day),
        )
        for method, unit in zip(METHODS, self.units, strict=True):
            self.hist[method][str(unit)] += 1
        self.pair = dict(
            minute=minute,
            local_microseconds=stamp,
            best_bid_size=bid,
            best_ask_size=ask,
        )


def run():
    original = feed.files.load(transfer.OUT)
    reference = original["aliases"]["reference"]
    choices = Choices()
    result = {}
    evidence = {}
    examples = {}
    for day in feed.DATES:
        choices.start_day(day)
        # An unchanged indexed solver reads iff this normalized interval contains a realizable alternative.
        # Check both routes against the independently executed SQL on the same source queries below.
        partitions = defaultdict(lambda: {1: Counter(), 100: Counter()})
        for row in transfer.cases(day, Counter(), {}, observe=choices.observe):
            grp, b, n, lo, hi, flag, truth, need, _, _ = row
            family = grp.split("/")[0]
            bucket = partitions[family, choices.units]
            for u in (1, 100):
                buy = transfer.bounds(b, n, lo, hi, u)
                s = bucket[u]
                s["queries"] += 1
                s["reads"] += buy
                s["wrong"] += not buy and truth != flag
                s["necessary"] += need
                s["unsafe_direct"] += need and not buy
                s["unnecessary_reads"] += buy and not need
            if (
                day not in examples
                and choices.pair["best_bid_size"] % 100
                == choices.pair["best_ask_size"] % 100
                == 0
                and transfer.bounds(b, n, lo, hi, 1)
                and not transfer.bounds(b, n, lo, hi, 100)
            ):
                examples[day] = dict(
                    **choices.pair,
                    visible_depth=b,
                    missing=n,
                    lower=lo,
                    upper=hi,
                    default_flag=flag,
                    source_flag=truth,
                    active_unit=feed.unit(day),
                )
        for family in ("fixed", "lagged"):
            totals = {m: Counter() for m in METHODS}
            fixed = {1: Counter(), 100: Counter()}
            for (f, units), by_unit in partitions.items():
                if f != family:
                    continue
                for u in fixed:
                    fixed[u].update(by_unit[u])
                for m, u in zip(METHODS, units, strict=True):
                    totals[m].update(by_unit[u])
            for u, r in fixed.items():
                grades = original["scores"][f"{day}/{u}/{reference}"]["by_group"]
                check = Counter()
                for name, group in grades.items():
                    if name.split("/")[0] == family:
                        check.update(group)
                if not all(check[k] == v for k, v in r.items()):
                    raise ValueError(
                        "Online learning actions differ from executable full-cohort replay"
                    )
            result[day + "/" + family] = totals
        evidence[day] = dict(
            quote_observations=choices.stats,
            nonmultiple_minute_range=choices.extremes,
            selected_units=choices.hist,
        )
    feed.files.save(
        OUT,
        dict(
            results=result,
            evidence=evidence,
            examples=examples,
            notice_rule_lookups=2,
            transfer_sha256=feed.files.sha(transfer.OUT.read_bytes()),
            protocol_sha256=feed.files.sha(PROTOCOL.read_bytes()),
        ),
    )
    print(
        "Verified stream-only and notice-based unit selections on four dates",
        flush=True,
    )


if __name__ == "__main__":
    run()
