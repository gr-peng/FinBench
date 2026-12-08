"""Causal execution receipts used to score financial evidence selection."""

from dataclasses import dataclass

import market_order_origin as origin
from market_order_origin import files as files

PROTOCOL = origin.data.BASE / "origin_acquisition_protocol.json"
MINUTE = origin.MINUTE
QUARTER = 15 * MINUTE
NOON = 720 * MINUTE
CLOSE = 960 * MINUTE


@dataclass(frozen=True, slots=True)
class Fill:
    row: int
    time: int
    order: int
    side: int
    price: int
    shares: int
    previous_price: int | None
    first_fill: int | None
    birth: int | None
    root: int | None = None

    @property
    def cutoff(self):
        return self.time // QUARTER * QUARTER

    @property
    def label(self):
        return None if self.birth is None else int(self.birth >= self.cutoff)

    @property
    def move(self):
        if self.previous_price is None:
            return 2
        return int(self.previous_price > self.price) - int(
            self.previous_price < self.price
        )

    @property
    def history(self):
        return -1 if self.first_fill is None else int(self.first_fill < self.cutoff)


def lobster(ticker):
    admissions = {}
    first = {}
    previous = None
    for row, t, event, oid, qty, price, side in origin.read(ticker):
        if event == 1 and min(oid, qty, price) > 0 and side in (-1, 1):
            admissions[oid] = (t, price, side) if oid not in admissions else None
            continue
        if event not in (4, 5) or min(qty, price) <= 0 or side not in (-1, 1):
            continue
        old_price, previous = previous, price
        if event != 4 or oid <= 0:
            continue
        add = admissions.get(oid)
        birth = add[0] if add and add[1:] == (price, side) else None
        key = (oid, price, side)
        prior = first.get(key)
        first.setdefault(key, t)
        yield Fill(row, t, oid, side, price, qty, old_price, prior, birth)


def development():
    tape = list(lobster("AAPL"))
    return (
        [r for r in tape if 570 * MINUTE <= r.time < 630 * MINUTE],
        [r for r in tape if 630 * MINUTE <= r.time < 660 * MINUTE],
    )


def domestic():
    return {
        f"LOBSTER/{k}": [r for r in lobster(k) if NOON <= r.time <= CLOSE]
        for k in origin.data.TICKERS
    }
