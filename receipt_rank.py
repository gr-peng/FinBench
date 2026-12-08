"""Evaluate exactly what an old rank receipt and a complete edit feed establish."""

from bisect import bisect_right
from dataclasses import dataclass


def cut(score, identifier, pivot):
    return score + int(identifier > pivot)


def old_order(old_rows, pivot):
    values = sorted(
        (cut(v, i, pivot) for i, v in old_rows.items() if i != pivot), reverse=True
    )
    if any(not -(1 << 63) <= v < (1 << 63) for v in values):
        raise ValueError("Receipt does not fit a signed 64-bit word")
    return values


@dataclass(frozen=True)
class Feed:
    target: int
    old: int
    new: int | None
    amount: bool
    stable: int
    old_edited: tuple
    new_ahead: int

    @classmethod
    def derive(cls, edits, size, request):
        pivot, new = request["pivot"], request["new_score"]
        old_edited = tuple(
            sorted(
                cut(a, i, pivot) for i, a, b in edits if a is not None and i != pivot
            )
        )
        current = sum(
            b is not None and i != pivot and new is not None and cut(b, i, pivot) > new
            for i, a, b in edits
        )
        return cls(
            request["k"] - 1,
            request["old_score"],
            new,
            bool(request["value_required"]),
            size - 1 - len(old_edited),
            old_edited,
            current,
        )

    def known_above(self, threshold):
        return len(self.old_edited) - bisect_right(self.old_edited, threshold)

    def initial_interval(self):
        if self.new is None or (self.amount and self.new != self.old):
            return None
        count = self.target - self.known_above(self.old)
        lower = 0 if self.new > self.old else count
        upper = self.stable if self.new < self.old else count
        return lower, upper

    def anchor_interval(self, index, value):
        # a_j=h puts at most j-1 rivals above h and at least j rivals above h-1.
        lower = index - self.known_above(value - 1) if self.new < value else 0
        upper = (
            index - 1 - self.known_above(value) if self.new >= value else self.stable
        )
        return lower, upper

    def classify(self, interval):
        if interval is None:
            return False
        lower, upper = interval
        if lower > upper:
            raise ValueError(
                "Impossible combination of old rank, edits and stored observations"
            )
        required = self.target - self.new_ahead
        if not lower <= required <= upper:
            return False
        return True if lower == upper else None

    def decide(self, anchors):
        initial = self.initial_interval()
        if initial is None:
            return False
        lo, hi = initial
        for j, h in anchors:
            left, right = self.anchor_interval(j, h)
            lo, hi = max(lo, left), min(hi, right)
        return self.classify((lo, hi))
