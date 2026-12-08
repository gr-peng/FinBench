"""Fixed-calendar financial records carried through eight subsequent vintage releases."""

from collections import Counter
from dataclasses import dataclass
from itertools import product

import receipt_new_vintages as index
import receipt_order_graph as graph


@dataclass(frozen=True)
class Episode:
    group: str
    key: str
    threshold: int
    rows: tuple
    releases: tuple = ()
    periods: tuple = ()

    def mask(self, values):
        return sum((v > self.threshold) << i for i, v in enumerate(values))

    def changes(self):
        for old, new in zip(self.rows, self.rows[1:]):
            touched = sum(
                (a != b) << i for i, (a, b) in enumerate(zip(old, new, strict=True))
            )
            yield (
                touched,
                self.mask(old) & touched,
                self.mask(new) & touched,
                self.mask(new),
            )


def binary(n):
    for x, i, j in product(range(1 << n), range(n), range(n)):
        middle = x ^ (1 << i)
        positions = x, middle, middle ^ (1 << j)
        yield Episode(
            f"binary-{n}", f"{x}/{i}/{j}", 0, tuple(graph.bits(p, n) for p in positions)
        )


def history(
    meta,
    widths=(6, 9),
    lags=(0, 5),
    thresholds=index.THRESHOLDS,
    groups=tuple(index.SERIES),
):
    for group in groups:
        columns, tables = index.load_vintages(group)
        counts = Counter()
        anchors = []
        first = next(i for i, c in enumerate(columns) if c[0] >= 1995 * 12)
        for i in range(first, len(columns) - 8, 8):
            snapshots = tables[i : i + 9]
            anchors.append([columns[i][2], columns[i + 8][2]])
            for width, lag in product(widths, lags):
                counts["candidate_windows"] += 1
                if not snapshots[0]:
                    counts["incomplete_windows"] += 1
                    continue
                end = max(snapshots[0]) - lag
                months = tuple(range(end - width, end + 1))
                if not all(all(m in s for m in months) for s in snapshots):
                    counts["incomplete_windows"] += 1
                    continue
                rows = tuple(
                    tuple(index.growth(s[m - 1], s[m]) for m in months[1:])
                    for s in snapshots
                )
                counts["complete_windows"] += 1
                for threshold in thresholds:
                    yield Episode(
                        group,
                        f"{columns[i][2]}..{columns[i + 8][2]}/{months[1]}..{end}",
                        threshold,
                        rows,
                        tuple(
                            f"{v // 12:04d}-{v % 12 + 1:02d}"
                            for v, _, _ in columns[i : i + 9]
                        ),
                        tuple(f"{m // 12:04d}-{m % 12 + 1:02d}" for m in months[1:]),
                    )
        meta[group] = dict(counts, release_blocks=anchors)
