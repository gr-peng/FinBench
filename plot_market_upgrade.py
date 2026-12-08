"""Illustrate the parity obstruction with a real book and its prospective transfer test."""

from collections import Counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import market_band_repair as band
import market_indexed_upgrade as upgrade
import market_receipt_data as data
import plot_receipt_migration as style

PNG = data.RESULTS / "market_upgrade_figure.png"
PDF = data.RESULTS / "market_upgrade_figure.pdf"


def run():
    plt.rcParams.update(
        {"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42}
    )
    earlier = upgrade.files.load(band.OUT)["examples"]["realized"]
    newer = upgrade.files.load(upgrade.OUT)
    event = next(
        (
            row
            for row in data.observations(earlier["ticker"])
            if row[0] == earlier["row"]
        ),
        None,
    )
    if event is None:
        raise ValueError("Source event missing")
    side = earlier["fields"]["side"]
    levels = upgrade.bench.unpack(event[4])[side][:2]
    target = earlier["center"]
    if sum(q for _, q in levels) != target:
        raise ValueError(
            "Illustrated exchange example no longer agrees with the snapshot"
        )
    fig = plt.figure(figsize=(12.0, 5.25), facecolor="white")
    fig.text(
        0.055,
        0.91,
        "Can the verifier construct a book that changes its answer?",
        size=18,
        weight="bold",
        color=style.INK,
    )
    fig.text(
        0.055,
        0.84,
        "Nasdaq public samples, 21 June 2012. Every purchase reveals the published post-event answer.",
        color=style.MUTED,
    )
    fig.text(
        0.055,
        0.73,
        f"A real exact-depth query: {target} shares",
        size=12,
        weight="bold",
        color=style.INK,
    )
    fig.text(
        0.055,
        0.66,
        "AAPL after the best ask was fully executed at 13:54:47 ET.",
        size=9,
        color=style.MUTED,
    )
    fig.text(
        0.56,
        0.73,
        "Transfer to new exchange messages",
        size=12,
        weight="bold",
        color=style.INK,
    )
    counts = [Counter() for _ in range(2)]
    for key, r in newer["baselines"]["old"].items():
        counts[int(key.split("/")[1]) - 2].update(r)
    n = sum(r["queries"] for r in counts)
    distinct = sum(r["messages"] for r in newer["counts"].values())
    fig.text(
        0.56,
        0.66,
        f"{distinct:,} new messages · {n:,} interval queries",
        size=9,
        color=style.MUTED,
    )

    left = fig.add_axes([0.055, 0.28, 0.43, 0.31])
    left.set(xlim=(0, 1), ylim=(0, 1))
    left.axis("off")
    for x, label, align in (
        (0.0, "Book", "left"),
        (0.68, "Shares at two levels", "right"),
        (0.99, "Answer", "right"),
    ):
        left.text(x, 0.94, label, ha=align, color=style.MUTED, size=9)
    s = target // 2
    rows = [
        ("Uniform", s, s),
        ("Uniform", s + 1, s + 1),
        ("Separate levels", *earlier["witness"]),
        ("Actual exchange", levels[0][1], levels[1][1]),
    ]
    for i, (name, q1, q2) in enumerate(rows):
        y = 0.72 - i * 0.22
        color = style.TEAL if q1 + q2 == target else style.MUTED
        left.text(0, y, name, color=style.INK)
        left.text(0.68, y, f"{q1} + {q2} = {q1 + q2}", ha="right", color=color)
        left.text(
            0.99,
            y,
            "yes" if q1 + q2 == target else "no",
            ha="right",
            color=color,
            weight="bold",
        )
        left.plot([0, 1], [y - 0.068] * 2, color="#DDE4E2", lw=0.7)

    right = fig.add_axes([0.56, 0.28, 0.39, 0.31])
    right.axis("off")
    right.set(xlim=(0, 1), ylim=(0, 1))
    for x, label, align in (
        (0, "Requested depth", "left"),
        (0.70, "Missed required reads", "right"),
        (0.99, "Actual errors", "right"),
    ):
        right.text(x, 0.94, label, ha=align, color=style.MUTED, size=8.5)
    for i, r in enumerate(counts):
        y = 0.66 - i * 0.27
        right.text(0, y, f"Top {i + 2} levels", color=style.INK)
        right.text(
            0.70,
            y,
            f"{r['unsafe_direct']:,}",
            ha="right",
            color=style.ORANGE,
            weight="bold",
        )
        right.text(
            0.99, y, f"{r['wrong']:,}", ha="right", color=style.ORANGE, weight="bold"
        )
        right.plot([0, 1], [y - 0.075] * 2, color="#DDE4E2", lw=0.7)
    right.text(
        0,
        0.07,
        "Uniform inverse solver, same program at both depths.",
        size=8.5,
        color=style.MUTED,
    )
    exact = sum(r["reads"] for r in newer["baselines"]["indexed"].values())
    fig.text(
        0.055,
        0.13,
        f"Separate hidden quantities let the verifier certify every determinate answer and identify all {exact:,} necessary reads.",
        size=10,
        color=style.INK,
    )
    fig.savefig(PNG, dpi=160, facecolor="white")
    fig.savefig(
        PDF, facecolor="white", metadata={"CreationDate": None, "ModDate": None}
    )
    plt.close(fig)


if __name__ == "__main__":
    run()
