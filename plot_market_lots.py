"""Show the cost of modelling too few or too many legally possible financial states."""

from collections import Counter
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import market_lot_transfer as results
import plot_receipt_migration as style

PNG = results.feed.data.RESULTS / "market_lot_figure.png"
PDF = results.feed.data.RESULTS / "market_lot_figure.pdf"


def run():
    src = results.feed.files.load(results.OUT)
    program = src["aliases"]["reference"]
    days = results.feed.DATES

    def total(selected, unit, family):
        acc = Counter()
        for day in selected:
            r = src["scores"][f"{day}/{unit}/{program}"]["by_group"]
            for g, v in r.items():
                if g.startswith(family + "/"):
                    acc.update(v)
        return acc

    plt.rcParams.update(
        {"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42}
    )
    fig = plt.figure(figsize=(11.7, 5.45), facecolor="white")
    fig.text(
        0.055,
        0.915,
        "What happens when the exchange changes the legal unit?",
        size=18,
        weight="bold",
        color=style.INK,
    )
    fig.text(
        0.055,
        0.845,
        "BitMEX XBTUSD · First snapshot per UTC minute on 1 April, 1 May, 1 July and 1 August 2021",
        color=style.MUTED,
    )
    fig.text(
        0.055,
        0.72,
        "Before June: one-contract lots",
        weight="bold",
        size=12,
        color=style.INK,
    )
    fig.text(
        0.055,
        0.65,
        "A premature switch to 100 can hide a true answer.",
        size=9,
        color=style.MUTED,
    )
    fig.text(
        0.54,
        0.72,
        "After June: 100-contract lots",
        weight="bold",
        size=12,
        color=style.INK,
    )
    fig.text(
        0.54,
        0.65,
        "Keeping one-contract lots can justify a read with an impossible book.",
        size=9,
        color=style.MUTED,
    )
    groups = [("fixed", "Fixed bands"), ("lagged", "Last-minute depth")]
    for x, selected, unit, labels, metrics in (
        (
            0.055,
            days[:2],
            100,
            ("Missed required reads", "Wrong answers"),
            ("unsafe_direct", "wrong"),
        ),
        (
            0.54,
            days[2:],
            1,
            ("Reads with an illegal book", "Redundant reads"),
            ("reads_with_illegal_witness", "unnecessary_reads"),
        ),
    ):
        pane = fig.add_axes([x, 0.31, 0.405, 0.24])
        pane.axis("off")
        pane.set(xlim=(0, 1), ylim=(0, 1))
        for xpos, label, align in (
            (0, "Query", "left"),
            (0.67, labels[0], "right"),
            (1, labels[1], "right"),
        ):
            pane.text(xpos, 0.94, label, ha=align, color=style.MUTED, size=8)
        for i, (family, name) in enumerate(groups):
            values = total(selected, unit, family)
            y = 0.60 - 0.37 * i
            pane.text(0, y, name, color=style.INK, size=9.5)
            for xpos, key in ((0.67, metrics[0]), (1, metrics[1])):
                pane.text(
                    xpos,
                    y,
                    f"{values[key]:,}",
                    ha="right",
                    color=style.ORANGE,
                    weight="bold",
                )
            pane.plot([0, 1], [y - 0.09] * 2, color="#DDE4E2", lw=0.7)
    correct = Counter()
    for ds, u in ((days[:2], 1), (days[2:], 100)):
        for family, _ in groups:
            correct.update(total(ds, u, family))
    fig.text(
        0.055,
        0.20,
        f"Using each date’s published lot size: {correct['reads']:,} necessary reads, zero wrong answers, zero impossible books.",
        color=style.TEAL,
        weight="bold",
        size=10,
    )
    fig.text(
        0.055,
        0.12,
        "Fixed bands include neighboring round and off-grid quantities. Last-minute bands are centered on the previous snapshot’s observed depth.",
        color=style.MUTED,
        size=8.5,
    )
    fig.savefig(PNG, dpi=160, facecolor="white")
    fig.savefig(
        PDF, facecolor="white", metadata={"CreationDate": None, "ModDate": None}
    )
    plt.close(fig)


if __name__ == "__main__":
    run()
