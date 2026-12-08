"""Plot repeated paid checks and compare the identical policies across real and controlled streams."""

from contextlib import closing
from decimal import Decimal
import sqlite3

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import market_tick_continuous as continuous
import market_tick_repair as repair
import market_tick_transfer as transfer
import plot_receipt_migration as style

PNG = repair.policy.data.RESULTS / "market_tick_repair_figure.png"
PDF = repair.policy.data.RESULTS / "market_tick_repair_figure.pdf"


def run():
    saved = repair.files.load(repair.FROZEN)
    stage = repair.files.load(repair.OUT)["methods"]
    active = repair.files.load(continuous.OUT)["methods"]
    audit = repair.files.load(repair.AUDIT)["second_generation"]
    event, day, _ = next(
        (e, d, s)
        for e, d, s in transfer.episodes()
        if e["symbol"] == "LUNAUSDT" and s is None
    )
    history = transfer.tape(transfer.prices(event, day), Decimal(event["old"]))
    plt.rcParams.update(
        {"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42}
    )
    fig = plt.figure(figsize=(11.6, 5.5), facecolor="white")
    fig.text(
        0.06,
        0.91,
        "Can a verifier learn when to ask again?",
        size=19,
        weight="bold",
        color=style.INK,
    )
    fig.text(
        0.06,
        0.85,
        "An agent edits a program that purchases the currently effective exchange rule.",
        color=style.MUTED,
    )
    ax = fig.add_axes([0.075, 0.24, 0.37, 0.46])
    ax.set_title(
        "LUNA/USDT · assumed fixed tick",
        loc="left",
        fontsize=12,
        weight="bold",
        color=style.INK,
        pad=12,
    )
    choices = [
        (saved["development"]["parent"], "Deployed parent", style.ORANGE),
        (saved["proposals"]["0/trajectory"]["source"], "Trace-based edit", style.TEAL),
    ]
    with closing(sqlite3.connect(":memory:")) as db:
        for program, name, color in choices:
            sql, error = transfer.compile_policy(db, program)
            if error:
                raise ValueError(error)
            count = 0
            last = -1
            series = []
            for minute, row in enumerate(history):
                if transfer.lookup(db, sql, dict(row, age=minute - last)):
                    count += 1
                    last = minute
                series.append(count)
            ax.plot(
                [t / 60 for t in range(len(series))],
                series,
                color=color,
                lw=2.3,
                label=name,
            )
            ax.annotate(
                f"{count:,}",
                (24, series[-1]),
                xytext=(3, 0),
                textcoords="offset points",
                ha="left",
                va="center",
                fontsize=9,
                color=color,
            )
    ax.set(
        xlim=(0, 25.8),
        ylim=(-20, 785),
        xticks=(0, 6, 12, 18, 24),
        xlabel="UTC hour",
        ylabel="Cumulative extra queries",
    )
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.19)
    ax.legend(frameon=False, loc="upper left", fontsize=9)
    x = [0.515, 0.80, 0.91]
    fig.text(
        x[0],
        0.74,
        "Same two programs, different evidence",
        fontsize=12,
        weight="bold",
        color=style.INK,
    )
    for xx, label in zip(x, ("Evaluation", "Parent", "Edit")):
        fig.text(
            xx,
            0.65,
            label,
            weight="bold",
            color=style.MUTED,
            ha="left" if xx == x[0] else "right",
        )
    parent, edit = stage["parent"], stage["0/trajectory"]
    rows = [
        (
            "Original, excluding LUNA control",
            audit["parent"]["original_without_uncertain_control"]["additional_reads"],
            audit["0/trajectory"]["original_without_uncertain_control"][
                "additional_reads"
            ],
        ),
        (
            "Eight held-out days",
            parent["held"]["totals"]["additional_reads"],
            edit["held"]["totals"]["additional_reads"],
        ),
        (
            "Continue after confirmation¹",
            active["parent"]["totals"]["reads"],
            active["0/trajectory"]["totals"]["reads"],
        ),
        (
            "120 compatible minutes²",
            parent["compatible_stream"]["unchanged_reads"],
            edit["compatible_stream"]["unchanged_reads"],
        ),
    ]
    for j, (label, left, right) in enumerate(rows):
        y = 0.56 - j * 0.085
        fig.text(x[0], y, label, color=style.INK, fontsize=10)
        for xx, value, col in ((x[1], left, style.ORANGE), (x[2], right, style.TEAL)):
            fig.text(xx, y, f"{value:,}", ha="right", color=col, weight="bold")
    fig.text(
        0.06,
        0.11,
        "The left panel uses spot prices from 11 May 2022. The constant rule used to answer queries that day is a simulator assumption.",
        fontsize=8.5,
        color=style.MUTED,
    )
    fig.text(
        0.06,
        0.065,
        "¹ Four three-day streams, 49 stale minutes in total for both.     ² Synthetic stream. Both confirmed every tested switch within 14 minutes.",
        fontsize=8.5,
        color=style.MUTED,
    )
    fig.savefig(PNG, dpi=155, facecolor="white")
    fig.savefig(
        PDF, facecolor="white", metadata={"CreationDate": None, "ModDate": None}
    )
    plt.close(fig)


if __name__ == "__main__":
    run()
