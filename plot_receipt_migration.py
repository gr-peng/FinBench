"""Draw the same-sign revision example and measured lookups across five financial monitors."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import ScalarFormatter

import quantlib_calendar_data as files
import receipt_regular_bench as regular

PNG = regular.OUT.parent / "receipt_legacy_migration_figure.png"
PDF = regular.OUT.parent / "receipt_legacy_migration_figure.pdf"
NAMES = (
    ("adjacent", "Adjacent high months"),
    ("recent", "Two of last three"),
    ("rebound", "High–low–high"),
    ("regime", "Current regime"),
    ("two_spells", "Two separate high spells"),
)
TEAL = "#0B6C65"
ORANGE = "#AA4F19"
INK = "#1F302F"
MUTED = "#536360"


def run():
    out = files.load(regular.OUT)["migration"]
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.unicode_minus": False,
            "pdf.fonttype": 42,
        }
    )
    fig = plt.figure(figsize=(12.3, 5.1), facecolor="white")
    left = fig.add_axes([0.035, 0.10, 0.405, 0.74])
    ax = fig.add_axes([0.62, 0.23, 0.34, 0.55])
    left.set(xlim=(0, 1), ylim=(0, 1))
    left.axis("off")
    fig.text(
        0.04,
        0.92,
        "What can a revised value reveal about old memory?",
        size=18,
        weight="bold",
        color=INK,
    )
    left.text(
        0, 0.96, "One record across two releases", size=12, weight="bold", color=INK
    )
    left.text(0, 0.85, "Old count = 1. No adjacent high months.", color=MUTED)
    left.text(0, 0.75, "Month 1 changes from +3 to +4 (threshold 0).", color=INK)
    left.text(0, 0.66, "Then month 2 crosses from low to high.", color=INK)

    def tiles(x, y, values):
        for i, v in enumerate(values):
            color = TEAL if v == "1" else ("#D9E7E4" if v == "0" else "#F0E3D6")
            left.add_patch(
                FancyBboxPatch(
                    (x + i * 0.071, y),
                    0.055,
                    0.068,
                    boxstyle="round,pad=0.007,rounding_size=0.01",
                    linewidth=0,
                    facecolor=color,
                )
            )
            left.text(
                x + i * 0.071 + 0.0275,
                y + 0.034,
                v,
                ha="center",
                va="center",
                weight="bold",
                color="white" if v == "1" else INK,
            )

    left.text(0, 0.51, "All revisions", weight="bold", color=TEAL)
    tiles(0, 0.39, ("1", "1", "0", "0"))
    left.text(0.32, 0.418, "Adjacent highs are certain.", color=INK, va="center")
    left.text(0, 0.27, "Only threshold crossings", weight="bold", color=ORANGE)
    tiles(0, 0.15, ("1", "1", "0", "0"))
    left.text(0.295, 0.184, "or", color=MUTED, va="center")
    tiles(0.37, 0.15, ("0", "1", "0", "1"))
    left.text(0, 0.015, "Two compatible histories give opposite flags.", color=INK)
    fig.text(
        0.49,
        0.805,
        "Lookups over 7,936 updates per financial alert",
        size=12,
        weight="bold",
        color=INK,
    )
    for y, (key, label) in enumerate(NAMES):
        arms = [r for g, r in out.items() if g.startswith(key + "/")]
        a, b = (
            sum(x[view]["lookup"] for x in arms)
            for view in ("all_numeric_edits", "crossings_only")
        )
        ax.plot((a, b), (y, y), color="#BFCCC8", lw=2, zorder=1)
        ax.scatter(a, y, s=40, color=TEAL, zorder=2)
        ax.scatter(b, y, s=40, color=ORANGE, zorder=2)
        ax.annotate(
            str(a),
            (a, y),
            xytext=(-7, 0),
            textcoords="offset points",
            ha="right",
            va="center",
            color=TEAL,
            size=9,
        )
        ax.annotate(
            str(b),
            (b, y),
            xytext=(7, 0),
            textcoords="offset points",
            ha="left",
            va="center",
            color=ORANGE,
            size=9,
        )
    ax.set_xscale("log")
    ax.set_xlim(5, 700)
    ax.set_ylim(4.55, -0.55)
    ax.set_xticks([5, 10, 25, 50, 100, 250, 500])
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.set_yticks(range(len(NAMES)), [label for _, label in NAMES])
    ax.tick_params(axis="y", length=0, pad=8, labelcolor=INK)
    ax.tick_params(axis="x", colors=MUTED, which="both", length=0)
    ax.set_xlabel("Paid current-flag lookups (log scale)", labelpad=6, color=MUTED)
    ax.grid(axis="x", which="major", color="#E3EAE7", lw=0.7)
    ax.set_axisbelow(True)
    for sp in ax.spines.values():
        sp.set_visible(False)
    legend = [
        Line2D([], [], marker="o", linestyle="", color=color, label=label)
        for color, label in ((TEAL, "All numeric revisions"), (ORANGE, "Crossings only"))
    ]
    fig.legend(
        handles=legend,
        loc="lower center",
        bbox_to_anchor=(0.725, 0.062),
        frameon=False,
        ncol=2,
        handletextpad=0.25,
    )
    fig.text(
        0.49,
        0.038,
        "CPI and industrial production vintages. Both policies make zero errors.",
        size=9,
        color=MUTED,
    )
    fig.savefig(PNG, dpi=170, facecolor="white")
    fig.savefig(
        PDF, facecolor="white", metadata={"CreationDate": None, "ModDate": None}
    )
    plt.close(fig)


if __name__ == "__main__":
    run()
