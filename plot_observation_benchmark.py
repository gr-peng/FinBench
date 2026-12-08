"""Draw the fully executed corporate ranking and matched-budget calibration experiments."""

import statistics

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import rank_world_induction as primary
import rank_world_robustness as robust
from quantlib_calendar_data import load

OUT = primary.OUT.parent / "observation_benchmark.pdf"
BLUE = "#22638a"
ORANGE = "#b95324"


def plot():
    real = load(primary.OUT)["methods"]
    stress = load(robust.OUT)
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.1, 4.15))
    fig.subplots_adjust(left=0.165, right=0.975, bottom=0.22, top=0.82, wspace=0.88)
    plt.rcParams["pdf.fonttype"] = 42
    labels = [
        ("Flash, two revisions", "flash_paired_two_updates"),
        ("Edit log only", "never_read_log"),
        ("Conservative rule", "pivot_gate"),
        ("Multi-world training", "ordinal/worlds/256"),
    ]
    for i, (_, method) in enumerate(labels):
        row = real[method]
        for delta, key, color in (
            (-0.13, "strict_correct", BLUE),
            (0.13, "after_read_correct", ORANGE),
        ):
            value = row["n"] - row[key]
            ax.scatter(value, i + delta, s=43, c=color, zorder=3)
            ax.text(value + 14, i + delta, f"{value:,}", fontsize=8, va="center")
    ax.set_yticks(range(len(labels)), [label for label, _ in labels])
    ax.set_ylim(3.6, -0.55)
    ax.set_xlim(-25, 620)
    ax.set_xlabel("Errors across 9,552 real filing queries")
    ax.set_title(
        "A    Evidence and delivered answers",
        loc="left",
        fontweight="bold",
        fontsize=11,
        pad=14,
    )

    def dots(colors):
        return [
            Line2D([], [], color=c, marker="o", linestyle="", markersize=6)
            for c in colors
        ]

    ax.legend(
        dots([BLUE, ORANGE]),
        ["Evidence decision", "Delivered answer"],
        loc="upper left",
        bbox_to_anchor=(-0.06, -0.21),
        borderaxespad=0,
        frameon=False,
        ncol=2,
        fontsize=8,
        handletextpad=0.2,
    )
    methods = (
        ("Multi-world\n256 inputs", "paired"),
        ("Single-world\n256 inputs", "one_same_groups"),
        ("Single-world\nmatched executions", "one_same_executions"),
    )
    for i, (_, method) in enumerate(methods):
        for shift, panel, color in (
            (-0.15, "sec_reanalysis", BLUE),
            (0.15, "synthetic_stress", ORANGE),
        ):
            points = [stress[panel][f"{method}/{s:02d}"] for s in range(12)]
            errors = [1000 * (p["n"] - p["strict_correct"]) / p["n"] for p in points]
            y = [i + shift + (j - 5.5) * 0.011 for j in range(12)]
            bx.scatter(errors, y, s=16, c=color, alpha=0.55, zorder=2, linewidths=0)
            center = statistics.median(errors)
            bx.plot(
                [center, center],
                [i + shift - 0.09, i + shift + 0.09],
                c=color,
                lw=2.3,
                zorder=3,
            )
    bx.set_yticks(range(len(methods)), [a for a, _ in methods])
    bx.set_ylim(2.55, -0.55)
    bx.set_xscale("symlog", linthresh=1)
    bx.set_xlim(-0.3, 200)
    bx.set_xticks([0, 1, 5, 20, 100], ["0", "1", "5", "20", "100"])
    bx.set_xlabel("Evidence decision errors per 1,000 queries")
    bx.set_title(
        "B    Twelve training seeds", loc="left", fontweight="bold", fontsize=11, pad=14
    )
    bx.legend(
        dots([BLUE, ORANGE]),
        ["Real filings", "Synthetic stress"],
        loc="upper left",
        bbox_to_anchor=(-0.06, -0.21),
        borderaxespad=0,
        frameon=False,
        ncol=2,
        fontsize=8,
        handletextpad=0.2,
    )
    for axis in (ax, bx):
        axis.spines[["top", "right", "left"]].set_visible(False)
        axis.tick_params(axis="y", length=0, pad=8, labelsize=9)
        axis.tick_params(axis="x", labelsize=8)
        axis.grid(axis="x", linewidth=0.6, color="#d7dde0")
        axis.set_axisbelow(True)
    fig.savefig(
        OUT,
        format="pdf",
        metadata={
            "Title": "Evidence decisions for persistent financial agent policies",
            "CreationDate": None,
            "ModDate": None,
        },
    )
    plt.close(fig)


if __name__ == "__main__":
    plot()
