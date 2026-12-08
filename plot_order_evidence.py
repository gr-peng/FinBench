"""Show the cost of a legacy record and the false equality missed by natural arrivals."""

from collections import Counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import market_origin_callers as callers
import market_origin_memory as mem

PNG = mem.RESULTS / "origin_evidence_figure.png"
PDF = mem.RESULTS / "origin_evidence_figure.pdf"


def run():
    panel = mem.data.files.load(callers.OUT)["methods"]
    stream = mem.data.files.load(mem.OUT)["models"]
    labels = ("Last answer", "Physical time", "Family time", "Two times")
    methods = ("proof/bit", "synth/physical", "synth/root", "proof/two_timestamps")
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(10.4, 4.25), gridspec_kw={"width_ratios": [1.24, 1]}
    )
    fig.subplots_adjust(left=0.145, bottom=0.27, right=0.975, top=0.78, wspace=0.48)
    fig.suptitle(
        "What can an execution agent reuse when the audit question changes?",
        x=0.045,
        ha="left",
        y=0.98,
        size=15,
        weight="bold",
    )
    for ax in (left, right):
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="both", length=0, labelsize=9)
        ax.grid(axis="x", color="#e0e4e9", linewidth=0.7)
        ax.set_axisbelow(True)
    for origin, offset, color, title in (
        ("cold", -0.16, "#126e6a", "New schema from first read"),
        ("legacy", 0.16, "#9f6846", "Initial record holds old answer"),
    ):
        rates = []
        for method in methods:
            rows = stream[method]["workloads"]["mixed"][origin]["by_cohort"].values()
            counts = Counter()
            for r in rows:
                counts.update(r)
            rates.append(
                100 * counts["known_followup_reads"] / counts["known_followups"]
            )
        left.barh(
            [i + offset for i in range(4)], rates, height=0.29, color=color, label=title
        )
    left.set(
        yticks=range(4),
        yticklabels=labels,
        xlim=(0, 100),
        xlabel="Repeat requests requiring another read (%)",
    )
    left.invert_yaxis()
    left.set_title(
        "2,548 later fills of an already seen order",
        loc="left",
        size=10.5,
        weight="bold",
        pad=9,
    )
    left.legend(
        frameon=False, fontsize=8, loc="lower center", bbox_to_anchor=(0.51, -0.35)
    )
    named = ("quarter", "one_second", "thirty_seconds")
    baselines = panel["relation/control/equal"]["initials"]["cold"]["by_venue"]
    y = (0, 1, 2)
    previous = [0] * 3
    for venue, color in (("BX", "#126e6a"), ("PSX", "#80aeb2")):
        wrong = [baselines[venue]["lineage/" + n]["wrong"] for n in named]
        right.barh(y, wrong, left=previous, height=0.48, color=color, label=venue)
        previous = [a + b for a, b in zip(previous, wrong)]
    for i, n in enumerate(previous):
        right.text(n + 0.4, i, str(n), va="center", fontsize=9)
    right.set(
        yticks=y,
        yticklabels=("Quarter hour", "Last second", "Last 30 seconds"),
        xlim=(0, 24),
        xlabel="Errors from assuming equal timestamps",
    )
    right.invert_yaxis()
    right.set_title(
        "13,831 orders, three cutoffs per caller",
        loc="left",
        size=10.5,
        weight="bold",
        pad=9,
    )
    right.legend(
        frameon=False,
        fontsize=8,
        ncol=2,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.35),
    )
    fig.savefig(PNG, dpi=145, facecolor="white")
    fig.savefig(
        PDF, facecolor="white", metadata={"CreationDate": None, "ModDate": None}
    )
    plt.close(fig)


if __name__ == "__main__":
    run()
