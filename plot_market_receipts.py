"""Observed missed uncertainty and universal validity in a two-book verification harness."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
import numpy as np

import market_counterfactual as cf
import market_receipt_agent as agent
import plot_receipt_migration as style

PNG = cf.data.RESULTS / "market_receipt_figure.png"
PDF = cf.data.RESULTS / "market_receipt_figure.pdf"


def run():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.unicode_minus": False,
            "pdf.fonttype": 42,
        }
    )
    scores = cf.files.load(agent.OUT)["baselines"]
    fig = plt.figure(figsize=(11.7, 5.2))
    fig.text(
        0.05,
        0.92,
        "When do two possible books reveal missing information?",
        weight="bold",
        size=18,
        color=style.INK,
    )
    fig.text(
        0.05,
        0.85,
        "117,424 partial-book observations from five Nasdaq instruments after noon, 21 June 2012.",
        color=style.MUTED,
        size=10,
    )
    fig.text(
        0.05,
        0.755,
        "Does trusting one completion expose every error?",
        weight="bold",
        size=11,
        color=style.INK,
    )
    ax = fig.add_axes([0.055, 0.20, 0.47, 0.46])
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    ax.text(0, 0.97, "Post-event query", color=style.MUTED, size=9)
    ax.text(0.72, 0.97, "Read required", ha="right", color=style.MUTED, size=9)
    ax.text(0.98, 0.97, "Wrong if trusted", ha="right", color=style.MUTED, size=9)
    family = (
        ("spread", "Quoted spread"),
        ("weighted", "Queue-weighted midpoint"),
        ("depth", "Two-level volume"),
        ("flow", "Order-flow increment"),
    )
    for i, (t, label) in enumerate(family):
        y = 0.79 - i * 0.20
        r = agent.total(scores[f"{t}/never"], "final")
        ax.plot([0, 1], [y - 0.065, y - 0.065], lw=0.7, color="#DDE4E2")
        ax.text(0, y, label, color=style.INK, size=10)
        ax.text(
            0.72, y, f"{r['necessary']:,}", ha="right", color=style.TEAL, weight="bold"
        )
        ax.text(
            0.98, y, f"{r['wrong']:,}", ha="right", color=style.ORANGE, weight="bold"
        )
    fig.text(
        0.055,
        0.12,
        "One completion places omitted queues one cent apart with 100 shares.",
        size=9,
        color=style.MUTED,
    )
    fig.text(
        0.60,
        0.755,
        "Which second books separate all four queries?",
        weight="bold",
        size=11,
        color=style.INK,
    )
    grid = np.array(
        [
            [
                0 if cf.universal((g, s)) else (1 if g == 1 else (2 if s == 100 else 3))
                for g in range(1, 11)
            ]
            for s in range(1, 301)
        ]
    )
    pane = fig.add_axes([0.66, 0.22, 0.29, 0.44])
    pane.imshow(
        grid,
        origin="lower",
        aspect="auto",
        interpolation="nearest",
        extent=(0.5, 10.5, 0.5, 300.5),
        cmap=ListedColormap(("#9BD3BD", "#E6D5C7", "#344B48", "#EEC2A4")),
        vmin=0,
        vmax=3,
    )
    pane.set(
        xticks=(1, 2, 4, 6, 8, 10),
        yticks=(1, 50, 100, 150, 200, 250, 300),
        xlabel="Hidden price gap (cents)",
        ylabel="Shares per hidden level",
    )
    pane.tick_params(length=0, pad=4, colors=style.MUTED)
    for spine in pane.spines.values():
        spine.set_visible(False)
    pane.text(
        6, 47, "Universal", ha="center", va="center", color=style.INK, weight="bold"
    )
    pane.text(
        6,
        187,
        "Weighted prices\ncan coincide",
        ha="center",
        va="center",
        color=style.INK,
    )
    for y, c in ((50, style.TEAL), (200, style.ORANGE)):
        pane.scatter(
            [2],
            [y],
            s=48,
            marker="o",
            edgecolor="white",
            linewidth=1.2,
            color=c,
            zorder=3,
        )
    fig.legend(
        handles=[
            Line2D([], [], marker="o", linestyle="", color=c, label=lab)
            for c, lab in ((style.TEAL, "(2, 50)"), (style.ORANGE, "(2, 200)"))
        ],
        frameon=False,
        ncol=2,
        loc="lower center",
        bbox_to_anchor=(0.80, 0.045),
        handletextpad=0.25,
    )
    fig.savefig(PNG, dpi=160, facecolor="white")
    fig.savefig(
        PDF, facecolor="white", metadata={"CreationDate": None, "ModDate": None}
    )
    plt.close(fig)


if __name__ == "__main__":
    run()
