"""Render the switchback replay across release dates."""

from itertools import accumulate
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


def render():
    folder = Path(__file__).resolve().parent / "native_route_results"
    rows = json.loads((folder / "vintage_receipt_feedback_calibration_summary.json").read_text())["profiles"]["switchback"]
    releases = range(1, len(rows["static"]["releases"]) + 1)
    reference = [r["objective"] for r in rows["static"]["releases"]]
    methods = {
        "static": ("Frozen prior", "#505862"),
        "recent": ("Recent paid logs", "#007872"),
        "deepseek_repaired": ("DeepSeek, pre-decision audit", "#9F4D1A"),
    }
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.right": False, "axes.spines.top": False})
    fig, (cost, probability) = plt.subplots(2, 1, figsize=(7.4, 5.1), sharex=True, layout="constrained")
    for ax in (cost, probability):
        ax.axvspan(7.5, 15.5, color="#E8EDF2", alpha=0.9, zorder=0)
        ax.grid(axis="y", alpha=0.23)
        ax.set_xlim(1, 23)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=11))
    for key, (label, color) in methods.items():
        actual = [r["objective"] for r in rows[key]["releases"]]
        delta = accumulate(a - b for a, b in zip(actual, reference, strict=True))
        staleness = [1 - sum(g["weight"] * g["match"][1] for g in t) for t in rows[key]["prior_by_release"]]
        cost.plot(releases, list(delta), label=label, color=color, lw=2.15)
        probability.plot(releases, staleness, color=color, lw=2.15)
    cost.set_ylabel("Cumulative excess objective\n(fees + unresolved penalty)")
    cost.legend(frameon=False, loc="lower left", fontsize=8.5)
    cost.set_title("Calibration through a temporary change in receipt validity", loc="left", pad=10)
    probability.set_ylabel("Estimated staleness\nolder receipts")
    probability.set_xlabel("Release")
    probability.text(11.5, 0.98, "Coordinated revocation", transform=probability.get_xaxis_transform(),
                     ha="center", va="top", fontsize=8.5, color="#46576A")
    fig.savefig(folder / "vintage_receipt_feedback_switchback.pdf",
                metadata={"Title": "Closed-loop receipt calibration", "CreationDate": None, "ModDate": None})
    plt.close(fig)


if __name__ == "__main__":
    render()
