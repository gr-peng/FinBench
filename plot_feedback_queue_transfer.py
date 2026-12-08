"""Compare model-implied queue savings with actual paired costs."""

import matplotlib.pyplot as plt
import numpy as np

from vintage_feedback_queue_ablation import OUT, study


def main():
    rows = study.files.load(OUT)["expected_and_realized_savings"]
    labels = ("Historical\nrevisions", "Coordinated\nrevocation", "Dispersed\nrevocation", "EDGAR\ntransfer")
    conditions = ("historical", "coordinated", "dispersed", "edgar")
    panels = [rows[f"{name}/elastic"] for name in conditions]
    positions = np.arange(len(panels))
    fig, ax = plt.subplots(figsize=(6.2, 3.2), layout="constrained")
    for key, label, color, shift in (
        ("predicted", "Model forecast", "#9BB3C7", -0.17),
        ("realized", "Paired replay", "#1D5579", 0.17),
    ):
        savings = [r[key] / len(r["rows"]) for r in panels]
        ax.bar(positions + shift, savings, width=0.31, color=color, label=label)
    ax.axhline(0, color="#3D4750", linewidth=0.8)
    ax.set_xticks(positions, labels)
    ax.set(ylabel="Cost units saved per batch\nrelative to fixed order", ylim=(-1.9, 6.9))
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", zorder=0, alpha=0.22)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper right", fontsize=8.5)
    fig.savefig(OUT.with_name("vintage_feedback_queue_transfer.pdf"))


if __name__ == "__main__":
    main()
