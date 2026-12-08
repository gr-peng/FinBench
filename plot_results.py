"""Plot the measured recovery/regression trade-off and the scope-only intervention."""

import json
import os
import tempfile

from benchmark import ROOT


def main():
    with tempfile.TemporaryDirectory(prefix="financial-harness-figure-") as cache:
        os.environ.setdefault("MPLCONFIGDIR", cache)
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        folder = ROOT / "results"
        scores = json.loads((folder / "scores.json").read_text())["policies"]
        changes = json.loads((folder / "ablations.json").read_text())["model_probe"]
        fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained")
        labels = ["Blind", "With evidence", "Evidence, scope limited"]
        metrics = [
            scores["model_blind"]["overall"],
            scores["model_probe"]["overall"],
            changes["scope_only"]["overall"],
        ]
        colors = ["#226478", "#ba5539"]
        for ix, (key, label) in enumerate(
            [("repaired", "Errors repaired"), ("damaged", "New regressions")]
        ):
            bars = a.barh(
                [j + (ix - 0.5) * 0.34 for j in range(3)],
                [v[key] for v in metrics],
                height=0.31,
                color=colors[ix],
                label=label,
            )
            a.bar_label(bars, padding=3, fontsize=9)
        a.set(yticks=range(3), yticklabels=labels, xlim=(0, 278), xlabel="Queries")
        a.invert_yaxis()
        a.legend(
            frameon=False, loc="lower center", bbox_to_anchor=(0.55, -0.38), ncol=2, fontsize=9
        )
        a.set_title("A   Repair and collateral damage", loc="left", fontweight="bold")
        for i, (key, label) in enumerate(
            [("as_committed", "As committed"), ("scope_only", "Scope limited")]
        ):
            actual = changes[key]
            rates = [
                100 * actual["overall"]["ok"] / actual["overall"]["n"],
                100
                * actual["other_adapter_shared_fault"]["ok"]
                / actual["other_adapter_shared_fault"]["n"],
            ]
            bars = b.bar(
                [j + (i - 0.5) * 0.34 for j in range(2)],
                rates,
                0.31,
                label=label,
                color=["#436789", "#79a08b"][i],
            )
            b.bar_label(bars, fmt="%.1f", padding=2, fontsize=9)
        b.set(
            xticks=[0, 1],
            xticklabels=[
                "Main cohort\n1,184 queries",
                "Shared fault in another\nadapter, 96 queries",
            ],
            ylim=(0, 111),
            ylabel="Correct with valid evidence (%)",
        )
        b.set_title("B   Replaying the same edits", loc="left", fontweight="bold")
        b.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.38), ncol=2, fontsize=9)
        for ax in (a, b):
            ax.spines[["top", "right"]].set_visible(False)
        fig.suptitle("GPT-4o-mini harness updates", fontsize=15, fontweight="bold")
        fig.savefig(folder / "scope_effect.png", dpi=170, bbox_inches="tight")
        plt.close(fig)


if __name__ == "__main__":
    main()
