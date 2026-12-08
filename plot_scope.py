"""Export the scope, replay and continual-deployment metrics for the research log."""

import json
import os
import tempfile

from scope_bench import OUT


def plot():
    with tempfile.TemporaryDirectory(prefix="scope-plot-") as cache:
        os.environ.setdefault("MPLCONFIGDIR", cache)
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        cohort = json.loads((OUT / "summary.json").read_text())["results"]
        streams = json.loads((OUT / "stream_summary.json").read_text())
        fig, (left, right) = plt.subplots(1, 2, figsize=(11, 5.3), layout="constrained")
        policy = [
            ("Active Flash", "flash_active"),
            ("Fixed single-stream replays + Flash", "flash_fixed"),
            ("Information gain + raw evidence + Flash", "flash_information"),
            ("Information gain + compact evidence + Flash", "flash_compact"),
            ("Information-gain reference", "information_gain"),
        ]
        if "holdout-10-flash_guarded-b2" in cohort:
            policy.insert(4, ("Verified Flash decisions", "flash_guarded"))
        for label, method in policy:
            vals = []
            for b in (1, 2):
                row = cohort[f"holdout-10-{method}-b{b}"]
                vals.append(100 * row["exact"] / row["cases"])
            left.plot((1, 2), vals, marker="o", markersize=4, label=label)
        if "holdout-10-flash_annotated-b2" in cohort:
            row = cohort["holdout-10-flash_annotated-b2"]
            left.scatter(
                [2],
                [100 * row["exact"] / row["cases"]],
                marker="D",
                s=28,
                zorder=5,
                label="Raw and structured evidence + Flash",
            )
        left.set(
            title="A  All streams correct after one update",
            xlabel="Maximum replay API calls",
            ylabel="Exact recovery (%)",
            xticks=[1, 2],
            ylim=(0, 104),
        )
        left.axhline(25, color="0.6", linestyle="--", linewidth=0.8)
        left.legend(
            frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2
        )
        for label, method in (
            ("Fresh diagnosis", "information_gain"),
            ("Reuse certified scope", "certified_memory"),
            ("Revalidate every time", "revalidated_memory"),
            ("Periodic revalidation", "periodic_memory"),
        ):
            vals = []
            for b in (0, 2, 4, 8):
                x = streams[f"{method}-budget{b}-seeds12"]["scope_moves_random"]
                vals.append(100 * x["exact"] / x["rounds"])
            right.plot((0, 2, 4, 8), vals, marker="o", markersize=4, label=label)
        right.set(
            title="B  Repeated deployment when scope changes",
            xlabel="Replay calls per eight-round stream",
            ylabel="Rounds with all streams correct (%)",
            xticks=[0, 2, 4, 8],
            ylim=(0, 104),
        )
        right.legend(
            frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2
        )
        for panel in (left, right):
            panel.spines[["top", "right"]].set_visible(False)
        fig.savefig(OUT / "scope_experiments.png", dpi=185)
        fig.savefig(OUT / "scope_experiments.pdf", metadata={"CreationDate": None, "ModDate": None})
        plt.close(fig)


if __name__ == "__main__":
    plot()
