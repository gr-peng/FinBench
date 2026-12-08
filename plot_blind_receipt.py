"""Plot paired comparisons at the same two-replay budget."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

import quantlib_calendar_data as files
import receipt_forgetting_bench as breadth
import receipt_stream_bench as sec

PNG = sec.OUT.parent / "blind_receipt_figure.png"
PDF = sec.OUT.parent / "blind_receipt_figure.pdf"


def run():
    sec_data = files.load(sec.OUT)["methods"]
    macro = files.load(breadth.OUT)["methods"]
    regimes = ("stationary", "switch", "shuffled")
    panels = (
        (
            sec_data,
            "realizable/{}/2/tokens/{}",
            ("reset", "rolling4", "retain"),
            ("Reset", "Last 4 releases", "All releases"),
            "A   Financial statement shares",
            581,
        ),
        (
            macro,
            "realizable/{}/{}",
            ("full_reset", "no_forgetting", "hazard_mixture"),
            ("Reset", "All releases", "Learn forgetting rate"),
            "B   Macroeconomic breadth",
            552,
        ),
    )
    with plt.rc_context(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "pdf.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
        }
    ):
        fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.0), sharey=True)
        fig.subplots_adjust(left=0.075, right=0.99, top=0.72, bottom=0.19, wspace=0.14)
        for ax, (dataset, key, names, labels, title, total) in zip(
            axes, panels, strict=True
        ):
            x = np.arange(3)
            palette = {
                "reset": "#778899",
                "full_reset": "#778899",
                "rolling4": "#637FAA",
                "retain": "#D29245",
                "no_forgetting": "#D29245",
                "hazard_mixture": "#267A71",
            }
            for j, (name, label) in enumerate(zip(names, labels, strict=True)):
                measures = [dataset[key.format(r, name)] for r in regimes]
                if any(m["reachable"] != total for m in measures):
                    raise ValueError("Unexpected denominator in figure")
                vals = [m["certified"] / total for m in measures]
                bars = ax.bar(
                    x + (j - 1) * 0.245,
                    vals,
                    width=0.225,
                    color=palette[name],
                    label=label,
                    zorder=3,
                )
                ax.bar_label(
                    bars,
                    labels=[str(m["certified"]) for m in measures],
                    padding=2,
                    fontsize=8,
                )
            ax.set_title(title, loc="left", fontsize=14, fontweight="bold", pad=46)
            ax.text(
                0,
                1.155,
                f"{total} reachable certificates per schedule",
                transform=ax.transAxes,
                color="#455461",
                fontsize=10,
            )
            ax.legend(
                loc="lower left",
                bbox_to_anchor=(-0.02, 1.0),
                ncol=3,
                frameon=False,
                fontsize=8.5,
                handlelength=1.1,
                columnspacing=1,
            )
            ax.set_xticks(x, ("Persistent", "One switch", "Shuffled"))
            ax.set_ylim(0, 1.10)
            ax.set_yticks(np.linspace(0, 1, 6))
            ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
            ax.tick_params(axis="both", length=0, pad=4)
            ax.grid(axis="y", color="#dce2e4", linewidth=0.65, zorder=0)
            ax.set_axisbelow(True)
        axes[0].set_ylabel("Reachable certificates found")
        fig.text(
            0.075,
            0.045,
            "Two paid replays per release. Labels give counts. Writer schedules are controlled interventions.",
            color="#455461",
            fontsize=9,
        )
        fig.savefig(PNG, dpi=175, metadata={"Software": "Matplotlib"})
        fig.savefig(
            PDF,
            metadata={
                "CreationDate": None,
                "ModDate": None,
                "Creator": "Financial harness benchmark",
            },
        )
        plt.close(fig)


if __name__ == "__main__":
    run()
