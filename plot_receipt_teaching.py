"""Show a certified order fault and held-receiver success under different teaching policies."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

import quantlib_calendar_data as files
import receipt_teaching as teaching

PNG = teaching.OUT.parent / "receipt_teaching_figure.png"
PDF = teaching.OUT.parent / "receipt_teaching_figure.pdf"


def run():
    d = files.load(teaching.OUT)
    with plt.rc_context(
        {"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42}
    ):
        fig, (left, right) = plt.subplots(
            1, 2, figsize=(11.2, 4.05), gridspec_kw={"width_ratios": [1, 1.1]}
        )
        fig.subplots_adjust(left=0.045, right=0.97, top=0.80, bottom=0.20, wspace=0.31)
        fig.text(
            0.045,
            0.91,
            "A   A single edit separates two old histories",
            size=14,
            weight="bold",
        )
        fig.text(
            0.54,
            0.91,
            "B   Which examples teach a working repair?",
            size=14,
            weight="bold",
        )
        left.set_xlim(0, 10)
        left.set_ylim(0, 5)
        left.axis("off")
        teal = "#1E776C"
        pale = "#EFF2F1"
        ink = "#26313B"
        left.text(
            0,
            4.65,
            "Both histories start with count 1 and no adjacent pair.",
            size=9,
            color=ink,
        )
        left.text(0.6, 3.84, "Old periods", size=10, weight="bold")
        left.text(5.0, 3.84, "After setting period 3 to 1", size=10, weight="bold")
        for r, (before, after, label) in enumerate(
            (((1, 0, 0), (1, 0, 1), "No"), ((0, 1, 0), (0, 1, 1), "Yes"))
        ):
            y = 2.35 - r * 1.27
            for start, row in ((0.6, before), (5.0, after)):
                for i, value in enumerate(row):
                    xx = start + i * 0.88
                    left.add_patch(
                        Rectangle(
                            (xx, y),
                            0.72,
                            0.77,
                            facecolor=teal if value else pale,
                            edgecolor="#ACC1BE",
                        )
                    )
                    left.text(
                        xx + 0.36,
                        y + 0.38,
                        str(value),
                        ha="center",
                        va="center",
                        weight="bold",
                        color="white" if value else ink,
                    )
            left.annotate(
                "",
                xy=(4.69, y + 0.38),
                xytext=(3.48, y + 0.38),
                arrowprops={"arrowstyle": "->", "color": "#506574"},
            )
            left.text(
                7.94, y + 0.38, label, va="center", size=11, weight="bold", color=ink
            )
        left.text(0.6, 0.32, "1 = above threshold", size=9, color="#4A5963")
        names = (
            "First consistent\n1 example",
            "First consistent\n2 examples",
            "Model writes\na rule",
            "Model selects\na rule",
        )
        pairs = [
            (d["controls"][f"{q}/random"], d["controls"][f"{q}/targeted"])
            for q in (1, 2)
        ]
        pairs.extend(
            (d["model"][f"random/{m}"], d["model"][f"targeted/{m}"])
            for m in ("open", "menu")
        )
        x = np.arange(4)
        for j, (legend, col) in enumerate(
            (("Random verified pair", "#8292A2"), ("Targeted pair", teal))
        ):
            values = [sum(p[j]) / len(p[j]) for p in pairs]
            bars = right.bar(
                x + (j - 0.5) * 0.38, values, 0.34, label=legend, color=col, zorder=3
            )
            right.bar_label(
                bars,
                labels=[f"{sum(p[j])}/{len(p[j])}" for p in pairs],
                padding=2,
                size=8.5,
            )
        right.set_xlim(-0.6, 3.6)
        right.set_ylim(0, 1.2)
        right.set_xticks(x, names, fontsize=8.4)
        right.set_yticks((0, 0.5, 1), ("0%", "50%", "100%"), fontsize=9)
        right.legend(
            loc="upper left",
            bbox_to_anchor=(-0.02, 1.09),
            ncols=2,
            frameon=False,
            fontsize=8.5,
            columnspacing=1,
        )
        right.grid(axis="y", linewidth=0.7, color="#D6DEDF")
        right.set_axisbelow(True)
        right.spines[["left", "top", "right"]].set_visible(False)
        right.tick_params(length=0)
        fig.text(
            0.045,
            0.055,
            "B counts curricula or model prompts that pass every binary, CPI and industrial-production test. Each shown pair proves the old writer loses information.",
            size=8.5,
            color=ink,
        )
        fig.savefig(PNG, dpi=170, metadata={"Software": "Matplotlib"})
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
