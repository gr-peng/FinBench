"""Render finite memory sufficiency and matched reader repairs from frozen experimental results."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

import macro_reader_replication as replication
import quantlib_calendar_data as files
import receipt_collision as collision

PNG = collision.OUT.parent / "receipt_design_figure.png"
PDF = collision.OUT.parent / "receipt_design_figure.pdf"


def run():
    rank = files.load(collision.OUT)["finite"]["held_out"]["scores"]
    matched = files.load(replication.OUT)["unemployment_1970_1994"]
    colors = {"ink": "#202C39", "grey": "#65778A", "teal": "#236E64", "gold": "#C18138"}
    with plt.rc_context(
        {
            "font.size": 10,
            "font.family": "DejaVu Sans",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "pdf.fonttype": 42,
        }
    ):
        fig, (ax, bx) = plt.subplots(
            1, 2, figsize=(11.8, 3.6), gridspec_kw={"width_ratios": [1, 1.22]}
        )
        fig.subplots_adjust(left=0.135, right=0.98, top=0.71, bottom=0.21, wspace=0.37)
        fig.text(0.033, 0.95, "A", fontweight="bold", size=13, color=colors["teal"])
        fig.text(
            0.062,
            0.95,
            "Does the stored evidence identify future ranks?",
            fontweight="bold",
            size=12,
            color=colors["ink"],
        )
        fig.text(
            0.033,
            0.86,
            "16,807 held-out old tables. Each test moves the cached company’s score.",
            size=9,
            color=colors["grey"],
        )
        labels = (
            "Cached score",
            "Two checksums",
            "Raw neighbors",
            "Tie-aware neighbors",
        )
        keys = ("flash/paired", "linear_moments", "raw_neighbors", "cutoff_neighbors")
        for row, key in enumerate(keys):
            s = rank[key]
            fixed = 100 * s["fixed_pairs_separated"] / s["fixed_pairs"]
            sufficient = 100 * s["worlds_with_determined_future"] / s["n"]
            ax.barh(
                row - 0.16,
                fixed,
                0.26,
                color=colors["gold"],
                label="Separates fixed pairs" if row == 0 else None,
            )
            ax.barh(
                row + 0.16,
                sufficient,
                0.26,
                color=colors["teal"],
                label="Determines every future" if row == 0 else None,
            )
            if key in ("raw_neighbors", "linear_moments"):
                ax.text(
                    sufficient + 2,
                    row + 0.16,
                    f"{sufficient:.1f}%",
                    va="center",
                    fontsize=8,
                    color=colors["teal"],
                )
        ax.set_yticks(range(len(labels)), labels)
        ax.invert_yaxis()
        ax.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
        ax.set_xlim(0, 102)
        ax.tick_params(axis="both", length=0, labelsize=9)
        ax.grid(axis="x", linewidth=0.6, color="#DFE4E7")
        ax.set_axisbelow(True)
        ax.spines["bottom"].set_visible(False)
        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.48, -0.18),
            ncol=2,
            fontsize=8,
            frameon=False,
            columnspacing=1.0,
        )
        fig.text(0.54, 0.95, "B", fontweight="bold", size=13, color=colors["teal"])
        fig.text(
            0.57,
            0.95,
            "Does one failed example repair the reader?",
            fontweight="bold",
            size=12,
            color=colors["ink"],
        )
        fig.text(
            0.54,
            0.86,
            "1,500 historical queries. Both arms in a column see the same old table.",
            size=9,
            color=colors["grey"],
        )
        bx.set(xlim=(0, 6), ylim=(0, 2))
        bx.set_xticks([i + 0.5 for i in range(6)], [str(i) for i in range(1, 7)])
        bx.set_xlabel("Development example", fontsize=9)
        bx.set_yticks([1.5, 0.5], ["Success\nfeedback", "Failure\nfeedback"])
        bx.tick_params(length=0, pad=4, labelsize=9)
        for spine in bx.spines.values():
            spine.set_visible(False)
        for i in range(6):
            for arm, y in (("success", 1), ("failure", 0)):
                record = matched["methods"][f"{i + 1}/{arm}"]
                wrong, reads = record["wrong"], record["rereads"]
                bg = (
                    "#D9EDE6"
                    if wrong == reads == 0
                    else "#F5E3D2"
                    if wrong
                    else "#E3E8EE"
                )
                bx.add_patch(
                    Rectangle(
                        (i, y), 1, 1, facecolor=bg, edgecolor="white", linewidth=2
                    )
                )
                val = f"{wrong:,}"
                if reads:
                    val += f"\n+{reads:,} R"
                bx.text(
                    i + 0.5,
                    y + 0.5,
                    val,
                    ha="center",
                    va="center",
                    fontsize=9,
                    color=colors["ink"],
                )
        fig.text(
            0.54,
            0.055,
            "Cells give wrong assertions. R counts additional reads.",
            fontsize=8.5,
            color=colors["grey"],
        )
        fig.savefig(PNG, dpi=180, facecolor="white")
        fig.savefig(
            PDF, facecolor="white", metadata={"CreationDate": None, "ModDate": None}
        )
        plt.close(fig)


if __name__ == "__main__":
    run()
