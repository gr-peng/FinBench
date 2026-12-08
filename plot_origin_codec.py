"""Compare frozen evidence memories on the announced and withheld audit windows."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter

import market_origin_unseen_calls as study

PNG = study.mem.RESULTS / "origin_codec_figure.png"
PDF = study.mem.RESULTS / "origin_codec_figure.pdf"


def run():
    scores = study.mem.data.files.load(study.OUT)["methods"]
    order = (
        ("physical/physical_quarter", "Current ID time + its quarter-hour flag"),
        ("root/root_quarter", "Family time + its quarter-hour flag"),
        ("root/equal", "Family time + equality bit"),
        ("four_bits", "4-bit encoding of announced questions"),
        ("two_timestamps", "Both source timestamps"),
    )
    n = scores["four_bits"]["announced"]["total"]["requests"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.2, 4.05), sharey=True)
    fig.subplots_adjust(top=0.73, left=0.31, right=0.97, wspace=0.18, bottom=0.19)
    fig.text(
        0.04,
        0.94,
        "Can a compact order record answer a new audit question?",
        fontsize=15,
        weight="bold",
        va="top",
    )
    fig.text(
        0.04,
        0.84,
        f"{n:,} paired requests per panel across two held exchange files. All five methods verify every emitted answer.",
        fontsize=9.5,
        color="#414d55",
    )
    for ax, panel, title, color in (
        (left, "announced", "Announced cutoffs", "#789499"),
        (right, "withheld", "Previously unseen cutoffs", "#176c67"),
    ):
        for i, (name, _) in enumerate(order):
            x = scores[name][panel]["total"].get("reads",0)
            ax.hlines(i, 0, x, color="#dce4e4", linewidth=2)
            ax.scatter(x, i, s=36, color=color, zorder=3)
            ax.annotate(
                f"{x:,}",
                (x, i),
                xytext=(5, 0),
                textcoords="offset points",
                va="center",
                fontsize=8.5,
            )
        ax.set_xscale("symlog", linthresh=1)
        ax.set_xlim(-0.12, max(n * 2, 100))
        ax.xaxis.set_major_locator(FixedLocator([0, 10, 1000, 100000]))
        ax.xaxis.set_major_formatter(
            FuncFormatter(
                lambda v, _: {0: "0", 10: "10", 1000: "1k", 100000: "100k"}.get(v, "")
            )
        )
        ax.set_title(title, loc="left", fontsize=10.5, weight="bold")
        ax.tick_params(length=0, labelsize=9)
        ax.grid(axis="x", color="#e9ecec", linewidth=0.6)
        ax.spines[["left", "right", "top"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.set_xlabel("Additional source reads", fontsize=9)
    left.set_yticks(range(len(order)), [label for _, label in order])
    left.set_ylim(len(order) - 0.55, -0.4)
    fig.savefig(PNG, dpi=145, facecolor="white")
    fig.savefig(
        PDF, facecolor="white", metadata={"CreationDate": None, "ModDate": None}
    )
    plt.close(fig)


if __name__ == "__main__":
    run()
