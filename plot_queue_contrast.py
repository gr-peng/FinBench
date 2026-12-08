"""Plot the measured cost and resolution of matched counterfactual audits."""

from collections import Counter

import matplotlib.pyplot as plt

from vintage_queue_contrast_ablation import OUT, study


def main():
    matched = study.files.load(OUT)["contrasts"]
    totals = {arm: Counter() for arm in ("receipt_only", "bills", "targeted", "random")}
    for panel, results in matched.items():
        if panel.endswith("/elastic"):
            for name, data in results["totals"].items():
                totals[name].update(data)
    labels = {
        "receipt_only": ("Exported receipts", "#688195"),
        "bills": ("Receipts and bills", "#366989"),
        "targeted": ("Targeted audit", "#215C4C"),
        "random": ("Random audit", "#9B553A"),
    }
    figure, (ax, widths) = plt.subplots(1, 2, figsize=(8.1, 3.1), layout="constrained")
    for key, (label, color) in labels.items():
        t = totals[key]
        ax.scatter(t["fee"], t["resolved"], s=45, color=color, zorder=3)
        offset = (-7, 7) if key == "random" else (7, 7)
        ax.annotate(label, (t["fee"], t["resolved"]), xytext=offset, textcoords="offset points",
                    ha="right" if key == "random" else "left", fontsize=8)
    ax.set(xlabel="Total spent on additional receipts", ylabel="Batches with resolved direction",
           xlim=(-8, 200), ylim=(14, 125))
    ax.grid(axis="y", linewidth=0.6, alpha=0.3)
    last = tuple(labels)
    widths.barh([labels[k][0] for k in last],
                [totals[k]["width"] / totals[k]["jobs"] for k in last],
                color=[labels[k][1] for k in last])
    widths.invert_yaxis()
    widths.set(xlabel="Mean width of savings interval")
    for panel in (ax, widths):
        panel.spines[["top", "right"]].set_visible(False)
    figure.savefig(OUT.with_name("vintage_queue_contrast_information.pdf"))


if __name__ == "__main__":
    main()
