"""Plot how normal evidence purchases supersede a paid audit in paired replay."""

from statistics import median

import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

from vintage_receipt_audit_value_pair import OUT
from vintage_receipt_audit_value_experiment import files


def main():
    pairs = files.load(OUT)["profiles"]
    runs = [row for profile in pairs.values() for row in profile["decision_value"]["rows"]]
    horizon = pairs["historical"]["decision_value"]["horizon"]
    steps = range(1, horizon + 1)
    styles = {
        "no_updates": ("Without normal feedback updates", "#AD5332", "--"),
        "incidental_updates": ("With normal feedback updates", "#245B83", "-"),
    }

    fig, ax = plt.subplots(figsize=(5.75, 3.1), layout="constrained")
    for key, (label, color, line) in styles.items():
        values = [100 * median(r[key]["prior_gaps"][i - 1] for r in runs) for i in steps]
        ax.plot(steps, values, label=label, color=color, linestyle=line, linewidth=2)
    ax.set(xlabel="Tasks since the audit", ylabel="Median paired posterior gap\n(percentage points)",
           xlim=(1, horizon), ylim=(0, 26))
    ax.set_xticks((1, 4, 8, 12, 16))
    ax.yaxis.set_major_locator(MultipleLocator(5))
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.22)
    ax.legend(loc="upper right", frameon=False, fontsize=8.5)
    ax.text(0.97, 0.57, f"{len(runs)} paired audits", transform=ax.transAxes,
            ha="right", fontsize=8.5, color="#333333")
    fig.savefig(OUT.with_name("vintage_receipt_audit_posterior_gap.pdf"))


if __name__ == "__main__":
    main()
