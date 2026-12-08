"""Show why improving a queue cost forecast can worsen deployment."""

import matplotlib.pyplot as plt
import numpy as np

from vintage_queue_transport_diagnostic import OUT, study


def main():
    panels = study.files.load(OUT)["profiles"]
    labels = ("Recent", "Public shape", "One forecast", "Three profiles", "Five profiles", "Shuffled")
    arms = ("recent", "geometry", "gain", "ordinary_response", "response", "scrambled")
    fig, (error, decision) = plt.subplots(2, 1, figsize=(7.3, 4.8), layout="constrained", sharex=True)
    x = np.arange(len(arms))
    settings = (
        ("edgar/late", "Late log export", "#275C79", -0.17),
        ("edgar/early", "Early log export", "#B76A4B", 0.17),
    )
    for panel, label, color, offset in settings:
        totals = panels[panel]["totals"]
        mae = [totals[a]["absolute_error"] / totals[a]["predicted"] for a in arms]
        regret = [totals[a]["shadow_savings"] for a in arms]
        error.bar(x + offset, mae, width=0.31, label=label, color=color)
        decision.bar(x + offset, regret, width=0.31, color=color)
    error.set_ylabel("Mean absolute error")
    error.legend(frameon=False, loc="upper right", ncol=2)
    error.set_ylim(0, 6.3)
    decision.set_ylabel("Savings over FIFO\nusing the same history")
    decision.axhline(0, color="#555555", linewidth=0.8)
    decision.set_xticks(x, labels)
    for axis in (error, decision):
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", linewidth=0.6, alpha=0.28)
        axis.set_axisbelow(True)
    fig.savefig(OUT.with_name("vintage_queue_transport_error_and_cost.pdf"))


if __name__ == "__main__":
    main()
