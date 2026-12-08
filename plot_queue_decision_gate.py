"""Show the cost tradeoff between wrongful deployment and missed savings."""

from collections import Counter

import matplotlib.pyplot as plt
import numpy as np

import vintage_queue_decision_gate_experiment as study
import vintage_queue_decision_gate_direct as direct
import vintage_queue_decision_gate_diagnostic as matched


def main():
    held = study.files.load(study.SUMMARY)["profiles"]
    approaches = ("absolute", "decision", "decision_double_downside")
    labels = ("Absolute error", "Decision loss", "Double downside")
    x = np.arange(len(approaches))
    wrong = [sum(panel[a]["wrong_enable_cost"] for panel in held.values()) for a in approaches]
    missed = [sum(panel[a]["missed_gain"] for panel in held.values()) for a in approaches]
    fig, (gate, receipts) = plt.subplots(1, 2, figsize=(8.7, 3.3), layout="constrained")
    gate.bar(x, wrong, color="#A85D43", label="Wrongful reorder")
    gate.bar(x, missed, bottom=wrong, color="#487892", label="Missed savings")
    gate.set_xticks(x, labels, rotation=15, ha="right")
    gate.set_ylabel("Realized decision regret")
    gate.set_ylim(0, 440)
    gate.legend(loc="upper left", frameon=False, fontsize=8.5)

    evidence = study.files.load(matched.OUT)["profiles"]
    costs = Counter()
    for report in evidence.values():
        for arm in ("entropy", "value", "value_half_price", "value_quarter_price"):
            costs[arm] += report["methods"][arm].get("net", 0)
    costs["direct"] = sum(r["targeted"].get("net", 0) for r in study.files.load(direct.OUT)["profiles"].values())
    names = ("entropy", "value", "value_half_price", "value_quarter_price", "direct")
    labels = ("Entropy", "Side value", "Side value, half price", "Side value, quarter price", "First disagreement")
    vals = [costs[name] for name in names]
    receipts.barh(labels, vals, color=["#487892" if x >= 0 else "#A85D43" for x in vals])
    receipts.invert_yaxis()
    receipts.axvline(0, linewidth=0.8, color="#444444")
    receipts.set_xlabel("Matched receipt savings after fees")
    for axis in (gate, receipts):
        axis.spines[["top", "right"]].set_visible(False)
    fig.savefig(study.SUMMARY.with_name("vintage_queue_decision_gate_tradeoff.pdf"))


if __name__ == "__main__":
    main()
