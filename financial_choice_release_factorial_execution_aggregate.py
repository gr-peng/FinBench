"""Pool independent executions while resampling the shared quote layouts."""

import argparse
from collections import Counter, defaultdict
from itertools import combinations
from random import Random

from financial_choice_release_factorial_bench import ROOT, billing, commitment, encode, save_or_check
from financial_choice_release_factorial_execution_eval import (
    MANIFEST, OUT, REPLICATION_MANIFEST, REPLICATION_OUT, SCOPES, paired_effects,
)
from financial_choice_release_factorial_market import priors_from

REPORT = ROOT / "financial_choice_release_factorial_execution_pooled.json"
FIGURE = REPORT.with_suffix(".pdf")
PLOTTED = (("delegation_without_early", "Delegation after waiting"),
           ("delegation_with_early", "Delegation with early purchase"),
           ("interaction", "Early purchase × delegation"))


def by_layout(manifest, capture):
    if capture["manifest"] != commitment(manifest):
        raise ValueError("The captured program is detached from its frozen task roster")
    markets, notices = priors_from(manifest)
    office, release = manifest["condition"]
    route_mass, arrival_mass = dict(markets[office]), dict(notices[release])
    seeds = {row["seed"] for row in manifest["rows"]}
    effects = defaultdict(Counter)
    paired = defaultdict(set)
    for row in capture["episodes"]:
        timing = tuple(row["rounds"]), row["arrival"]
        key = row["layout"], timing
        if row["scope"] in paired[key]:
            raise ValueError("Duplicate scope treatment in a single quote scenario")
        paired[key].add(row["scope"])
        weight = route_mass[timing[0]] * arrival_mass[timing[1]]
        data = effects[row["scope"], row["layout"]]
        data.update(mass=weight, episodes=1)
        data.update({effect: weight * value for effect, value in paired_effects(row["policies"]).items()})
    if any(pair != set(SCOPES) for pair in paired.values()):
        raise ValueError("The confirmation experiment needs matched scopes at identical quotes")
    return seeds, effects


def estimate(values):
    delta = sum(value for _, value in values)
    mass = sum(n for n, _ in values)
    rng = Random(16431)
    replicates = []
    for _ in range(20_000):
        sample = rng.choices(values, k=len(values))
        replicates.append(100 * sum(value for _, value in sample) / sum(n for n, _ in sample))
    replicates.sort()
    gains = sorted((value for _, value in values), reverse=True)
    return {"weighted_delta": delta, "mass": mass, "per_100": 100 * delta / mass,
            "lower_per_100": replicates[500], "upper_per_100": replicates[19_499],
            "positive_layouts": sum(value > 0 for value in gains), "negative_layouts": sum(value < 0 for value in gains),
            "exclude_one_min_ticks": delta - gains[0],
            "exclude_two_min_ticks": min(delta - a - b for a, b in combinations(gains, 2))}


def aggregate(primary_manifest, primary, replication_manifest, replication):
    training_seeds, first = by_layout(primary_manifest, primary)
    replication_seeds, second = by_layout(replication_manifest, replication)
    if training_seeds & replication_seeds or first.keys() != second.keys():
        raise ValueError("Pool unseen quote seeds using the same paired layout blocks")
    combined = {key: Counter(values) for key, values in first.items()}
    for key, values in second.items():
        combined[key].update(values)
    summary = {scope: {effect: estimate([(values["mass"], values[effect]) for (scope_of, _), values in combined.items()
                                         if scope_of == scope]) for effect, _ in PLOTTED} for scope in SCOPES}
    return {"sources": [commitment(primary), commitment(replication)],
            "seeds": [sorted(training_seeds), sorted(replication_seeds)], "summary": summary,
            "interaction_by_layout": {scope: {layout: values["interaction"] for (scope_of, layout), values in combined.items()
                                              if scope_of == scope} for scope in SCOPES}}


def plot(report, out):
    import matplotlib.pyplot as plt

    fig, axis = plt.subplots(figsize=(7.6, 3.2), layout="constrained")
    for scope, name, color, offset in (("full", "Full certificate scope", "#526681", 0.12),
                                       ("briefed", "Pre-certified scope", "#008369", -0.12)):
        rows = [report["summary"][scope][effect] for effect, _ in PLOTTED]
        xs = [row["per_100"] for row in rows]
        errors = [[x - row["lower_per_100"] for x, row in zip(xs, rows, strict=True)],
                  [row["upper_per_100"] - x for x, row in zip(xs, rows, strict=True)]]
        axis.errorbar(xs, [i + offset for i in range(len(rows))], xerr=errors, fmt="o", ms=5, capsize=3,
                      color=color, label=name)
    axis.axvline(0, color="#556070", lw=0.9)
    axis.set_yticks(range(len(PLOTTED)), [name for _, name in PLOTTED])
    axis.invert_yaxis()
    axis.set_xlabel("Net gain per 100 weighted episodes (ticks)")
    axis.grid(axis="x", alpha=0.2)
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--figure", action="store_true")
    args = parser.parse_args()
    report = aggregate(*(billing.load(path) for path in (MANIFEST, OUT, REPLICATION_MANIFEST, REPLICATION_OUT)))
    save_or_check(REPORT, report, args.record)
    if args.figure:
        plot(report, FIGURE)
    print(encode(report["summary"]))
