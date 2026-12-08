"""Move deployment and tariff pairs together to test a warm edit off its original schedule."""

import argparse
from collections import Counter, defaultdict
from dataclasses import replace
from itertools import product

import vintage_intervention as warm
import vintage_intervention_experiment as study
import vintage_lifecycle_engine as life

OUT = study.cohort.writers.OUT / "vintage_intervention_calendar.json"
SEAL = study.cohort.writers.OUT / "vintage_intervention_calendar_sha256.json"


def rotate_tariffs(world):
    prices = [p.price for p in world.phases]
    if len(prices) != 6:
        raise ValueError("The paired calendar control expects six releases")
    aligned = [prices[0], prices[5], *prices[1:5]]
    return life.Lifecycle([replace(phase, price=price) for phase, price in zip(world.phases, aligned, strict=True)],
                          world.initial, world.open_if_extended)


def evaluate():
    fitted = study.files.load(study.FROZEN)
    parent_name = study.files.load(study.cohort.FROZEN)["fitted"]
    parent = dict(study.cohort.candidates())[parent_name]
    table = fitted["results"]["passive/0"]["decisions"]

    def enabled(view):
        return table.get(warm.scope(view), warm.KEEP)

    protocol = study.files.load(study.PROTOCOL)["receiver"]
    totals, cases = defaultdict(Counter), {}
    for key, original in study.receiver_cases(protocol):
        rotated = rotate_tariffs(original)
        diffs = {}
        sources = "all", key.split("/", 1)[0]
        worlds = {"original": (original, (1, 3)), "shifted": (original, (2, 4)), "aligned_shift": (rotated, (2, 4))}
        for (mode, (world, anchors)), regime in product(worlds.items(), protocol["interfaces"]):
            candidate = study.deploy(world, enabled, parent, regime, anchors)
            incumbent = study.deploy(world, lambda _: warm.KEEP, parent, regime, anchors)
            paid = sum(s["cost"] for s in candidate)
            baseline = sum(s["cost"] for s in incumbent)
            change = sum(s["changed"] for s in candidate)
            diffs[f"{mode}/{regime}"] = {"parent": baseline, "changed": change, "edit": paid}
            for source in sources:
                totals[f"{source}/{mode}/{regime}"].update(
                    cases=1, parent=baseline, edit=paid, changed=change, wins=int(paid < baseline), losses=int(paid > baseline),
                )
        cases[key] = diffs
    return {"cases": cases, "totals": dict(totals)}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--record", action="store_true")
    args = cli.parse_args()
    result = evaluate()
    study.scope.recorded(OUT, result)
    home = study.cohort.writers.ROOT
    paths = [OUT, study.SEAL, home / "vintage_intervention_calendar.py"]
    entries = {str(p.relative_to(home)): study.files.sha(p.read_bytes()) for p in paths}
    if args.record:
        study.scope.recorded(SEAL, entries)
    elif study.files.load(SEAL) != entries:
        raise ValueError("Intervention calendar control did not reproduce")
    print(f"Verified matched price-pair movement for {len(result['cases'])} held lifecycles")
