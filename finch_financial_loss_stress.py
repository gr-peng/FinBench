"""Enumerate all silent switch sequences for four purchased-proof opportunities."""

from collections import Counter
from itertools import product
import argparse
import json

import finch_financial_loss_experiment as study


REPORT = study.REPORT.with_name("finch_financial_loss_stress.json")


def measure():
    spec, signatures, archives, _ = study.inputs()
    rows = [pair for originals in archives.values() for pair in originals]
    unit = spec["invoice_ticks_per_unit"]
    design = ((2, ("sheet_here",)), (4, ("sheet_here", "filename")),
              (11, ("sheet_here", "filename")), (2, ("sheet_here",)))
    offers = tuple(study.offers([next(p for p in rows if round(unit * p[1]["saving"]) == saving)],
                                [layout], unit)[0] for saving, layout in design)
    prices = study.engine.Prices(**spec["prices"]["cheap_action_quote"])
    budget = spec["policy_ablations_at"]
    methods = study.policies(spec, max(saving for saving, _ in design))
    selected = ("count/1", f"equal_bound_count/{budget}", f"myopic/{budget}", f"loss/{budget}", f"economic/{budget}")
    observed, examples = {}, {}
    for label in selected:
        policy = methods[label]
        counts = Counter()
        worst = 0
        violators = 0
        for schedule in product(signatures, repeat=len(offers)):
            source = study.engine.Provider("short-stress", signatures, offers, schedule, prices)
            totals, trace = study.engine.run(source, policy, trace=True)
            peak = totals["worst_spell_regret"]
            if peak > budget:
                violators += 1
            if peak > worst:
                examples[label] = dict(actual=schedule, worst=peak, evidence=totals["evidence_ticks"], trace=trace)
                worst = peak
            counts.update(totals)
        observed[label] = dict(counts) | {"worst_spell_regret": worst, "violating_schedules": violators}
        if label.startswith(("loss/", "economic/", "equal_bound_count/")) and violators:
            raise ValueError("A certified policy exceeded the public budget")
    return dict(offers=[o.body for o in offers], schedule_count=len(signatures)**len(offers),
                regret_limit=budget, totals=observed, worst_examples=examples)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    result = json.loads(json.dumps(measure()))
    if parser.parse_args().record:
        study.save(REPORT, result)
    elif study.load(REPORT) != result:
        raise ValueError("The exhaustive analysis changed")
    print(json.dumps({k: [v["violating_schedules"], v["worst_spell_regret"], v["avoidable_ticks"]]
                      for k, v in result["totals"].items()}))
