"""Test whether paid shared receipts affect promotion when historical audit payloads are missing."""

import argparse
from collections import Counter
from itertools import product

import vintage_active_feedback_experiment as active
import vintage_intervention as train
import vintage_intervention_experiment as study
from vintage_intervention_receipts import BillingInterview

files = study.files
PROTOCOL = study.PROTOCOL.with_name("vintage_intervention_receipts_protocol.json")
FROZEN = study.cohort.writers.OUT / "vintage_intervention_receipts_frozen.json"
OUT = study.cohort.writers.OUT / "vintage_intervention_receipts.json.gz"
SUMMARY = study.cohort.writers.OUT / "vintage_intervention_receipts_summary.json"
SEAL = study.cohort.writers.OUT / "vintage_intervention_receipts_sha256.json"


def fit(policies):
    full = files.load(study.FROZEN)
    spec = files.load(study.PROTOCOL)["training"]
    windows = list(train.examples(study.cohort.cases(True), policies["incumbent"], spec["start_indices"]))
    allowed = train.admissible(windows, spec["minimum_changes"], spec["minimum_sources"])
    arms = [("passive", 0, False), *product(("decision", "random"), spec["budgets"], (False, True))]
    followup = list(product(("decision", "random"), (576, 1152), (False, True)))
    fitting = {}
    observed = {}
    for method, cap, shared in (*arms, *followup):
        first = (method, cap, shared) in followup
        label = f"{method}/{cap}" + ("/shared" if shared else "")
        labels, invoices = train.collect(windows, allowed, method, cap, 12022026,
                                         interview_type=BillingInterview, share=shared, stop_on_promotion=first)
        fitting[label] = {"decisions": train.selected(train.envelopes(windows, allowed, labels)),
                          "paid": sum(row[-1] for row in invoices), "draws": [list(row) for row in invoices]}
        observed[label] = labels

    for key in ("passive/0", "full_source", "current_cost_oracle"):
        fitting["complete_payload/" + key] = full["results"][key]

    gold = [e.context.reference() for e in windows]
    for key, labels in observed.items():
        counts = Counter()
        rules = fitting[key]["decisions"]
        for e, now, actual in zip(windows, labels, gold, strict=True):
            counts["changed"] += rules[e.group] not in (train.KEEP, e.context.initial)
            for a, r in now.items():
                if not r.lower <= actual[a] <= r.upper:
                    raise ValueError("Telemetry ablation excluded the actual action cost")
                counts["labels"] += 1
                counts["exact"] += r.cost_known
                counts["proven_better"] += r.upper < e.context.baseline
        fitting[key]["stats"] = dict(counts)
    freeze = {"previous_model": full["previous_model"], "old_patch": full["old_patch"], "results": fitting,
              "protocol_sha256": files.sha(PROTOCOL.read_bytes()), "full_protocol_fit": files.sha(study.FROZEN.read_bytes())}
    study.scope.recorded(FROZEN, freeze)
    return freeze


def fingerprints():
    paths = [PROTOCOL, study.SEAL, FROZEN, OUT, SUMMARY,
             *(study.cohort.writers.ROOT / f for f in ("vintage_intervention_receipts.py", "vintage_intervention_receipts_experiment.py"))]
    return {str(p.relative_to(study.cohort.writers.ROOT)): files.sha(p.read_bytes()) for p in paths}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    entered, models = active.deck(files.load(study.cohort.FROZEN))
    try:
        fixed = fit(entered)
        result = study.receiver(entered, fixed, files.load(study.PROTOCOL)["receiver"])
    finally:
        for model in models.values():
            model.close()
    files.save(OUT, result)
    files.save(SUMMARY, {k: result[k] for k in ("totals", "recovery")})
    if args.record:
        study.scope.recorded(SEAL, fingerprints())
    elif files.load(SEAL) != fingerprints():
        raise ValueError("Receipt-retention replay differs")
    print(f"Verified billing and sharing alternatives on {len(result['paths'])} receiver lifecycles", flush=True)
