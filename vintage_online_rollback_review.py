"""Measure the value of waiting for an eligible rollout before querying settled receipts."""

import argparse
from collections import Counter
from itertools import product

import vintage_intervention_experiment as interventions
import vintage_online_rollback as rollout
import vintage_online_rollback_experiment as study

files = study.files
OUT = interventions.cohort.writers.OUT / "vintage_online_rollback_review.json"
SEAL = interventions.cohort.writers.OUT / "vintage_online_rollback_review_sha256.json"


def continue_incumbent(world, at, keys, parent, regime):
    raw = frozenset(keys)
    cost = 0
    for i in range(at, len(world.phases)):
        action, _, _ = interventions.parent_action(world, i, raw, parent, regime)
        out = world.transition(i, raw, action)
        raw = out.observed
        cost += out.cash
    return cost


def lasting_effect(paths, parent, regime, deployment, original, anchors):
    """Compare the same restored program with the two different inherited states."""
    diffs = []
    for event in deployment["updates"]:
        when = event.get("reviewed_at")
        if when is None:
            when = next(a for a in anchors if a > event["matured_at"])
        for group, decision in event["next"].items():
            if decision != "off" or event["previous"].get(group) == "off":
                continue
            affected = {k for wave in deployment["rollout"] if wave["anchor"] < when and wave["group"] == group
                        for k in wave["edited"]}
            for key in sorted(affected):
                before = deployment["incoming_cache_keys"][when][key]
                untouched = original["incoming_cache_keys"][when][key]
                w = paths[key]
                debt = (continue_incumbent(w, when, before, parent, regime)
                        - continue_incumbent(w, when, untouched, parent, regime))
                diffs.append({"at": when, "group": group, "client": key, "same_cache": before == untouched, "invoice_delta": debt})
    return diffs


def evaluate():
    protocol = files.load(study.PROTOCOL)
    archive = study.setup(protocol)
    parent = dict(interventions.cohort.candidates())[files.load(interventions.cohort.FROZEN)["fitted"]]
    ordinary = protocol["runtime"]
    shadow = {**ordinary, "canaries": 0}
    arm = rollout.Arm
    params = {
        "eager_canary64": (ordinary, arm("scoped", cap=64)),
        "deferred_canary64": (ordinary, arm("scoped", cap=64, defer=True)),
        "eager_shadow64": (shadow, arm("scoped", cap=64)),
        "deferred_shadow64": (shadow, arm("scoped", cap=64, defer=True)),
        "deferred_shadow_passive": (shadow, arm("scoped", defer=True)),
        "deferred_shadow_exact": (shadow, arm("scoped", method="oracle", defer=True)),
    }
    metrics, records = {}, {}
    for market, interface in product(("stable", "shifted"), ("ordinary", "limited_index")):
        paths = dict(study.lifecycles(archive, market))
        original = rollout.run(paths, parent, study.fixed(), interface, ordinary, arm("baseline"), trace_states=True)
        baseline = sum(original["cash"].values())
        for key, (settings, controller) in params.items():
            deployed = rollout.run(paths, parent, study.fixed(), interface, settings, controller, trace_states=True)
            stamp = f"{market}/{interface}/{key}"
            carryover = lasting_effect(paths, parent, interface, deployed, original, ordinary["anchors"])
            settled = Counter({"checked": len(carryover), "different_cache": sum(not e["same_cache"] for e in carryover),
                               "different_invoice": sum(e["invoice_delta"] != 0 for e in carryover),
                               "legacy_delta": sum(e["invoice_delta"] for e in carryover)})
            invoice = sum(deployed["cash"].values())
            metrics[stamp] = {"parent": baseline, "operations": invoice, "audit": deployed["audit"],
                              "net": baseline - invoice - deployed["audit"], "edits": deployed["applied"],
                              "reviewed": len(deployed["updates"]), **settled, **deployed["local_effects"]}
            records[stamp] = {"updates": deployed["updates"], "purchases": deployed["draws"], "carryover": carryover,
                              "rollout": deployed["rollout"]}
    return {"timing": "Posthoc intervention on the audit schedule after the primary test. The same raw receiver archives are reused.",
            "purchase_time": "The first field of each purchase is the zero-based release when the reply was requested.",
            "metrics": metrics, "diagnostics": records}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--record", action="store_true")
    args = p.parse_args()
    result = evaluate()
    interventions.scope.recorded(OUT, result)
    root = interventions.cohort.writers.ROOT
    paths = [OUT, study.SEAL, root / "vintage_online_rollback_review.py"]
    checks = {str(k.relative_to(root)): files.sha(k.read_bytes()) for k in paths}
    if args.record:
        interventions.scope.recorded(SEAL, checks)
    elif files.load(SEAL) != checks:
        raise ValueError("Synchronized review did not reproduce")
    print(f"Verified {len(result['metrics'])} rollout timing and canary settings", flush=True)
