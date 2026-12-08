"""Separate live trial cost from audit sampling, fleet transfer and horizon error."""

import argparse
from collections import Counter, defaultdict
from itertools import pairwise, product

import vintage_intervention_experiment as interventions
import vintage_online_rollback as rollback
import vintage_staggered as runtime
import vintage_staggered_experiment as study

files = study.files
OUT = study.cohort.writers.OUT / "vintage_staggered_diagnostics.json"
SEAL = study.cohort.writers.OUT / "vintage_staggered_diagnostics_sha256.json"


def after_dispatch(world, age, observed, action, parent, regime):
    out = world.transition(age, observed, action)
    raw, total = out.observed, out.cash
    for i in range(age + 1, len(world.phases)):
        follow, _, _ = interventions.parent_action(world, i, raw, parent, regime)
        out = world.transition(i, raw, follow)
        total += out.cash
        raw = out.observed
    return total


def differences(paths, age, parent, regime):
    waves = defaultdict(lambda: defaultdict(list))
    for key, client in paths.items():
        world, raw = client.world, client.world.start
        for i in range(age):
            first, _, _ = interventions.parent_action(world, i, raw, parent, regime)
            raw = world.transition(i, raw, first).observed
        before, valid, view = interventions.parent_action(world, age, raw, parent, regime)
        group, patch = runtime.alternative(view, before)
        if patch == before or patch not in valid:
            continue
        paired = interventions.pair_cost(world, age, raw, patch, parent, regime)
        paired -= interventions.pair_cost(world, age, raw, before, parent, regime)
        lifetime = after_dispatch(world, age, raw, patch, parent, regime)
        lifetime -= after_dispatch(world, age, raw, before, parent, regime)
        waves[client.starts + age][group].append((key, paired, lifetime))
    return waves


def decomposition(waves, budget_examples):
    if not waves:
        raise ValueError("The decomposition requires eligible staggered observations")
    moves, net, known = [], Counter(), {}
    for before, after in pairwise(sorted(waves)):
        # This is a fully retrospective decomposition, including the same six paid-risk sample positions.
        for group, rows in sorted(waves[after].items()):
            past = sorted(waves[before].get(group, ()), key=lambda row: rollback.deployment_order(row[0], before))
            before_sample = sum(r[1] for r in past[:budget_examples])
            before_census = sum(r[1] for r in past)
            now_pair = sum(r[1] for r in rows)
            now_full = sum(r[2] for r in rows)
            for label, result in (("sample", before_sample), ("census", before_census)):
                if result:
                    known[label, group] = result < 0
            net["previous_sample"] -= now_full if known.get(("sample", group), False) else 0
            net["previous_census"] -= now_full if known.get(("census", group), False) else 0
            net["current_two_release"] -= now_full if now_pair < 0 else 0
            net["current_lifetime_scope"] -= min(0, now_full)
            net["current_lifetime_client"] -= sum(min(0, r[2]) for r in rows)
            if past:
                net.update(matched_groups=1, sample_flips=int((before_sample < 0) != (before_census < 0)),
                           calendar_flips=int((before_census < 0) != (now_pair < 0)),
                           horizon_flips=int((now_pair < 0) != (now_full < 0)))
            moves.append({"group": group, "after": after, "past_size": len(past), "current_size": len(rows),
                          "previous_sample": before_sample, "previous_census": before_census,
                          "current_pair": now_pair, "current_lifetime": now_full})
    return {"lifetime_savings": dict(net), "paired_groups": moves}


def evaluate():
    config = files.load(study.PROTOCOL)
    editions = study.archives(config)
    summary = files.load(study.SUMMARY)
    parent = dict(study.cohort.candidates())[files.load(study.cohort.FROZEN)["fitted"]]
    definitions = config["conditions"]
    records, transport = {}, {}
    for market, regime in product(definitions["markets"], definitions["regimes"]):
        paths = dict(study.clients(editions, config["arrival"], market))
        key = f"{market}/{regime}"
        past = differences(paths, config["arrival"]["dispatch_age"], parent, regime)
        transport[key] = decomposition(past, definitions["audit_sample"])
        grade = transport[key]["lifetime_savings"]
        if grade["previous_sample"] != summary[f"{key}/exact_delayed_shadow"]["net"]:
            raise ValueError("The offline transport check did not match the registered exact-feedback controller")
        original = summary[f"{key}/incumbent"]["original"]
        for cap in (0, definitions["audit_cap"]):
            protected = runtime.run(paths, parent, regime, config, "quote", audit_cap=cap, guard_trials=True)
            fees = sum(protected["billing"].values())
            registered = summary[f"{key}/{'quote' if cap else 'quote_no_fee'}"]
            records[f"{key}/guarded/{cap}"] = {
                "original": original, "operations": fees, "audit": protected["audit"],
                "net": original - fees - protected["audit"], "ungated_net": registered["net"],
                "fallbacks": sum(len(row.get("fallback", ())) for row in protected["batches"]),
                "completed_trial": sum(len(row.get("completed_trial", ())) for row in protected["batches"]),
                "effects": protected["effects"], "reviews": protected["reviews"], "by_wave": protected["by_wave"],
            }
    return {"guarded_trials": records, "transfer_decomposition": transport,
            "design": "Posthoc diagnosis on the registered receiver. Both results are graded over the same clients and source timestamps. Exact oracle outcomes are comparison arms only."}


if __name__ == "__main__":
    command = argparse.ArgumentParser(description=__doc__)
    command.add_argument("--record", action="store_true")
    args = command.parse_args()
    found = evaluate()
    interventions.scope.recorded(OUT, found)
    root = study.cohort.writers.ROOT
    paths = [OUT, study.SEAL, root / "vintage_staggered_diagnostics.py"]
    locked = {str(p.relative_to(root)): files.sha(p.read_bytes()) for p in paths}
    if args.record:
        interventions.scope.recorded(SEAL, locked)
    elif files.load(SEAL) != locked:
        raise ValueError("Capped learning and policy transport did not reproduce")
    print(f"Verified guarded trials and transport on {len(found['transfer_decomposition'])} conditions", flush=True)
