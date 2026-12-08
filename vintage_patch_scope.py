"""Compile observable support for a learned edit, then test installation on new releases."""

import argparse
from collections import Counter, defaultdict
from itertools import product

import vintage_active_feedback_experiment as active
import vintage_delayed_feedback as delayed
import vintage_delayed_feedback_experiment as paired
import vintage_lifecycle_engine as life
import vintage_lifecycle_experiment as cohort

files = cohort.writers.files
PROTOCOL = cohort.writers.PROTOCOL.with_name("vintage_patch_scope_protocol.json")
MANIFEST = PROTOCOL.with_name("vintage_patch_scope_sources.json")
FROZEN = cohort.writers.OUT / "vintage_patch_scope_frozen.json"
OUT = cohort.writers.OUT / "vintage_patch_scope.json.gz"
SUMMARY = cohort.writers.OUT / "vintage_patch_scope_summary.json"
SEAL = cohort.writers.OUT / "vintage_patch_scope_sha256.json"


def recorded(path, data):
    if path.exists() and files.load(path) != data:
        raise ValueError(f"Recorded scope artifact differs: {path.name}")
    if not path.exists():
        files.save(path, data)


def fit(policies, config):
    arm, ranking, field = (config[k] for k in ("delayed_arm", "promotion", "context_field"))
    frozen = files.load(paired.FROZEN)["results"]
    if arm != "passive/0":
        raise ValueError("The registered scope uses no extra evidence purchases")
    winner = frozen[arm][ranking]
    parent = policies["incumbent"]
    support = defaultdict(Counter)
    for _, world in cohort.cases(False):
        context = delayed.Portfolio(world, parent)
        local = world.public(0, world.start, "hidden")
        row = support[str(local[field])]
        row["examples"] += 1
        next_view = world.public(1, frozenset(context.after_actual.raw), "hidden")
        support[str(next_view[field])]["parent_continuations"] += 1
        proposed, issue = life.normalize(policies[winner](local), context.opening)
        if proposed == context.initial or issue:
            continue
        row["executed_change"] += 1
        interview = delayed.DelayedInterview(context, 0)
        impact = interview.compare(proposed)
        row["verified_improvement"] += impact.upper < context.baseline
        row["verified_harm"] += impact.lower > context.baseline
        row["exact_cost"] += impact.cost_known
    supported = sorted(int(x) for x, row in support.items() if row["verified_improvement"] and not row["verified_harm"])
    ret = {"patch": winner, "context_field": field, "supported": supported, "development": support,
               "current_patch": files.load(active.FROZEN)["treatments"][config["current_arm"]][ranking],
               "protocol_sha256": files.sha(PROTOCOL.read_bytes()), "paired_sha256": files.sha(paired.FROZEN.read_bytes())}
    recorded(FROZEN, ret)
    return ret


def scope_allows(view, field, supported):
    value = view.get(field)
    return type(value) is int and value in supported


def deploy(world, patch, parent, install, regime, variant, field, supported):
    raw, total = world.start, 0
    trace = {}
    for i, phase in enumerate(world.phases, 1):
        view = world.public(i - 1, raw, "hidden")
        if variant in ("observed_scope", "current_cost_scope"):
            open_gate = scope_allows(view, field, supported)
        else:
            open_gate = variant == "repeated" or (variant == "once_after_install" and i == install)
        apply = i >= install and open_gate
        before, _ = life.normalize(parent(view), phase)
        proposal, invalid = life.normalize(patch(view) if apply else before, phase)
        masked = proposal not in active.valid_choices(phase, i - 1, regime)
        action = 0 if masked else proposal
        result = world.transition(i - 1, raw, action)
        total += result.cash
        trace[i] = {"cost": total, "action": action, "paid": result.cash, "raw_before": len(raw),
                        "raw_after": len(result.observed), "applies": int(apply), "invalid": invalid, "masked": int(masked),
                        "edits": int(apply and proposal != before)}
        raw = result.observed
    return trace


def cases(spec):
    meta = files.load(MANIFEST)
    if meta["frozen_sha256"] != files.sha(FROZEN.read_bytes()) or set(meta["sources"]) != set(spec["codes"]):
        raise ValueError("New ONS versions must be retrieved after fixing the supported edit")
    for code, entries in meta["sources"].items():
        if [item["date"] for item in entries] != spec["dates"]:
            raise ValueError("Receiver version dates differ from protocol")
        snapshots = [cohort.transfer.available_series(item, code) for item in entries]
        for d, seed, fee in product(cohort.DEMANDS, cohort.data.SEEDS, cohort.CONTRACTS):
            yield f"{code}/{d}/{seed}/{fee}", cohort.prepare_lifecycle(snapshots, d, seed, fee)


def receiver(policies, selection, spec):
    parent = policies["incumbent"]
    by_case, totals = {}, defaultdict(Counter)
    for name, world in cases(spec):
        series = name.split("/", 1)[0]
        by_case[name] = log = {}
        for regime, install in product(spec["interface_conditions"], spec["install_before_release"]):
            arms = {}
            for variant in spec["variants"]:
                patch = policies[selection["current_patch"] if variant == "current_cost_scope" else selection["patch"]]
                arms[variant] = deploy(world, patch, parent, install, regime, variant,
                                       selection["context_field"], selection["supported"])
            log[f"{regime}/{install}"] = arms
            for variant, trace in arms.items():
                for n, row in trace.items():
                    for group in ("all", series):
                        tag = f"{group}/{regime}/{install}/{variant}/{n}"
                        out = totals[tag]
                        status_quo = arms["parent"][n]["cost"]
                        out.update(cost=row["cost"], edits=row["edits"], applies=row["applies"],
                                   invalid=row["invalid"], masked=row["masked"], cases=1,
                                   wins=int(row["cost"] < status_quo), losses=int(row["cost"] > status_quo))
    return {"paths": by_case, "totals": totals}


def fingerprints():
    sources = files.load(MANIFEST)["sources"]
    paths = [FROZEN, OUT, SUMMARY, PROTOCOL, MANIFEST, paired.SEAL, cohort.writers.ROOT / "vintage_patch_scope.py"]
    paths.extend(cohort.paired.source.RAW / row["file"] for code in sources.values() for row in code)
    return {str(p.relative_to(cohort.writers.ROOT)): files.sha(p.read_bytes()) for p in paths}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--freeze", action="store_true")
    mode.add_argument("--record", action="store_true")
    args = parser.parse_args()
    protocol = files.load(PROTOCOL)
    deck, model = active.deck(files.load(cohort.FROZEN))
    try:
        fit_result = fit(deck, protocol["development"])
        if not args.freeze:
            results = receiver(deck, fit_result, protocol["receiver"])
            files.save(OUT, results)
            files.save(SUMMARY, {"totals": results["totals"], "development": fit_result})
            stamps = fingerprints()
            if args.record:
                recorded(SEAL, stamps)
            elif files.load(SEAL) != stamps:
                raise ValueError("Patch scope replay differs from the recorded receiver")
            print(f"Verified edit scope in {len(results['paths'])} new official release lifecycles")
        else:
            print(f"Frozen supported contexts {fit_result['supported']} for {fit_result['patch']}")
    finally:
        for editor in model.values():
            editor.close()
