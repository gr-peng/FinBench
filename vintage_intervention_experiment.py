"""Learn warm-edit scopes on mature logs, then intervene on different official archives."""

import argparse
from collections import Counter, defaultdict
from functools import cache
from itertools import product
from math import ceil

import vintage_active_feedback_experiment as active
import vintage_delayed_feedback as delay
import vintage_intervention as train
import vintage_lazy_feedback_experiment as recent
import vintage_lifecycle_engine as life
import vintage_lifecycle_experiment as cohort
import vintage_patch_scope as scope

files = cohort.writers.files
PROTOCOL = cohort.writers.PROTOCOL.with_name("vintage_intervention_protocol.json")
MANIFEST = PROTOCOL.with_name("vintage_intervention_sources.json")
FROZEN = cohort.writers.OUT / "vintage_intervention_frozen.json"
OUT = cohort.writers.OUT / "vintage_intervention.json.gz"
SUMMARY = cohort.writers.OUT / "vintage_intervention_summary.json"
SEAL = cohort.writers.OUT / "vintage_intervention_sha256.json"


def fit(options, spec):
    windows = list(train.examples(cohort.cases(True), options["incumbent"], spec["start_indices"]))
    allowed = train.admissible(windows, spec["minimum_changes"], spec["minimum_sources"])
    results = {}
    evidence = {}
    arms = [("passive", 0), *product(spec["methods"], spec["budgets"])]
    for method, cap in arms:
        labels, draws = train.collect(windows, allowed, method, cap, 12022026)
        key = f"{method}/{cap}"
        evidence[key] = labels
        results[key] = {"paid": sum(step[-1] for step in draws), "draws": draws}

    # Only the verifier and upper-bound controls receive the complete archive.
    gold = [e.context.reference() for e in windows]
    current_only = []
    for e, exact in zip(windows, gold, strict=True):
        window = e.context.world
        baseline = window.transition(0, window.start, e.context.initial).cash
        adjusted = {a: window.transition(0, window.start, a).cash - baseline + e.context.baseline for a in exact}
        current_only.append({a: delay.TwoReleaseCost(pay, pay) for a, pay in adjusted.items()})
    evidence["full_source"] = [{a: delay.TwoReleaseCost(v, v) for a, v in values.items()} for values in gold]
    evidence["current_cost_oracle"] = current_only
    for key, labels in evidence.items():
        score = train.envelopes(windows, allowed, labels)
        choice = train.selected(score)
        costs = results.setdefault(key, {"paid": 0, "draws": []})
        cnt = Counter()
        for e, seen, known in zip(windows, labels, gold, strict=True):
            cnt["cases"] += 1
            cnt["edits"] += choice[e.group] not in (train.KEEP, e.context.initial)
            for a, row in seen.items():
                if key != "current_cost_oracle" and not row.lower <= known[a] <= row.upper:
                    raise ValueError("Evidence ruled out the true warm-intervention cost")
                cnt["labels"] += 1
                cnt["exact"] += row.cost_known
                cnt["proven_better"] += row.upper < e.context.baseline
        # JSON round-trip uses string keys and lists for all saved results.
        costs.update({"decisions": choice, "stats": dict(cnt),
                      "scores": {g: {str(a): row for a, row in z.items()} for g, z in score.items()},
                      "draws": [list(x) for x in costs["draws"]]})
    manifest = {"protocol_sha256": files.sha(PROTOCOL.read_bytes()), "results": results,
                "previous_model": files.load(cohort.FROZEN)["selected_model"],
                "old_patch": files.load(scope.FROZEN)["patch"],
                "training_archive_sha256": files.sha(cohort.MANIFEST.read_bytes())}
    scope.recorded(FROZEN, manifest)
    return manifest


def receiver_cases(spec):
    meta = files.load(MANIFEST)
    if (meta["fit_sha256"] != files.sha(FROZEN.read_bytes()) or set(meta["sources"]) != set(spec["versions"])):
        raise ValueError("The receiver sources must be acquired after freezing the interventions")
    for series, rows in meta["sources"].items():
        if [item["date"] for item in rows] != spec["dates"]:
            raise ValueError("Receiver release dates differ from the registered split")
        editions = [cohort.transfer.available_series(item, series) for item in rows]
        for demand, seed, prices in product(cohort.DEMANDS, cohort.data.SEEDS, cohort.CONTRACTS):
            yield f"{series}/{demand}/{seed}/{prices}", cohort.prepare_lifecycle(editions, demand, seed, prices)


def allowed_action(candidate, parent, phase, valid):
    if candidate == train.KEEP:
        return parent, 0
    proposal, err = life.normalize(candidate, phase)
    if err or proposal not in valid:
        return parent, 1
    return proposal, 0


def parent_action(world, i, observed, parent, regime):
    phase = world.phases[i]
    view = world.public(i, observed, "hidden")
    first, invalid = life.normalize(parent(view), phase)
    if invalid:
        raise ValueError("Incumbent returned outside the original tool contract")
    choices = active.valid_choices(phase, i, regime)
    return (first if first in choices else 0), choices, view


def anchor_oracle(world, parent, regime, anchors):
    @cache
    def visit(i, observed):
        if i == len(world.phases):
            return 0
        default, valid, _ = parent_action(world, i, observed, parent, regime)
        choices = valid if i in anchors else (default,)
        steps = [world.transition(i, observed, a) for a in choices]
        return min(out.cash + visit(i + 1, out.observed) for out in steps)
    return visit(0, world.start)


def pair_cost(world, index, raw, action, parent, regime):
    first = world.transition(index, raw, action)
    if index + 1 == len(world.phases):
        return first.cash
    default, _, _ = parent_action(world, index + 1, first.observed, parent, regime)
    return first.cash + world.transition(index + 1, first.observed, default).cash


def deploy(world, rule, parent, regime, anchors):
    raw = world.start
    steps = []
    for i, phase in enumerate(world.phases):
        default, valid, public = parent_action(world, i, raw, parent, regime)
        offer = rule(public) if i in anchors else train.KEEP
        a, rejected = allowed_action(offer, default, phase, valid)
        step = world.transition(i, raw, a)
        edit = int(a != default)
        difference = pair_cost(world, i, raw, a, parent, regime) - pair_cost(world, i, raw, default, parent, regime) if edit else 0
        steps.append({"release": phase.current_version, "cache_in": len(raw), "cache_out": len(step.observed),
                      "action": a, "cost": step.cash, "changed": edit, "rejected": rejected,
                      "isolated_edit_delta": difference})
        raw = step.observed
    return steps


def receiver(options, fitting, spec):
    parent = options["incumbent"]
    policies = {"parent": lambda _: train.KEEP, "previous_two_release": options[fitting["old_patch"]],
                "previous_deepseek": options["model/" + fitting["previous_model"]]}
    for key, values in fitting["results"].items():
        table = values["decisions"]
        policies[key] = lambda v, table=table: table.get(train.scope(v), train.KEEP)
    totals, by_case = defaultdict(Counter), {}
    for key, world in receiver_cases(spec):
        book = by_case.setdefault(key, {})
        for timing, regime in product(spec["deploy"], spec["interfaces"]):
            anchors = spec["deploy"][timing]
            walks = {name: deploy(world, rule, parent, regime, anchors) for name, rule in policies.items()}
            least = anchor_oracle(world, parent, regime, anchors)
            original = sum(s["cost"] for s in walks["parent"])
            book[f"{timing}/{regime}"] = {"oracle": least, "policies": walks}
            for name, steps in walks.items():
                invoice = sum(s["cost"] for s in steps)
                if invoice < least:
                    raise ValueError("Deployed intervention escaped the oracle action space")
                for group in ("all", key.split("/", 1)[0]):
                    row = totals[f"{group}/{timing}/{regime}/{name}"]
                    row.update(cases=1, total=invoice, oracle=least, wins=int(invoice < original),
                               losses=int(invoice > original), changes=sum(s["changed"] for s in steps),
                               rejected=sum(s["rejected"] for s in steps),
                               locally_better=sum(s["isolated_edit_delta"] < 0 for s in steps),
                               locally_worse=sum(s["isolated_edit_delta"] > 0 for s in steps))
    recovery = {}
    for name, fitted in fitting["results"].items():
        original = totals["all/registered/ordinary/parent"]["total"]
        passive = totals["all/registered/ordinary/passive/0"]["total"]
        invoice = totals[f"all/registered/ordinary/{name}"]["total"]
        difference = original - invoice
        gain_from_query = passive - invoice
        fee = fitted["paid"]
        recovery[name] = {"teaching": fee, "saving_vs_parent": difference, "saving_vs_passive": gain_from_query,
                          "net_one_cohort_vs_parent": difference - fee, "net_one_cohort_vs_passive": gain_from_query - fee,
                          "cohorts_to_recover_teaching_vs_passive": ceil(fee / gain_from_query) if gain_from_query > 0 else None}
    return {"paths": by_case, "totals": dict(totals), "recovery": recovery}


def fingerprints():
    assets = files.load(MANIFEST)["sources"]
    paths = [PROTOCOL, MANIFEST, FROZEN, OUT, SUMMARY, recent.SEAL,
             *(cohort.writers.ROOT / f for f in ("vintage_intervention.py", "vintage_intervention_experiment.py"))]
    paths.extend(cohort.paired.source.RAW / p["file"] for rows in assets.values() for p in rows)
    return {str(p.relative_to(cohort.writers.ROOT)): files.sha(p.read_bytes()) for p in paths}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--freeze", action="store_true")
    mode.add_argument("--record", action="store_true")
    args = parser.parse_args()
    config = files.load(PROTOCOL)
    deck, models = active.deck(files.load(cohort.FROZEN))
    try:
        fit_result = fit(deck, config["training"])
        if not args.freeze:
            result = receiver(deck, fit_result, config["receiver"])
            files.save(OUT, result)
            files.save(SUMMARY, {k: result[k] for k in ("totals", "recovery")})
            if args.record:
                scope.recorded(SEAL, fingerprints())
            elif files.load(SEAL) != fingerprints():
                raise ValueError("Warm intervention replay differs")
            print(f"Verified warm edits on {len(result['paths'])} fresh release lifecycles", flush=True)
        else:
            print(f"Frozen {len(fit_result['results'])} warm-intervention treatments", flush=True)
    finally:
        for model in models.values():
            model.close()
