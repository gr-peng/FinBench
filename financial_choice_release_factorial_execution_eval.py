"""Factor early receipt purchases and certified action delegation on held-out quotes."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from itertools import product
from multiprocessing import get_context
from random import Random
from time import sleep

import requests

from campus_api import FLASH, Campus, CampusHTTPError
import financial_choice_release_factorial_actor_eval as executor
from financial_choice_release_factorial_arrival_flash import ANSWER_LIMIT
from financial_choice_release_factorial_bench import BALANCED_OUT, PRICES, ROOT, TRANSFER_RULES, billing, commitment, encode, save_or_check, scope
from financial_choice_release_factorial_certified_execution import CertifiedExecution
from financial_choice_release_factorial_coupled_valuation import COUPLED, CoupledProcurement
from financial_choice_release_factorial_market import cohort, market_layouts, priors_from
from financial_choice_release_factorial_market_eval import (
    ADAPT, COMMON_OPENING, WAIT, MarketFlash, audit_prefixes, run_episode, verify_signed,
)
from financial_choice_release_factorial_market_policy import Procurement
from financial_choice_release_factorial_reference_rollout import RolloutScorer

MANIFEST = ROOT / "financial_choice_release_factorial_execution_manifest.json"
PUBLIC = ROOT / "financial_choice_release_factorial_execution_tasks.json"
OUT = ROOT / "financial_choice_release_factorial_execution_factorial.json"
PARTS = OUT.with_suffix("")
NATIVE = OUT.with_name(f"{OUT.stem}_native.json")
DIAGNOSTICS = OUT.with_name(f"{OUT.stem}_diagnostics.json")
COUPLED_MANIFEST = ROOT / "financial_choice_release_factorial_coupled_valuation_manifest.json"
COUPLED_PUBLIC = ROOT / "financial_choice_release_factorial_coupled_valuation_tasks.json"
COUPLED_OUT = ROOT / "financial_choice_release_factorial_coupled_valuation.json"
COUPLED_NATIVE = COUPLED_OUT.with_name(f"{COUPLED_OUT.stem}_native.json")
REPLICATION_MANIFEST = ROOT / "financial_choice_release_factorial_execution_replication_manifest.json"
REPLICATION_OUT = ROOT / "financial_choice_release_factorial_execution_replication.json"
REPLICATION_NATIVE = REPLICATION_OUT.with_name(f"{REPLICATION_OUT.stem}_native.json")
REPLICATION_DIAGNOSTICS = REPLICATION_OUT.with_name(f"{REPLICATION_OUT.stem}_diagnostics.json")
MATCHED_MANIFEST = ROOT / "financial_choice_release_factorial_matched_valuation_manifest.json"
MATCHED_OUT = ROOT / "financial_choice_release_factorial_matched_valuation.json"
MATCHED_NATIVE = MATCHED_OUT.with_name(f"{MATCHED_OUT.stem}_native.json")
SEEDS = (20, 21)
COUPLED_SEEDS = (22, 23)
SCOPES = ("full", "briefed")
ARMS = {"wait-model": (WAIT, False), "early-model": (ADAPT, False),
        "wait-delegate": (WAIT, True), "early-delegate": (ADAPT, True)}
COUPLED_ARMS = {"wait-delegate": (WAIT, True), "early-delegate": (ADAPT, True),
                "coupled-delegate": (COUPLED, True), "coupled-model": (COUPLED, False)}
MATCHED_ARMS = {
    "wait-delegate": (WAIT, True), "early-delegate": (ADAPT, True),
    "coupled-structural-delegate": (COUPLED, True),
    "wait-coupled-delegate": (WAIT, True), "early-coupled-delegate": (ADAPT, True),
    "coupled-delegate": (COUPLED, True),
}
COUPLED_ACTUATION = frozenset(("coupled-delegate", "wait-coupled-delegate", "early-coupled-delegate"))


class RetryingCampus(Campus):
    """Keep transient gateway faults local to the outstanding completion."""

    def complete(self, prompt, label, limit=260, *, thinking=False):
        for attempt in range(3):
            try:
                return super().complete(prompt, label, limit, thinking=thinking)
            except CampusHTTPError as error:
                if error.status not in (429, 502, 503, 504) or attempt == 2:
                    raise
            except (requests.ConnectionError, requests.Timeout):
                if attempt == 2:
                    raise
            sleep(1 + attempt)


def prepare(*, coupled=False):
    seeds = COUPLED_SEEDS if coupled else SEEDS
    series = "release-coupled-valuation-v1" if coupled else "release-certified-execution-v1"
    manifest, public = cohort(seeds=seeds, series=series, scopes=SCOPES)
    lookup = {(r["layout"], r["seed"], r["fee"], r["rule"], r["scope"]): r["id"] for r in manifest["rows"]}
    selected = [lookup[layout, seeds[(i // 2) % 2], PRICES[i % 2], TRANSFER_RULES[(i + 2) % 4], scope]
                for i, layout in enumerate(sorted(market_layouts())) for scope in SCOPES]
    selected_set = set(selected)
    return ({**manifest, "rows": [row for row in manifest["rows"] if row["id"] in selected_set],
             "selection": selected, "condition": COMMON_OPENING, "policies": COUPLED_ARMS if coupled else ARMS,
             "criterion": "newly legal after a paid receipt at fixed cash and history, positive projected net advantage"},
            {**public, "tasks": [row for row in public["tasks"] if row["id"] in selected_set]})


def evaluate_task(job):
    task, board, interface, market, prior, seal, replay, parts, arms, coupled, reused, reused_source = job
    path = parts / f"{task['id']}.json"
    header = {"manifest": seal, "task": task["id"], "arms": list(arms)}
    if reused_source:
        header["reused_source"] = reused_source
    if path.exists() and not replay:
        artifact = billing.load(path)
        if any(artifact[key] != value for key, value in header.items()):
            raise ValueError("The execution checkpoint belongs to another factorial panel")
        return artifact["episodes"]

    case = market_layouts()[task["layout"]]
    settings = (case, billing.load(BALANCED_OUT)["cards"], task["fee"], task["response_calendar"])
    planner = Procurement(*settings)
    adopted_planner = CoupledProcurement(*settings, initial_belief=scope(task["scope"])) if coupled else None
    client = copy(executor._CLIENT) if executor._CLIENT is not None else None
    if client is not None:
        client.session = requests.Session()
        client.session.trust_env = False
    tag = f"certified-execution-v1-{task['id']}"
    outcomes = {}
    try:
        for (rounds, _), (date, _) in product(market, prior):
            trials = dict(reused.get((rounds, date), {}))
            for arm, (procurement, delegate) in arms.items():
                if arm in trials:
                    continue
                scorer = RolloutScorer(adopted_planner) if procurement == COUPLED else None
                execution = CertifiedExecution(adopted_planner if arm in COUPLED_ACTUATION else None) if delegate else None
                trials[arm] = run_episode(case, task, board, interface, rounds, date, prior, market, procurement,
                                          planner, MarketFlash(tag, client), scorer=scorer, execution=execution)
            outcomes[rounds, date] = trials
    finally:
        if client is not None:
            client.session.close()
    audit_prefixes(outcomes)
    episodes = [{"id": task["id"], "layout": task["layout"], "scope": task["scope"], "rounds": rounds, "arrival": date,
                 "policies": trials} for (rounds, date), trials in outcomes.items()]
    save_or_check(path, {**header, "episodes": episodes}, not replay)
    return episodes


def paired_effects(trials):
    if "coupled-structural-delegate" in trials:
        wait, early, proposed, wait_matching, early_matching, proposed_matching = (
            trials[key]["result"]["net"] for key in MATCHED_ARMS
        )
        return {"valuation_vs_wait_structural_execution": proposed - wait,
                "valuation_vs_early_structural_execution": proposed - early,
                "valuation_vs_wait_coupled_execution": proposed_matching - wait_matching,
                "valuation_vs_early_coupled_execution": proposed_matching - early_matching,
                "execution_with_wait": wait_matching - wait, "execution_with_early": early_matching - early,
                "execution_with_coupled": proposed_matching - proposed}
    if "coupled-delegate" in trials:
        a, b, c, d = (trials[key]["result"]["net"] for key in COUPLED_ARMS)
        return {"coupled_vs_wait": c - a, "coupled_vs_optimized": c - b, "coupled_with_vs_without_delegation": c - d}
    a, b, c, d = (trials[key]["result"]["net"] for key in ARMS)
    return {
        "early_with_model": b - a, "early_with_delegation": d - c,
        "delegation_without_early": c - a, "delegation_with_early": d - b,
        "interaction": (d - c) - (b - a),
    }


def summarize(episodes, market, prior):
    totals, contrasts = defaultdict(Counter), defaultdict(Counter)
    layout_effects = defaultdict(Counter)
    usage = {}
    for row in episodes:
        scope = row["scope"]
        mass = dict(market)[tuple(row["rounds"])] * dict(prior)[row["arrival"]]
        trials = row["policies"]
        for arm, trial in trials.items():
            rows = trial.get("action_interventions", ())
            legitimate = [r for r in rows if "newly_authorized" in r]
            changed = [r for r in legitimate if r["model"] != r["action"]]
            for weight, label in ((1, "unweighted"), (mass, "weighted")):
                totals[f"{scope}/{label}/{arm}"].update(
                    net=weight * trial["result"]["net"], fees=weight * trial["result"]["audit_fees"],
                    episodes=weight, early=weight * trial["early"],
                    expanded_positions=weight * len(legitimate), delegated=weight * len(changed),
                    already_used_new_action=weight * sum(r["model"] in r["newly_authorized"] for r in legitimate),
                    dependent_histories=weight * sum(r.get("history_requires_evidence", False) for r in rows),
                )
            usage.update({record["id"]: record["rmb"] for record in trial["gateway"]})
        for label, effect in paired_effects(trials).items():
            key = f"{scope}/{label}"
            contrasts[key].update(cases=1, mass=mass, delta=effect, weighted_delta=mass * effect,
                                  positive=int(effect > 0), negative=int(effect < 0))
            layout_effects[key][row["layout"]] += mass * effect
    for key, layouts in layout_effects.items():
        values = list(layouts.values())
        rng = Random(16431)
        reps = sorted(sum(rng.choices(values, k=len(values))) for _ in range(20_000))
        contrasts[key]["descriptive_95pct"] = [reps[500], reps[19_499]]
    return totals, contrasts, {"unique": len(usage), "rmb": round(sum(usage.values()), 8)}


def evaluate(manifest, public, client, workers, reused=None, existing=None):
    markets, notices = priors_from(manifest)
    name, notice = manifest["condition"]
    market, prior = markets[name], notices[notice]
    published = {row["id"]: row for row in public["tasks"]}
    source = commitment(manifest)
    coupled = "coupled-delegate" in manifest["policies"]
    matched = manifest.get("fixed_execution_comparison", False)
    arms = MATCHED_ARMS if matched else COUPLED_ARMS if coupled else ARMS
    if {arm: tuple(treatment) for arm, treatment in manifest["policies"].items()} != arms:
        raise ValueError("The manifest does not describe the configured policy comparison")
    replay = client is None
    holdout = "replicates" in manifest or matched
    if matched:
        parts = MATCHED_OUT.with_suffix("")
    elif holdout:
        parts = REPLICATION_OUT.with_suffix("")
    else:
        parts = COUPLED_OUT.with_suffix("") if coupled else PARTS
    if not replay:
        parts.mkdir(exist_ok=True)
    cases = defaultdict(dict)
    reused_source = None
    if holdout:
        if reused is None or reused["manifest"] != manifest["matched_quotes"]:
            raise ValueError("The reused executions do not match the frozen replication quote cohort")
        reused_source = commitment(reused)
        reused_arms = ("wait-delegate", "early-delegate", "coupled-delegate") if matched else ("wait-delegate", "early-delegate")
        for row in reused["episodes"]:
            trials = {arm: row["policies"][arm] for arm in reused_arms}
            cases[row["id"]][tuple(row["rounds"]), row["arrival"]] = trials
        expected = {(rounds, date) for (rounds, _), (date, _) in product(market, prior)}
        if set(cases) != set(manifest["selection"]) or any(set(case) != expected for case in cases.values()):
            raise ValueError("The reused executions must cover every matched market and notice")
    jobs = [(task, published[task["id"]], public["interface"], market, prior, source, replay, parts, arms, coupled,
             cases[task["id"]], reused_source)
            for task in manifest["rows"]]
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs)), mp_context=get_context("fork"),
                             initializer=executor.initialize_worker, initargs=(client,)) as pool:
        episodes = [row for episode_group in pool.map(evaluate_task, jobs) for row in episode_group]
    totals, contrasts, requests_ = summarize(episodes, market, prior)
    result = {"manifest": source, "model": FLASH, "condition": manifest["condition"], "episodes": episodes,
              "summary": totals, "contrasts": contrasts, "requests": requests_}
    if holdout:
        previous = {record["id"] for archive in (reused, existing) if archive is not None
                    for row in archive["episodes"] for trial in row["policies"].values() for record in trial["gateway"]}
        additional = {record["id"]: record["rmb"] for row in episodes for trial in row["policies"].values()
                      for record in trial["gateway"] if record["id"] not in previous}
        result.update(reused_source=reused_source, extra_requests=len(additional), extra_rmb=round(sum(additional.values()), 8))
    return result


def signed(manifest, public, report):
    # Compare within the same procurement rule, using an episode that actually delegated a decision.
    if manifest.get("fixed_execution_comparison"):
        return {"report": commitment(report),
                **verify_signed(manifest, public, report, arms=("early-delegate", "coupled-structural-delegate"))}
    if "coupled-delegate" in manifest["policies"]:
        return {"report": commitment(report), **verify_signed(manifest, public, report, arms=("wait-delegate", "coupled-delegate"))}
    candidates = []
    for row in report["episodes"]:
        for model, delegated in (("wait-model", "wait-delegate"), ("early-model", "early-delegate")):
            left, right = (row["policies"][arm] for arm in (model, delegated))
            if any(entry.get("model") != entry.get("action", entry.get("model")) for entry in right["action_interventions"]):
                candidates.append((abs(right["result"]["net"] - left["result"]["net"]), row["id"], row, model, delegated))
    if candidates:
        _, _, witness, left, right = max(candidates, key=lambda value: value[:2])
        limited = {**report, "episodes": [witness]}
        return {"report": commitment(report), "intervention": True,
                **verify_signed(manifest, public, limited, arms=(left, right))}
    return {"report": commitment(report), "intervention": False,
            **verify_signed(manifest, public, report, arms=("early-model", "early-delegate"))}


def compare_execution(manifest, report):
    if report["manifest"] != commitment(manifest):
        raise ValueError("The execution capture belongs to another factorial panel")
    markets, notices = priors_from(manifest)
    office, release = manifest["condition"]
    mass_of, arrival_mass = dict(markets[office]), dict(notices[release])
    paired, contrast = defaultdict(dict), defaultdict(Counter)
    witnesses = []
    for row in report["episodes"]:
        scope = row["scope"]
        weight = mass_of[tuple(row["rounds"])] * arrival_mass[row["arrival"]]
        prices = {arm: {**trial, "result": {"net": trial["result"]["audit_fees"]}} for arm, trial in row["policies"].items()}
        net = paired_effects(row["policies"])
        fees = paired_effects(prices)
        for rule, value in net.items():
            contrast[f"{scope}/{rule}"].update(cases=1, mass=weight, fees=weight * fees[rule],
                                               settlement=weight * (value + fees[rule]), net=weight * value)
        cell = row["layout"], tuple(row["rounds"]), row["arrival"]
        if scope in paired[cell]:
            raise ValueError("The same quote is repeated in a certificate-depth arm")
        paired[cell][scope] = weight * net["interaction"]
        for left, right in (("wait-model", "wait-delegate"), ("early-model", "early-delegate")):
            model, delegated = (row["policies"][arm] for arm in (left, right))
            difference = next(((a, b) for a, b in zip(model["requests"], delegated["requests"]) if a != b), None)
            if difference is None:
                if model["requests"] != delegated["requests"] or model["result"] != delegated["result"]:
                    raise ValueError("An identical tool prefix with identical requests changed the signed outcome")
            else:
                a, b = difference
                if (a["round"], a["stage"]) != (b["round"], b["stage"]) or "action" not in a["request"] or "action" not in b["request"]:
                    raise ValueError("Delegation first changed something other than a legal trade action")
                if not any(d["round"] == b["round"] and d.get("model") == a["request"]["action"]
                           and d.get("action") == b["request"]["action"] and d["action"] in d["newly_authorized"]
                           for d in delegated["action_interventions"]):
                    raise ValueError("The first changed trade was not backed by newly certified authority")
                witnesses.append({"id": row["id"], "scope": scope, "arrival": row["arrival"], "rounds": row["rounds"],
                                  "procurement": left, "round": b["round"], "model": a["request"]["action"],
                                  "delegated": b["request"]["action"], "effect": delegated["result"]["net"] - model["result"]["net"]})
    if any(set(cell) != set(SCOPES) for cell in paired.values()):
        raise ValueError("The certificate-depth interaction must compare both scopes at the same quote")
    effects = defaultdict(int)
    for (layout, _, _), values in paired.items():
        effects[layout] += values["briefed"] - values["full"]
    samples = list(effects.values())
    rng = Random(16431)
    replicates = sorted(sum(rng.choices(samples, k=len(samples))) for _ in range(20_000))
    return {"source": commitment(report), "summary": contrast, "first_changed_trades": witnesses,
            "briefed_minus_full_interaction": {"weighted_delta": sum(samples), "layouts": effects,
                                                "descriptive_95pct": [replicates[500], replicates[19499]]}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--live", action="store_true")
    mode.add_argument("--replay", action="store_true")
    mode.add_argument("--signed", action="store_true")
    mode.add_argument("--diagnose", action="store_true")
    experiment = parser.add_mutually_exclusive_group()
    experiment.add_argument("--coupled", action="store_true")
    experiment.add_argument("--replicate", action="store_true")
    experiment.add_argument("--matched", action="store_true")
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--workers", default=10, type=int)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Use at least one worker")
    manifest_path, public_path = (COUPLED_MANIFEST, COUPLED_PUBLIC) if args.coupled else (MANIFEST, PUBLIC)
    output, native = (COUPLED_OUT, COUPLED_NATIVE) if args.coupled else (OUT, NATIVE)
    diagnostics = DIAGNOSTICS
    if args.replicate:
        manifest_path, public_path = REPLICATION_MANIFEST, COUPLED_PUBLIC
        output, native, diagnostics = REPLICATION_OUT, REPLICATION_NATIVE, REPLICATION_DIAGNOSTICS
    if args.matched:
        manifest_path, public_path = MATCHED_MANIFEST, COUPLED_PUBLIC
        output, native = MATCHED_OUT, MATCHED_NATIVE
    if args.diagnose and (args.coupled or args.matched):
        parser.error("The four-way split is defined for the factorial execution panel")
    if args.prepare:
        if args.replicate or args.matched:
            quotes = billing.load(COUPLED_MANIFEST)
            public = billing.load(COUPLED_PUBLIC)
            manifest = {**quotes, "matched_quotes": commitment(quotes)}
            if args.matched:
                manifest.update(policies=MATCHED_ARMS, fixed_execution_comparison=True)
            else:
                manifest.update(policies=ARMS, replicates=commitment(billing.load(MANIFEST)))
        else:
            manifest, public = prepare(coupled=args.coupled)
        save_or_check(manifest_path, manifest, args.record)
        save_or_check(public_path, public, args.record)
        print(encode({"manifest": commitment(manifest), "tasks": len(manifest["rows"])}))
    else:
        manifest, public = billing.load(manifest_path), billing.load(public_path)
        if args.signed:
            result = signed(manifest, public, billing.load(output))
            save_or_check(native, result, args.record)
            print(encode(result))
        elif args.diagnose:
            result = compare_execution(manifest, billing.load(output))
            save_or_check(diagnostics, result, args.record)
            print(encode(result))
        else:
            client = RetryingCampus(FLASH, flash_output_cap=ANSWER_LIMIT) if args.live else None
            reused = billing.load(COUPLED_OUT) if args.replicate or args.matched else None
            existing = billing.load(REPLICATION_OUT) if args.matched and REPLICATION_OUT.exists() else None
            result = evaluate(manifest, public, client, args.workers, reused=reused, existing=existing)
            save_or_check(output, result, args.record)
            print(encode({key: result[key] for key in ("summary", "contrasts", "requests")}))
