"""Test one-step executor valuation on unseen settlements under verifier outages."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from itertools import product
from multiprocessing import get_context
from random import Random

import requests

from campus_api import FLASH, Campus
from financial_choice_release_factorial_actor_policy import ActorScorer, CONDITIONAL, VETO
from financial_choice_release_factorial_arrival_flash import ANSWER_LIMIT
from financial_choice_release_factorial_bench import BALANCED_OUT, PRICES, ROOT, TRANSFER_RULES, billing, commitment, encode, save_or_check
from financial_choice_release_factorial_market import cohort, market_layouts, priors_from
from financial_choice_release_factorial_market_eval import (
    ADAPT, COMMON_OPENING, FIRST_OPEN, PRIMARY, WAIT, MarketFlash, audit_prefixes, run_episode, verify_signed,
)
from financial_choice_release_factorial_market_policy import Procurement
from financial_choice_release_factorial_reference_rollout import MIX, REFERENCE, ReferenceProcurement, RolloutScorer

MANIFEST = ROOT / "financial_choice_release_factorial_executor_manifest.json"
PUBLIC = ROOT / "financial_choice_release_factorial_executor_tasks.json"
REPORT = ROOT / "financial_choice_release_factorial_executor_valuation.json"
PARTS = REPORT.with_suffix("")
SIGNED = ROOT / "financial_choice_release_factorial_executor_valuation_native.json"
ROLLOUT_MANIFEST = ROOT / "financial_choice_release_factorial_actor_rollout_manifest.json"
ROLLOUT_PUBLIC = ROOT / "financial_choice_release_factorial_actor_rollout_tasks.json"
ROLLOUT_REPORT = ROOT / "financial_choice_release_factorial_actor_rollout.json"
ROLLOUT_SIGNED = ROOT / "financial_choice_release_factorial_actor_rollout_native.json"
BRIEFED_MANIFEST = ROOT / "financial_choice_release_factorial_actor_rollout_briefed_manifest.json"
BRIEFED_PUBLIC = ROOT / "financial_choice_release_factorial_actor_rollout_briefed_tasks.json"
BRIEFED_REPORT = ROOT / "financial_choice_release_factorial_actor_rollout_briefed.json"
BRIEFED_SIGNED = ROOT / "financial_choice_release_factorial_actor_rollout_briefed_native.json"
SEEDS = (16, 17)
ROLLOUT_SEEDS = (18, 19)
ARMS = (ADAPT, FIRST_OPEN, VETO, CONDITIONAL)
ROLLOUT_ARMS = (ADAPT, WAIT, REFERENCE, MIX)
CONDITIONS = (PRIMARY, COMMON_OPENING)
_CLIENT = None


def initialize_worker(client):
    global _CLIENT
    _CLIENT = client


def prepare(*, rollout=False, briefed=False):
    seeds, series = (ROLLOUT_SEEDS, "release-executor-rollout-v1") if rollout else (SEEDS, "release-executor-valuation-v1")
    scopes = ("full", "briefed") if briefed else ("full",)
    manifest, public = cohort(seeds=seeds, series=series, scopes=scopes)
    certificate = "briefed" if briefed else "full"
    rows = {(r["layout"], r["seed"], r["fee"], r["rule"]): r for r in manifest["rows"] if r["scope"] == certificate}
    selected = [
        rows[layout, seeds[(i // 2) % 2], PRICES[i % 2], TRANSFER_RULES[(i + 1) % 4]]["id"]
        for i, layout in enumerate(sorted(market_layouts()))
    ]
    manifest |= {"selection": selected, "conditions": CONDITIONS}
    if briefed:
        unrestricted = billing.load(ROLLOUT_MANIFEST)
        paired = {row["id"]: row for row in unrestricted["rows"]}
        mirror = [rows[paired[uid]["layout"], paired[uid]["seed"], paired[uid]["fee"], paired[uid]["rule"]]["id"]
                  for uid in unrestricted["selection"]]
        if mirror != selected:
            raise ValueError("The briefed cohort did not preserve the full-scope quote assignments")
        manifest |= {"scope_variant": certificate, "paired_with": commitment(unrestricted)}
    if rollout:
        imitation = billing.load(ROOT / "financial_choice_release_factorial_executor_imitation.json")
        if imitation["capture"] != commitment(billing.load(REPORT)):
            raise ValueError("The reference action agreement was measured on a different cohort")
        rates = imitation["summary"]["all"]
        manifest |= {"policies": ROLLOUT_ARMS, "rollout_weights": {REFERENCE: 0, MIX: 1 - rates["reference"] / rates["samples"]},
                     "training": commitment(imitation)}
    else:
        manifest |= {"policies": ARMS, "previews": "top structural receipt, two possible answers, and no purchase"}
    return manifest, public


def evaluate_task(job):
    task, published, interface, market, prior, condition, seal, mode, arms, weights, parts = job
    filename = parts / f"{task['id']}-{condition[0]}.json"
    metadata = {"source": seal, "task": task["id"], "condition": list(condition), "policies": list(arms)}
    if filename.exists() and mode == "live":
        frozen = billing.load(filename)
        if any(frozen[key] != value for key, value in metadata.items()):
            raise ValueError("The live executor checkpoint is not from this cohort")
        return frozen["episodes"]

    case = market_layouts()[task["layout"]]
    args = (case, billing.load(BALANCED_OUT)["cards"], task["fee"], task["response_calendar"])
    planner = Procurement(*args)
    projected = {arm: ReferenceProcurement(*args, greedy_weight=weight) for arm, weight in weights.items()}
    client = copy(_CLIENT) if _CLIENT is not None else None
    if client is not None:
        client.session = requests.Session()
        client.session.trust_env = False
    tag = f"executor-v1-{condition[0]}-{task['id']}"
    outcomes = {}
    try:
        for (rounds, _), (date, _) in product(market, prior):
            scores = {}
            for arm in arms:
                scorer = ActorScorer(arm) if arm in (VETO, CONDITIONAL) else None
                if arm in projected:
                    scorer = RolloutScorer(projected[arm])
                scores[arm] = run_episode(case, task, published, interface, rounds, date, prior, market, arm,
                                          planner, MarketFlash(tag, client), scorer=scorer)
            outcomes[rounds, date] = scores
    finally:
        if client is not None:
            client.session.close()
    audit_prefixes(outcomes)
    rows = [{"id": task["id"], "rounds": rounds, "arrival": date, "policies": scores,
             "condition": condition} for (rounds, date), scores in outcomes.items()]
    save_or_check(filename, {**metadata, "episodes": rows}, mode == "live")
    return rows


def summarize(episodes, markets, notices, layouts):
    totals, contrasts = defaultdict(Counter), defaultdict(Counter)
    effects = defaultdict(lambda: defaultdict(int))
    execution, preview = {}, {}
    for row in episodes:
        market, notice = row["condition"]
        weight = dict(markets[market])[tuple(row["rounds"])] * dict(notices[notice])[row["arrival"]]
        runs = row["policies"]
        base = runs[ADAPT]["result"]["net"]
        for arm, run in runs.items():
            execution.update({r["id"]: r["rmb"] for r in run["gateway"]})
            preview.update({r["id"]: r["rmb"] for r in run.get("counterfactual_gateway", ())})
            net = run["result"]["net"]
            values = {"net": net, "gain": net - base, "wins": int(net > base), "losses": int(net < base),
                      "early": run["early"], "fees": run["result"]["audit_fees"], "episodes": 1}
            for unit, label in ((1, "unweighted"), (weight, "weighted")):
                totals[f"{market}/{label}/{arm}"].update({key: unit * value for key, value in values.items()})
            effects[f"{market}/{arm}"][layouts[row["id"]]] += weight * (net - base)
            for estimate in run.get("counterfactuals", ()):
                paid = estimate["structural_margin"] > 1e-9
                predicted = estimate["conditional_margin"] > 1e-9
                contrasts[f"{market}/{arm}"].update(considered=1, structural_positive=paid, conditional_positive=predicted,
                                                     veto_positive=int(estimate["veto_margin"] > 1e-9),
                                                     model_changes_action=int(len({b["action"] for b in estimate["branches"]}
                                                                                  | {estimate["wait"]["action"]}) > 1))
    intervals = {}
    for key, contrast in effects.items():
        values = list(contrast.values())
        rng = Random(16431)
        replicates = sorted(sum(rng.choices(values, k=len(values))) for _ in range(20_000))
        intervals[key] = {"gain": sum(values), "positive_layouts": sum(v > 0 for v in values),
                          "negative_layouts": sum(v < 0 for v in values),
                          "descriptive_95pct": [replicates[500], replicates[19_499]]}
    incremental = {uid: value for uid, value in preview.items() if uid not in execution}
    union = execution | preview
    requests_ = {"unique": len(union), "rmb": round(sum(union.values()), 8), "preview_only": len(incremental),
                 "preview_only_rmb": round(sum(incremental.values()), 8)}
    return totals, contrasts, intervals, requests_


def evaluate(manifest, public, client, workers):
    source = commitment(manifest)
    selected = set(manifest["selection"])
    tasks = sorted((task for task in manifest["rows"] if task["id"] in selected), key=lambda row: row["id"])
    published = {task["id"]: task for task in public["tasks"]}
    markets, notices = priors_from(manifest)
    mode = "live" if client is not None else "replay"
    weights = manifest.get("rollout_weights", {})
    parts = (BRIEFED_REPORT.with_suffix("") if manifest.get("scope_variant") == "briefed"
             else ROLLOUT_REPORT.with_suffix("") if weights else PARTS)
    if client is not None:
        parts.mkdir(exist_ok=True)
    jobs = [(task, published[task["id"]], public["interface"], markets[cond[0]], notices[cond[1]],
             tuple(cond), source, mode, tuple(manifest["policies"]), weights, parts)
            for task, cond in product(tasks, manifest["conditions"])]
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs)), mp_context=get_context("fork"),
                             initializer=initialize_worker, initargs=(client,)) as pool:
        episodes = [episode for group in pool.map(evaluate_task, jobs) for episode in group]
    totals, contrasts, intervals, requests_ = summarize(episodes, markets, notices, {r["id"]: r["layout"] for r in tasks})
    return {"manifest": source, "model": FLASH, "selection": sorted(selected), "requests": requests_,
            "summary": totals, "valuation": contrasts, "paired_layouts": intervals, "episodes": episodes}


def signed(manifest, public, report):
    if report["manifest"] != commitment(manifest):
        raise ValueError("The executor archive does not match the frozen holdout")
    rows = [episode for episode in report["episodes"] if tuple(episode["condition"]) == COMMON_OPENING]
    arms = (ADAPT, MIX) if manifest.get("rollout_weights") else (FIRST_OPEN, ADAPT)
    return {"report": commitment(report),
            **verify_signed(manifest, public, {"manifest": report["manifest"], "condition": COMMON_OPENING, "episodes": rows},
                            arms=arms)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--live", action="store_true")
    mode.add_argument("--replay", action="store_true")
    mode.add_argument("--signed", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--rollout", action="store_true")
    parser.add_argument("--briefed", action="store_true")
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Use at least one worker")
    if args.briefed and not args.rollout:
        parser.error("The matched briefed cohort is a reference-rollout experiment")
    if args.briefed:
        manifests, result_path, signed_path = (BRIEFED_MANIFEST, BRIEFED_PUBLIC), BRIEFED_REPORT, BRIEFED_SIGNED
    elif args.rollout:
        manifests, result_path, signed_path = (ROLLOUT_MANIFEST, ROLLOUT_PUBLIC), ROLLOUT_REPORT, ROLLOUT_SIGNED
    else:
        manifests, result_path, signed_path = (MANIFEST, PUBLIC), REPORT, SIGNED
    if args.prepare:
        manifest, public = prepare(rollout=args.rollout, briefed=args.briefed)
        save_or_check(manifests[0], manifest, args.record)
        save_or_check(manifests[1], public, args.record)
        print(encode({"manifest": commitment(manifest), "selected": len(manifest["selection"])}))
    else:
        manifest, public = map(billing.load, manifests)
        if args.signed:
            report = signed(manifest, public, billing.load(result_path))
            save_or_check(signed_path, report, args.record)
            print(encode(report))
        else:
            client = Campus(FLASH, flash_output_cap=ANSWER_LIMIT) if args.live else None
            report = evaluate(manifest, public, client, args.workers)
            save_or_check(result_path, report, args.record)
            print(encode({key: report[key] for key in ("summary", "valuation", "paired_layouts", "requests")}))
