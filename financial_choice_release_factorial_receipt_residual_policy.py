"""Fit bounded execution residuals and replay them on untouched procurement cohorts."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from financial_choice_release_factorial_bench import (
    BALANCED_OUT, PRICES, TRANSFER_RULES, TRANSFER_TASKS, billing, commitment, encode, make_manifest, menu, save_or_check,
)
from financial_choice_release_factorial_future_booking import MATCHED, MIX, REPORT as FUTURE_REPORT
from financial_choice_release_factorial_future_booking_transfer import SEED, held_layouts
from financial_choice_release_factorial_notice_oracle import solve
from financial_choice_release_factorial_receipt_residual import (
    DATA, DEV, FEATURES, FITS, HELD, KINDS, NEW_DEADLINE, REPORT, SUPPORT, TRAIN_CONDITIONS,
    PublicEconomics, features_at, load_tasks, run, study_cases,
)
from financial_choice_release_factorial_selective_arrival_native import replay_plans
from financial_choice_release_opportunity_gate import estimate, fit
from financial_choice_release_value import preferred_lookup

OFFLINE = FUTURE_REPORT.with_name(f"{FUTURE_REPORT.stem}_residual_choice_replay.json")
NATIVE = FUTURE_REPORT.with_name(f"{FUTURE_REPORT.stem}_residual_native.json")
DECOMPOSE = FUTURE_REPORT.with_name(f"{FUTURE_REPORT.stem}_residual_decomposition.json")
DECOMPOSE_OFFLINE = FUTURE_REPORT.with_name(f"{FUTURE_REPORT.stem}_residual_decomposition_replay.json")
ARMS = tuple(f"{condition}/{kind}" for condition in TRAIN_CONDITIONS for kind in KINDS)
RESTRICTIONS = tuple(f"{condition}/time-supported+{kind}" for condition in TRAIN_CONDITIONS for kind in ("probe", "timing"))


def fit_support(samples):
    points = np.array([[sample["features"]["current"][key] for key in SUPPORT] for sample in samples])
    center, scale = points.mean(axis=0), points.std(axis=0)
    scale = np.where(scale > 1e-9, scale, 1)
    points = (points - center) / scale
    labels = np.array([sample["group"] for sample in samples])
    distances = np.max(np.abs(points[:, None] - points[None, :]), axis=2)
    distances[labels[:, None] == labels[None, :]] = np.inf
    closest = distances.min(axis=1)
    if not np.isfinite(closest).all():
        raise ValueError("Support estimation needs more than one training cohort")
    return {"center": center.tolist(), "scale": scale.tolist(), "points": points.tolist(),
            "radius": float(np.quantile(closest, 0.9, method="higher"))}


def fit_folds(data):
    folds = {}
    for held in sorted({group["domain"] for group in data["rows"]}):
        for fee in PRICES:
            for condition in TRAIN_CONDITIONS:
                groups = [group for group in data["rows"] if group["condition"] == condition and group["fee"] != fee
                          and group["domain"] != held]
                samples = [{"features": {"current": choice["features"]}, "round": step["round"],
                            "group": group["worlds"][0], "target": choice["gain"] - choice["features"]["structured_margin"]}
                           for group in groups for step in group["steps"] for choice in step["choices"].values()]
                if not samples:
                    raise ValueError("No training data remains after holding out the family and fee")
                folds[f"{condition}/{held}/fee-{fee}"] = {
                    "regression": fit(samples, FEATURES, include_stale=False, target=lambda row: row["target"]),
                    "max_adjustment": float(np.quantile([abs(row["target"]) for row in samples], 0.9)),
                    "rounds": sorted({sample["round"] for sample in samples}),
                    "leads": sorted({sample["features"]["current"]["rounds_to_notice"] for sample in samples}),
                    "support": fit_support(samples), "actions": len(samples),
                    "groups": sorted({sample["group"] for sample in samples}),
                }
    return {"source": commitment(data), "folds": folds}


def support_reason(features, fold, step, kind):
    if not features or kind == "residual":
        return "covered"
    leads = {row["rounds_to_notice"] for row in features.values()}
    if step not in fold["rounds"] or not leads <= set(fold["leads"]):
        return "timing"
    if kind == "state-supported":
        support = fold["support"]
        query = (np.array([[row[k] for k in SUPPORT] for row in features.values()]) - support["center"]) / support["scale"]
        nearest = np.max(np.abs(query[:, None] - np.array(support["points"])[None, :]), axis=2).min(axis=1)
        if np.any(nearest > support["radius"] + 1e-9):
            return "state"
    return "covered"


def policy_scores(features, fold, step, kind):
    gate = kind.split("+")[0] if kind else None
    reason = support_reason(features, fold, step, gate) if fold is not None else "baseline"
    scores = {probe: row["structured_margin"] for probe, row in features.items()}
    if fold is not None and reason == "covered":
        if "thresholds" in fold:
            offset = fold["thresholds"][gate]
            scores = {probe: score - offset for probe, score in scores.items()}
        else:
            limit = fold["max_adjustment"]
            for probe, row in features.items():
                delta = estimate(fold["regression"], row)
                scores[probe] += min(limit, max(-limit, delta))
    return scores, reason


def decide(scores):
    return preferred_lookup(((probe, scores[probe]) for probe in menu() if probe in scores), 0.0)


def acquisition(features, fold, step, kind):
    updated, reason = policy_scores(features, fold, step, kind)
    restriction = kind.partition("+")[2] if kind else ""
    if not restriction:
        return decide(updated), reason
    base = {probe: row["structured_margin"] for probe, row in features.items()}
    if restriction == "probe":
        if decide(base) is None:
            return None, reason
        return preferred_lookup(((probe, updated[probe]) for probe in menu() if probe in updated), -np.inf), reason
    if decide(updated) is None:
        return None, reason
    return preferred_lookup(((probe, base[probe]) for probe in menu() if probe in base), -np.inf), reason


def routes_for(group, fitted, arms=ARMS):
    routes = {MATCHED: (None, None)}
    for arm in arms:
        source, kind = arm.split("/")
        routes[arm] = (fitted["folds"][f"{source}/{group['domain']}/fee-{group['fee']}"], kind)
    return routes


def play_options(group, fold, kind):
    visits = Counter()
    for step in group["steps"]:
        if not step["choices"]:
            continue
        features = {int(probe): candidate["features"] for probe, candidate in step["choices"].items()}
        probe, reason = acquisition(features, fold, step["round"], kind)
        visits.update((reason,))
        if probe is not None:
            return {"action": [step["round"], probe], "values": step["choices"][str(probe)]["net"], "visits": visits}
    return {"action": None, "values": group["wait"], "visits": visits}


def check_sources(data, fitted):
    if fitted["source"] != commitment(data):
        raise ValueError("The registered residual model belongs to a different execution panel")
    original = {condition: {group["worlds"][0]: group for group in data["rows"] if group["condition"] == condition}
                for condition in TRAIN_CONDITIONS}
    for name, model in fitted["folds"].items():
        condition, domain, price = name.split("/")
        fee = int(price.removeprefix("fee-"))
        expected = sorted(uid for uid, group in original[condition].items() if group["domain"] != domain and group["fee"] != fee
                          and any(step["choices"] for step in group["steps"]))
        if model["groups"] != expected:
            raise ValueError("The calibration fold does not respect its family and fee holdout")


def offline(data, fitted, arms=ARMS):
    check_sources(data, fitted)
    totals, quality = defaultdict(Counter), defaultdict(Counter)
    for group in data["rows"]:
        if group["condition"] in TRAIN_CONDITIONS:
            continue
        wait = sum(group["wait"])
        base = play_options(group, None, None)
        for arm, (fold, kind) in routes_for(group, fitted, arms).items():
            value = play_options(group, fold, kind)
            net, visits = sum(value["values"]), value["visits"]
            for bucket in (group["condition"], f"{group['condition']}/{group['domain']}", f"{group['condition']}/fee-{group['fee']}"):
                totals[f"{bucket}/{arm}"].update(groups=1, worlds=len(group["worlds"]), gain=net - wait,
                                                changes=int(value["action"] != base["action"]),
                                                wins=int(net > sum(base["values"])), losses=int(net < sum(base["values"])),
                                                early_purchases=len(group["worlds"]) if value["action"] is not None else 0,
                                                covered=visits["covered"], timing_fallback=visits["timing"],
                                                state_fallback=visits["state"], baseline=visits["baseline"])
                if arms == RESTRICTIONS:
                    old_round = None if base["action"] is None else base["action"][0]
                    new_round = None if value["action"] is None else value["action"][0]
                    totals[f"{bucket}/{arm}"].update(timing_changes=int(old_round != new_round),
                        same_round_probe_changes=int(old_round == new_round and value["action"] != base["action"]))
                    if kind and kind.endswith("+probe") and old_round != new_round:
                        raise ValueError("A probe-only correction moved the first purchase to a different round")
            for step in group["steps"]:
                features = {int(probe): choice["features"] for probe, choice in step["choices"].items()}
                adjusted, _ = policy_scores(features, fold, step["round"], kind)
                for probe, score in adjusted.items():
                    actual = step["choices"][str(probe)]["gain"]
                    quality[f"{group['condition']}/{arm}"].update(options=1, absolute_error=abs(actual - score),
                                                                   sign_errors=int((actual > 0) != (score > 0)))
    return {"source": commitment(data), "fits": commitment(fitted), "summary": totals, "forecast_quality": quality}


def replay_group(case, market, world, group, cards, bank, fitted, *, wire=None, arms=ARMS):
    routes = routes_for(group, fitted, arms)
    date = group["notice"]
    expected = [{probe: row["features"] for probe, row in step["choices"].items()} for step in group["steps"]]

    def selector(fold, kind):
        def choose(state, legal, scores):
            features = features_at(market, world, date, state, legal, scores)
            if {str(probe): row for probe, row in features.items()} != expected[state.round]:
                raise ValueError("A calibrated agent saw a different scoring state before its first receipt")
            return acquisition(features, fold, state.round, kind)[0]

        return choose

    return run(case, world, cards, bank, date, {arm: selector(*routes[arm]) for arm in arms},
               additional=(MATCHED, MIX), wire=wire)


def verify_cell(cell):
    layout, groups, tasks, fitted, arms = cell
    case = study_cases()[layout]
    market, cards, bank = PublicEconomics(case), billing.load(BALANCED_OUT)["cards"], {}
    output = []
    for group in groups:
        routes = routes_for(group, fitted, arms)
        expected = {arm: play_options(group, fold, kind) for arm, (fold, kind) in routes.items()}
        worlds = [tasks[uid] for uid in group["worlds"]]
        date = group["notice"]
        upper = solve(case, worlds, at=date, pre_release_limit=1)
        sums, rows = Counter(), []
        for idx, world in enumerate(worlds):
            outcome = replay_group(case, market, world, group, cards, bank, fitted, arms=arms)
            summary = {}
            for arm, ledger in outcome["summary"].items():
                early = [receipt[:2] for receipt in outcome["receipts"][arm] if receipt[0] < date]
                if arm in expected:
                    action = expected[arm]["action"]
                    if early != ([action] if action is not None else []) or ledger["net"] != expected[arm]["values"][idx]:
                        raise ValueError("The calibrated live controller did not reproduce its executable branch")
                sums[arm] += ledger["net"]
                summary[arm] = {"net": ledger["net"], "fees": ledger["audit_fees"], "early": early}
            rows.append({"id": world["id"], "wait": group["wait"][idx], "outcomes": summary})
        if max(sums.values()) > upper["adapt"] or max(group["hindsight"], sum(group["wait"])) > upper["adapt"]:
            raise ValueError("An evaluated policy or forced branch exceeded the grouped timeline bound")
        output.append({"condition": group["condition"], "layout": layout, "domain": group["domain"], "fee": group["fee"],
                       "notice": date, "worlds": rows, "upper": upper["adapt"]})
    return output


def evaluate_online(data, fitted, workers, arms=ARMS):
    check_sources(data, fitted)
    tasks = load_tasks()[0]
    groups = defaultdict(list)
    for group in data["rows"]:
        if group["condition"] not in TRAIN_CONDITIONS:
            groups[group["layout"]].append(group)
    jobs = [(layout, rows, {uid: tasks[uid] for row in rows for uid in row["worlds"]}, fitted, arms)
            for layout, rows in sorted(groups.items())]
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
        results = [row for group in pool.map(verify_cell, jobs) for row in group]
    totals = defaultdict(Counter)
    for group in results:
        for world in group["worlds"]:
            for arm, value in world["outcomes"].items():
                base = world["outcomes"][MATCHED]
                for bucket in (group["condition"], f"{group['condition']}/{group['domain']}", f"{group['condition']}/fee-{group['fee']}"):
                    totals[f"{bucket}/{arm}"].update(cases=1, gain=value["net"] - world["wait"], relative=value["net"] - base["net"],
                                                     early=len(value["early"]), fees=value["fees"],
                                                     harmed=int(value["net"] < base["net"]))
    return {"source": commitment(data), "fits": commitment(fitted), "summary": totals, "groups": results}


def signed(data, fitted, report):
    check_sources(data, fitted)
    if report["source"] != commitment(data) or report["fits"] != commitment(fitted):
        raise ValueError("The signed run needs the registered residual results")
    groups = {(group["condition"], world): group for group in data["rows"] for world in group["worlds"]}
    tasks, cases = load_tasks()[0], study_cases()
    cards = billing.load(BALANCED_OUT)["cards"]
    public = billing.load(TRANSFER_TASKS)
    _, quotes = make_manifest(held_layouts(), seeds=(SEED,), rule_ids=TRANSFER_RULES, series="release-future-booking-holdout-v1")
    if commitment(public["interface"]) != commitment(quotes["interface"]):
        raise ValueError("The signed witness cohorts have different public tool menus")
    public = {**public, "tasks": public["tasks"] + quotes["tasks"]}
    plans = []
    for condition in (HELD, NEW_DEADLINE):
        worlds = [world for group in report["groups"] if group["condition"] == condition for world in group["worlds"]]
        guarded = f"{DEV}/state-supported"
        unguarded = f"{DEV}/residual"
        comparators = (MATCHED, guarded) if any(w["outcomes"][MATCHED] != w["outcomes"][guarded] for w in worlds) else (unguarded, guarded)
        a, b = comparators
        chosen = max(worlds, key=lambda world: abs(world["outcomes"][a]["net"] - world["outcomes"][b]["net"]))
        uid = chosen["id"]
        world, group = tasks[uid], groups[condition, uid]
        case = cases[world["layout"]]
        outcome = replay_group(case, PublicEconomics(case), world, group, cards, {}, fitted)
        prior = ((0, 1), (group["notice"], 1))
        for arm in comparators:
            score, receipts = outcome["summary"][arm], outcome["receipts"][arm]
            recorded = chosen["outcomes"][arm]
            if (score["net"], score["audit_fees"]) != (recorded["net"], recorded["fees"]):
                raise ValueError("A signed calibration witness does not match the online result")
            probes = {step: history for step, history, _ in receipts}
            actions = [(decision[0], probes.get(step, -1)) for step, decision in enumerate(outcome["decisions"][arm])]
            plans.append((uid, case, world, arm, prior, actions, {"receipts": receipts, **recorded}))
    return {"report": commitment(report), "witnesses": replay_plans(plans, public)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--fit", action="store_true")
    modes.add_argument("--offline", action="store_true")
    modes.add_argument("--native", action="store_true")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--decompose", action="store_true", help="keep either receipt timing or identity fixed to its structured choice")
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("The worker count must be positive")
    if args.decompose and (args.fit or args.native):
        parser.error("Decision decomposition reuses the fitted model for offline or online comparison")
    arms = RESTRICTIONS if args.decompose else ARMS
    data = billing.load(DATA)
    if args.fit:
        result = fit_folds(data)
        save_or_check(FITS, result, args.record)
        print(encode({key: value["actions"] for key, value in result["folds"].items()}))
    elif args.offline:
        result = offline(data, billing.load(FITS), arms)
        save_or_check(DECOMPOSE_OFFLINE if args.decompose else OFFLINE, result, args.record)
        print(encode({key: row for key, row in result["summary"].items() if key.count("/") <= 2}))
    elif args.native:
        result = signed(data, billing.load(FITS), billing.load(REPORT))
        save_or_check(NATIVE, result, args.record)
        print(encode(result))
    else:
        result = evaluate_online(data, billing.load(FITS), args.workers, arms)
        save_or_check(DECOMPOSE if args.decompose else REPORT, result, args.record)
        print(encode({key: row for key, row in result["summary"].items() if key.count("/") <= 2}))
