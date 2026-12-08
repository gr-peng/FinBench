"""Isolate the timing value of an early receipt when available cash is revealed online."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

from financial_choice_release_factorial_arrival_bound import solve_arrivals
from financial_choice_release_factorial_bench import BALANCED_OUT, FOCUS, billing, commitment, encode, hindsight, save_or_check, tape
from financial_choice_release_factorial_multidate import (
    ARMS, PROFILES, THRESHOLD_FITS, TRUTH, WAIT, evaluate_task, group_cases, load_cohort, models, study_cases, verify_prefixes,
)
from financial_choice_release_factorial_multidate import REPORT as MULTIDATE
from financial_choice_release_factorial_notice import simulate

REPORT = MULTIDATE.with_name(f"{MULTIDATE.stem}_wallet_timing_conditions.json")
PILOT = MULTIDATE.with_name(f"{MULTIDATE.stem}_wallet_timing_online.json")
SIGNAL_REPORT = MULTIDATE.with_name(f"{MULTIDATE.stem}_wallet_timing_signal.json")
AUDIT = MULTIDATE.with_name(f"{MULTIDATE.stem}_wallet_timing_audit.json")
CONDITIONS = {
    "isolated-six": {"early-cash": (0, 6, 0, 0), "late-cash": (0, 0, 6, 6)},
    "retain-opening": {"early-cash": (None, None, 0, None), "late-cash": (None, 0, None, None)},
    "empty-opening": {"early-cash": (0, None, 0, None), "late-cash": (0, 0, None, None)},
    "disjoint-four": {"early-cash": (0, 4, 0, 4), "late-cash": (0, 0, 4, 4)},
}
ONLINE_CONDITION = "retain-opening"
CASH_SIGNAL = "cash-conditioned-procurement"


def next_round_cash(step, wallet):
    # A positive round-1 balance places this episode's announced cash interruption at round 2.
    return ((2, 0),) if step == 1 and wallet.cash > 0 else ()


def wallet_world(case, task, name, prefix):
    length = len(task["response_calendar"])
    cash = tuple(wallet.cash for _, epoch, wallet, _, _ in tape(task)(case, task["seed"], length) if epoch == FOCUS)
    realized = tuple(cash[step] if value is None else value for step, value in enumerate(prefix))
    return {**task, "wallet_path": name, "cash_by_round": realized + cash[len(prefix):]}


def variants(case, tasks, condition):
    paths = CONDITIONS[condition]
    return {name: [wallet_world(case, task, name, prefix) for task in tasks] for name, prefix in paths.items()}


def wallet_bounds(case, tasks, prior, condition):
    branches = variants(case, tasks, condition)
    worlds = [row for branch in branches.values() for row in branch]
    joint = solve_arrivals(case, worlds, 1, prior, fixed_timing=True, public_wallets=True)
    separate = {name: solve_arrivals(case, branch, 1, prior, fixed_timing=True) for name, branch in branches.items()}
    best_fixed = max(joint["fixed_timing"].values())
    revealed = sum(row["adapt"] for row in separate.values())
    if (any(max(row["fixed_timing"].values()) != row["adapt"] for row in separate.values())
            or not joint["wait"] <= best_fixed <= joint["adapt"] <= revealed):
        raise ValueError("The wallet timing control violates the fixed-slot and revelation bounds")
    return {**joint, "best_fixed": best_fixed, "known_wallet_path": revealed, "deterministic_controls": separate}


def evaluate(case, tasks, prior, fitted, exact, condition):
    cards = billing.load(BALANCED_OUT)["cards"]
    totals, outcomes, bank = Counter(), {}, {}
    for name, branch in variants(case, tasks, condition).items():
        for task in branch:
            task["hindsight"] = hindsight(case, task, task["entry_credit"], ("shared",))
            by_date = {date: evaluate_task(case, task, cards, bank, prior, date, fitted) for date, _ in prior}
            verify_prefixes(by_date)
            for date, weight in prior:
                result = by_date[date]
                for arm in ARMS:
                    k = task["id"], date, arm
                    early = tuple(r for r in result["receipts"][arm] if r[0] < date)
                    common = result["decisions"][arm][:1], tuple(r for r in early if r[0] < 1)
                    if common != outcomes.setdefault(k, common):
                        raise ValueError("A policy anticipated a wallet change before it became observable")
                    totals[arm] += weight * result["summary"][arm]["net"]
    if totals[WAIT] > exact["wait"] or max(totals.values()) > exact["adapt"]:
        raise ValueError("Online wallet policies exceeded a nonanticipating value bound")
    return totals


def evaluate_signal(case, tasks, prior, exact):
    cards = billing.load(BALANCED_OUT)["cards"]
    model = models(prior)[TRUTH]
    bank, outcomes, totals = {}, [], Counter()
    for name, branch in variants(case, tasks, ONLINE_CONDITION).items():
        for task in branch:
            task["hindsight"] = hindsight(case, task, task["entry_credit"], ("shared",))
            absent = {}
            for date, weight in prior:
                arms = (TRUTH, CASH_SIGNAL)
                result = simulate(case, task, task, cards, bank, paired=False,
                                  interventions=tuple((arm, date, "arrival") for arm in arms),
                                  arrival_models=dict.fromkeys(arms, model),
                                  purchase_wallet_signals={CASH_SIGNAL: next_round_cash})
                current, updated = (result["summary"][arm]["net"] for arm in arms)
                first, second = (result["receipts"][arm] for arm in arms)
                if (result["decisions"][TRUTH][:1] != result["decisions"][CASH_SIGNAL][:1]
                        or [r for r in first if r[0] == 0] != [r for r in second if r[0] == 0]):
                    raise ValueError("The cash-conditioned policy used the wallet signal before it arrived")
                prefix = result["decisions"][CASH_SIGNAL][:date], [r for r in second if r[0] < date]
                for earlier, (decisions, receipts) in absent.items():
                    if decisions != prefix[0][:earlier] or receipts != [r for r in prefix[1] if r[0] < earlier]:
                        raise ValueError("The cash-conditioned policy anticipated rule publication")
                absent[date] = prefix
                totals.update(baseline=weight * current, signal=weight * updated, worlds=weight,
                              gain=weight * (updated - current), wins=weight * int(updated > current),
                              losses=weight * int(updated < current))
                outcomes.append({"id": task["id"], "wallet": name, "arrival": date, "baseline": current,
                                 "signal": updated, "baseline_receipts": first, "signal_receipts": second})
    if max(totals["baseline"], totals["signal"]) > exact["adapt"]:
        raise ValueError("The cash-conditioned policy exceeded the exact upper bound")
    return {"signal_summary": totals, "signal_outcomes": outcomes}


def cell(job):
    tasks, condition, online, signal = job
    case = study_cases()[tasks[0]["layout"]]
    fitted = billing.load(THRESHOLD_FITS) if online else None
    rows = []
    for profile, prior in PROFILES.items():
        bound = wallet_bounds(case, tasks, prior, condition)
        if online:
            bound["online"] = evaluate(case, tasks, prior, fitted, bound, condition)
        if signal:
            bound.update(evaluate_signal(case, tasks, prior, bound))
        rows.append({"layout": tasks[0]["layout"], "fee": tasks[0]["fee"], "worlds": [r["id"] for r in tasks],
                     "condition": condition, "profile": profile, **bound})
    return rows


def study(workers, online, signal=False):
    tasks = [row for row in load_cohort().values() if row["seed"] == 13 and row["scope"] == "full" and row["reuse"] == 10]
    groups = group_cases(tasks)
    conditions = {ONLINE_CONDITION: CONDITIONS[ONLINE_CONDITION]} if online or signal else CONDITIONS
    jobs = [(group, condition, online, signal) for condition in conditions for group in groups]
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
        rows = [row for cell_rows in pool.map(cell, jobs) for row in cell_rows]
    totals = defaultdict(Counter)
    for row in rows:
        value = row["adapt"] - row["best_fixed"]
        totals[f"{row['condition']}/{row['profile']}"].update(
            groups=1, purchase=row["adapt"] - row["wait"], timing_flexibility=value, timing_groups=int(value > 0),
            wallet_information=row["known_wallet_path"] - row["adapt"],
        )
        if signal:
            totals[f"{row['condition']}/{row['profile']}/signal"].update(row["signal_summary"])
    return {"selection": commitment(tasks), "wallet_prefixes": conditions, "profiles": PROFILES,
            "summary": totals, "rows": rows}


def audit(exact, online, signal):
    def key(row):
        return row["condition"], row["profile"], row["layout"], row["fee"]

    if (len({artifact["selection"] for artifact in (exact, online, signal)}) != 1
            or any(artifact["profiles"] != exact["profiles"] for artifact in (online, signal))
            or any(artifact["wallet_prefixes"] != {ONLINE_CONDITION: exact["wallet_prefixes"][ONLINE_CONDITION]}
                   for artifact in (online, signal))):
        raise ValueError("The wallet timing artifacts use different tasks or cash regimes")
    bounds = {key(row): row for row in exact["rows"] if row["condition"] == ONLINE_CONDITION}
    controls = {key(row): row for row in online["rows"]}
    updated = {key(row): row for row in signal["rows"]}
    if bounds.keys() != controls.keys() or bounds.keys() != updated.keys():
        raise ValueError("Some wallet timing groups are missing their exact or closed-loop counterpart")
    totals = defaultdict(Counter)
    for group, row in bounds.items():
        raw, live = controls[group], updated[group]
        if (any(raw[k] != value or live[k] != value for k, value in row.items())
                or raw["online"][TRUTH] != live["signal_summary"]["baseline"]):
            raise ValueError("The procurement signal did not reproduce the matched coherent baseline")
        profile, layout = row["profile"], row["layout"]
        weights = dict(PROFILES[profile])
        episodes = {(v["id"], v["wallet"], v["arrival"]): v for v in live["signal_outcomes"]}
        expected = {(uid, wallet, date) for uid in row["worlds"] for wallet in CONDITIONS[ONLINE_CONDITION] for date in weights}
        if (episodes.keys() != expected or len(episodes) != len(live["signal_outcomes"])
                or any(sum(weights[v["arrival"]] * v[name] for v in episodes.values()) != live["signal_summary"][name]
                       for name in ("baseline", "signal"))):
            raise ValueError("Individual wallet episodes do not reproduce aggregate totals")
        totals[profile].update(groups=1, episodes=len(episodes), gain=live["signal_summary"]["gain"])
        totals[f"{profile}/{layout}"].update(gain=live["signal_summary"]["gain"])
    return {"exact": commitment(exact), "online": commitment(online), "signal": commitment(signal), "summary": totals}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--online", action="store_true")
    mode.add_argument("--signal", action="store_true")
    mode.add_argument("--audit", action="store_true")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Use at least one worker")
    if args.audit:
        result = audit(billing.load(REPORT), billing.load(PILOT), billing.load(SIGNAL_REPORT))
        path = AUDIT
    else:
        result = study(args.workers, args.online, args.signal)
        path = SIGNAL_REPORT if args.signal else PILOT if args.online else REPORT
    save_or_check(path, result, args.record)
    print(encode(result["summary"]))
