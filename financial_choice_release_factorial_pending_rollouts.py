"""Supervise first receipts with settlements from matched post-absence continuations."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

from financial_choice_release_factorial_bench import (
    BALANCED_OUT, PRICES, TRANSFER_SEEDS, billing, commitment, encode, save_or_check, transfer_fixtures,
)
from financial_choice_release_factorial_bridge import KEYS, PublicEconomics, select
from financial_choice_release_factorial_bridge_rollouts import forced_at
from financial_choice_release_factorial_future_booking import FUTURE, MATCHED, REPORT as WINDOW_REPORT, models
from financial_choice_release_factorial_notice import simulate
from financial_choice_release_factorial_notice_oracle import GROUP, solve
from financial_choice_release_factorial_notice_transfer import domain
from financial_choice_release_factorial_selective_arrival import MATRIX, MIX, LATE, PROCUREMENT_UPDATE, STALE, evaluate
from financial_choice_release_opportunity_gate import estimate, fit

LABELS = WINDOW_REPORT.with_name(f"{WINDOW_REPORT.stem}_forced_labels.json")
FITTED = WINDOW_REPORT.with_name(f"{WINDOW_REPORT.stem}_forced_fits.json")
REPORT = WINDOW_REPORT.with_name(f"{WINDOW_REPORT.stem}_learned.json")
AUDIT = WINDOW_REPORT.with_name(f"{WINDOW_REPORT.stem}_learned_audit.json")
DIAGNOSTIC = WINDOW_REPORT.with_name(f"{WINDOW_REPORT.stem}_forced_diagnostic.json")
MATCH_LABELS = WINDOW_REPORT.with_name(f"{WINDOW_REPORT.stem}_matched_date_labels.json")
MATCH_FIT = WINDOW_REPORT.with_name(f"{WINDOW_REPORT.stem}_matched_date_fits.json")
MATCH_REPORT = WINDOW_REPORT.with_name(f"{WINDOW_REPORT.stem}_matched_date_learned.json")
MATCH_AUDIT = WINDOW_REPORT.with_name(f"{WINDOW_REPORT.stem}_matched_date_audit.json")
SHARED_FIT = WINDOW_REPORT.with_name(f"{WINDOW_REPORT.stem}_shared_rounds_fits.json")
SHARED_REPORT = WINDOW_REPORT.with_name(f"{WINDOW_REPORT.stem}_shared_rounds_learned.json")
SHARED_AUDIT = WINDOW_REPORT.with_name(f"{WINDOW_REPORT.stem}_shared_rounds_audit.json")
TRAIN, EVAL = TRANSFER_SEEDS
DATES = {TRAIN: 2, EVAL: 3}
WAIT = "wait-until-publication"
LEARNED = "learn-executed-receipt-gain"
MARGIN = "immediate-receipt-value"
BASELINES = (MIX, LATE, FUTURE)


def replay(case, task, cards, bank, date, selectors):
    policy = models(0, date)[STALE]
    return simulate(case, task, task, cards, bank, paired=False,
                    interventions=tuple((arm, date, "arrival") for arm in selectors),
                    arrival_models=dict.fromkeys(selectors, policy), first_receipt_selectors=selectors)


def collect_group(case, market, worlds, cards, bank, date):
    captures, waiting = [], []
    for task in worlds:
        states = {}

        def wait(state, legal):
            states[state.round] = (state, legal)
            return None

        result = replay(case, task, cards, bank, date, {WAIT: wait})
        captures.append(states)
        waiting.append(result)
    states = captures[0]
    if tuple(states) != tuple(range(date)) or any(other != states for other in captures):
        raise ValueError("Matched worlds must expose the same paid options and visible prefix at every pending round")
    if any(result["decisions"][WAIT][:date] != waiting[0]["decisions"][WAIT][:date]
           or any(t < date for t, _, _ in result["receipts"][WAIT]) for result in waiting):
        raise ValueError("The wait trajectory diverged before any dated evidence")

    probes = {(step, probe): f"forced-{step}-{probe}" for step, (_, legal) in states.items() for probe, *_ in legal}
    selectors = {arm: forced_at(step, probe) for (step, probe), arm in probes.items()}
    returns = {pair: [] for pair in probes}
    for task, waited in zip(worlds, waiting, strict=True):
        if not selectors:
            break
        result = replay(case, task, cards, bank, date, selectors)
        for (step, probe), arm in probes.items():
            actual = result["receipts"][arm]
            if not actual or actual[0][:2] != [step, probe] or any(t < date for t, _, _ in actual[1:]):
                raise ValueError("A forced branch failed to execute just its selected early receipt")
            if result["decisions"][arm][:step] != waited["decisions"][WAIT][:step]:
                raise ValueError("A forced receipt changed its own pre-purchase trajectory")
            returns[(step, probe)].append(result["summary"][arm]["net"])

    wait_returns = [result["summary"][WAIT]["net"] for result in waiting]
    defer = sum(wait_returns)
    steps = []
    for step in reversed(range(date)):
        features = market.candidates(*states[step], worlds[0], notice_at=date)
        choices = {str(probe): {"features": row, "net": returns[step, probe],
                                "gain": (sum(returns[step, probe]) - defer) / len(worlds)}
                   for probe, row in features.items()}
        steps.append({"round": step, "defer": defer, "choices": choices})
        defer = max(defer, *(sum(choice["net"]) for choice in choices.values())) if choices else defer
    task = worlds[0]
    return {"worlds": [row["id"] for row in worlds], "layout": task["layout"], "domain": domain(task),
            "seed": task["seed"], "fee": task["fee"], "notice": date, "wait": wait_returns,
            "steps": steps[::-1], "hindsight": defer}


def label_cell(cell):
    name, groups, dates = cell
    case = transfer_fixtures()[name]
    market = PublicEconomics(case)
    cards, bank = billing.load(BALANCED_OUT)["cards"], {}
    return [collect_group(case, market, worlds, cards, bank, dates[worlds[0]["seed"]]) for worlds in groups]


def collect(matrix, workers, dates=DATES, *, holdout=()):
    cohorts, layouts = defaultdict(list), defaultdict(list)
    for task in matrix["rows"]:
        if task["seed"] in dates:
            cohorts[tuple(task[field] for field in GROUP)].append(task)
    for group in cohorts.values():
        layouts[group[0]["layout"]].append(group)
    jobs = [(name, groups, dates) for name, groups in sorted(layouts.items())]
    with ProcessPoolExecutor(max_workers=min(workers, len(layouts))) as pool:
        rows = [row for group in pool.map(label_cell, jobs) for row in group]
    rows.extend(holdout)
    totals = defaultdict(Counter)
    realized = {}
    for row in rows:
        realized[row["seed"]] = row["notice"]
        totals[row["seed"]].update(groups=1, worlds=len(row["worlds"]), hindsight=row["hindsight"] - sum(row["wait"]),
                                   actions=sum(len(step["choices"]) for step in row["steps"]))
    return {"matrix": commitment(matrix), "dates": {str(seed): date for seed, date in sorted(realized.items())},
            "summary": totals, "rows": rows}


def training_groups(labels, held, fee):
    return [group for group in labels["rows"] if group["seed"] == TRAIN and group["domain"] != held and group["fee"] != fee]


def training_steps(group, limit):
    return group["steps"] if limit is None else group["steps"][:limit]


def train(labels, *, limit=None):
    folds = {}
    for held in sorted({group["domain"] for group in labels["rows"]}):
        for fee in PRICES:
            train_groups = training_groups(labels, held, fee)
            samples = [{"features": {"current": choice["features"]}, "gain": choice["gain"]}
                       for group in train_groups for step in training_steps(group, limit) for choice in step["choices"].values()]
            if not samples:
                raise ValueError("Every held domain and fee needs execution labels from the remaining conditions")
            folds[f"{held}/fee-{fee}"] = {"model": fit(samples, KEYS, include_stale=False, target=lambda row: row["gain"]),
                                          "actions": len(samples), "groups": [row["worlds"][0] for row in train_groups]}
    result = {"labels": commitment(labels), "folds": folds}
    if limit is not None:
        result["round_limit"] = limit
    return result


def evaluate_layout(cell):
    name, groups, tasks, fitted, controls = cell
    case = transfer_fixtures()[name]
    market = PublicEconomics(case)
    cards, bank = billing.load(BALANCED_OUT)["cards"], {}
    rows = []
    for group in groups:
        date = group["notice"]
        regressor = fitted["folds"][f"{group['domain']}/fee-{group['fee']}"]["model"]
        cohort_choices = []
        for index, uid in enumerate(group["worlds"]):
            task = tasks[uid]

            def choose(state, options, *, learned):
                features = market.candidates(state, options, task, notice_at=date)
                expected = group["steps"][state.round]["choices"]
                if {str(key): value for key, value in features.items()} != {p: row["features"] for p, row in expected.items()}:
                    raise ValueError("Training and execution expose different option features")
                return select({probe: estimate(regressor, values) if learned else values["spot_value"]
                               for probe, values in features.items()})

            seen = replay(case, task, cards, bank, date, {
                WAIT: lambda *_: None, LEARNED: lambda s, p: choose(s, p, learned=True),
                MARGIN: lambda s, p: choose(s, p, learned=False),
            })
            chosen = {}
            for arm in (LEARNED, MARGIN):
                early = [receipt for receipt in seen["receipts"][arm] if receipt[0] < date]
                selected = early[0][:2] if early else None
                chosen[arm] = selected
                expected = group["wait"][index]
                if selected is not None:
                    step, probe = selected
                    expected = group["steps"][step]["choices"][str(probe)]["net"][index]
                if len(early) > 1 or seen["summary"][arm]["net"] != expected:
                    raise ValueError("The learned control did not reproduce its realized training-style branch")
            if seen["summary"][WAIT]["net"] != group["wait"][index]:
                raise ValueError("Waiting does not match the paired compilation")
            cohort_choices.append(chosen)
            summary = seen["summary"]
            early_counts = {arm: sum(step < date for step, *_ in payments) for arm, payments in seen["receipts"].items()}
            if controls is None:
                baseline = evaluate(case, task, cards, bank, date, arms=BASELINES, models=models(0, date))
                summary.update(baseline["summary"])
                early_counts.update({arm: sum(step < date for step, *_ in payments) for arm, payments in baseline["receipts"].items()})
            else:
                control = controls[uid]
                if summary[WAIT] != control["summary"][WAIT]:
                    raise ValueError("The matched-date retraining changed the held-out waiting control")
                summary.update({arm: control["summary"][arm] for arm in BASELINES})
                early_counts.update({arm: control["early"][arm] for arm in BASELINES})
            rows.append({"id": uid, "choices": chosen, "early": early_counts,
                         "summary": summary})
        if any(choices != cohort_choices[0] for choices in cohort_choices):
            raise ValueError("A learned decision depends on the hidden rule before it is available")
    return rows


def test(matrix, labels, fitted, workers, controls=None):
    if labels["matrix"] != commitment(matrix) or fitted["labels"] != commitment(labels):
        raise ValueError("The online trial requires the original labeled matrix and fitted folds")
    tasks = {row["id"]: row for row in matrix["rows"] if row["seed"] == EVAL}
    original = None if controls is None else {row["id"]: row for row in controls["rows"]}
    if original is not None and (set(original) != set(tasks) or controls["arrival"] != DATES[EVAL]):
        raise ValueError("The frozen forecast controls must cover the same held-out sessions")
    plans = defaultdict(list)
    for group in labels["rows"]:
        if group["seed"] == EVAL:
            plans[group["layout"]].append(group)
    if {uid for groups in plans.values() for group in groups for uid in group["worlds"]} != set(tasks):
        raise ValueError("The holdout world sets do not cover the test episodes")
    jobs = [(name, groups, {uid: tasks[uid] for group in groups for uid in group["worlds"]}, fitted,
             None if original is None else {uid: original[uid] for group in groups for uid in group["worlds"]})
            for name, groups in sorted(plans.items())]
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
        rows = [row for cell in pool.map(evaluate_layout, jobs) for row in cell]
    totals = defaultdict(Counter)
    for row in rows:
        task = tasks[row["id"]]
        baseline = row["summary"][WAIT]["net"]
        for arm, value in row["summary"].items():
            for key in ("all", domain(task), f"fee-{task['fee']}"):
                totals[f"{key}/{arm}"].update(episodes=1, net=value["net"], gain=value["net"] - baseline,
                                               fees=value["audit_fees"], receipts=value["audited"],
                                               early=row["early"][arm],
                                               harmed=int(value["net"] < baseline))
    report = {"labels": commitment(labels), "fitted": commitment(fitted), "seed": EVAL, "arrival": DATES[EVAL],
              "summary": totals, "rows": rows}
    if controls is not None:
        report["controls"] = commitment(controls)
    return report


def audit_layout(cell):
    name, groups, tasks, online = cell
    case = transfer_fixtures()[name]
    totals = Counter()
    for group in groups:
        ids = group["worlds"]
        bound = solve(case, [tasks[uid] for uid in ids], at=group["notice"], pre_release_limit=1)
        if sum(group["wait"]) > bound["wait"] or group["hindsight"] > bound["adapt"]:
            raise ValueError("An executed training branch exceeded the exact receipt bound")
        totals.update(groups=1, candidate_steps=sum(len(step["choices"]) for step in group["steps"]))
        if group["seed"] != EVAL:
            continue
        scores = {arm: sum(online[uid][arm]["net"] for uid in ids) for arm in (WAIT, LEARNED, MARGIN, *BASELINES)}
        if scores[WAIT] > bound["wait"] or max(scores.values()) > bound["adapt"]:
            raise ValueError("A held-out policy exceeded the exact receipt bound")
        totals.update(holdout_groups=1, holdout_scores=len(scores))
    return totals


def audit(matrix, labels, online, fitted, workers):
    if (labels["matrix"] != commitment(matrix) or online["labels"] != commitment(labels)
            or online["fitted"] != commitment(fitted) or fitted["labels"] != commitment(labels)):
        raise ValueError("The oracle audit needs the original evidence labels")
    folds = {(row["domain"], row["fee"]) for row in labels["rows"] if row["seed"] == EVAL}
    for held, fee in folds:
        selected = fitted["folds"][f"{held}/fee-{fee}"]
        train_groups = training_groups(labels, held, fee)
        count = sum(len(step["choices"]) for group in train_groups for step in training_steps(group, fitted.get("round_limit")))
        if (selected["groups"] != [group["worlds"][0] for group in train_groups]
                or selected["actions"] != count
                or any(group["notice"] != labels["dates"][str(TRAIN)] for group in train_groups)):
            raise ValueError("A fitted fold includes a held-out seed, price, family or unexpected date")
    tasks = {task["id"]: task for task in matrix["rows"]}
    observed = {row["id"]: row["summary"] for row in online["rows"]}
    if set(observed) != {uid for uid, task in tasks.items() if task["seed"] == EVAL}:
        raise ValueError("Oracle audit requires the whole held-out cohort")
    layouts = defaultdict(list)
    for group in labels["rows"]:
        layouts[group["layout"]].append(group)
    jobs = [(layout, groups, {uid: tasks[uid] for group in groups for uid in group["worlds"]},
             {uid: observed[uid] for group in groups for uid in group["worlds"] if uid in observed})
            for layout, groups in sorted(layouts.items())]
    totals = Counter()
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
        for row in pool.map(audit_layout, jobs):
            totals.update(row)
    return {"labels": commitment(labels), "online": commitment(online), **totals}


def diagnose(labels, forecast):
    if forecast["matrix"] != labels["matrix"]:
        raise ValueError("The timing panel and the forced branches use different task matrices")
    modeled = {row["id"]: row["calendars"]["0-2"]["late"] for row in forecast["rows"]}
    summary = defaultdict(Counter)
    for group in labels["rows"]:
        if group["seed"] != TRAIN:
            continue
        date = group["notice"]
        scenarios = [modeled[uid] for uid in group["worlds"]]
        for arm in (PROCUREMENT_UPDATE, MATCHED, FUTURE):
            purchases = [[(t, p) for t, p, _ in row[arm]["receipts"] if t < date] for row in scenarios]
            if any(choice != purchases[0] for choice in purchases[1:]) or len(purchases[0]) > 1:
                raise ValueError("The scored arm must commit the same early choice across matched worlds")
            realized = [row[arm]["net"] for row in scenarios]
            alternatives = group["wait"]
            if purchases[0]:
                step, probe = purchases[0][0]
                alternatives = group["steps"][step]["choices"][str(probe)]["net"]
            if realized != alternatives:
                raise ValueError("The forecast selected a path whose deployed ledger differs from the forced label")
            delta = sum(realized) - sum(group["wait"])
            summary[arm].update(groups=1, early=int(bool(purchases[0])), gain=delta,
                                hindsight_gap=group["hindsight"] - sum(realized),
                                profitable=int(delta > 0), unprofitable=int(delta < 0))
    return {"labels": commitment(labels), "forecast": commitment(forecast), "summary": summary}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--label", action="store_true")
    modes.add_argument("--train", action="store_true")
    modes.add_argument("--audit", action="store_true")
    modes.add_argument("--diagnose", action="store_true")
    parser.add_argument("--match-date", action="store_true", help="use the held-out calendar during training as a timing-transfer ablation")
    parser.add_argument("--shared-rounds", action="store_true", help="limit matched-calendar training to the original two decision rounds")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("The worker count must be positive")
    if args.match_date and args.diagnose:
        parser.error("The branch diagnostic requires the original training calendar")
    if args.shared_rounds and (not args.match_date or args.label):
        parser.error("Shared rounds reuse the matched-date labels and require --match-date")
    labels_path = MATCH_LABELS if args.match_date else LABELS
    fitted_path = MATCH_FIT if args.match_date else FITTED
    report_path = MATCH_REPORT if args.match_date else REPORT
    audit_path = MATCH_AUDIT if args.match_date else AUDIT
    if args.shared_rounds:
        fitted_path, report_path, audit_path = SHARED_FIT, SHARED_REPORT, SHARED_AUDIT
    if args.label:
        matrix = billing.load(MATRIX)
        if args.match_date:
            original = billing.load(LABELS)
            if original["matrix"] != commitment(matrix):
                raise ValueError("Use the original held-out labels in the matched-date experiment")
            holdout = [group for group in original["rows"] if group["seed"] == EVAL]
            result = collect(matrix, args.workers, {TRAIN: DATES[EVAL]}, holdout=holdout)
        else:
            result = collect(matrix, args.workers)
        save_or_check(labels_path, result, args.record)
        print(encode(result["summary"]))
    elif args.train:
        fitted = train(billing.load(labels_path), limit=DATES[TRAIN] if args.shared_rounds else None)
        save_or_check(fitted_path, fitted, args.record)
        print(encode({key: row["actions"] for key, row in fitted["folds"].items()}))
    elif args.audit:
        result = audit(billing.load(MATRIX), billing.load(labels_path), billing.load(report_path), billing.load(fitted_path), args.workers)
        save_or_check(audit_path, result, args.record)
        print(encode(result))
    elif args.diagnose:
        result = diagnose(billing.load(LABELS), billing.load(WINDOW_REPORT))
        save_or_check(DIAGNOSTIC, result, args.record)
        print(encode(result["summary"]))
    else:
        result = test(billing.load(MATRIX), billing.load(labels_path), billing.load(fitted_path), args.workers,
                      controls=billing.load(REPORT) if args.match_date else None)
        save_or_check(report_path, result, args.record)
        print(encode({key: value for key, value in result["summary"].items() if key.startswith("all/")}))
