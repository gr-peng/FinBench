"""Evaluate procurement when the current rule note may miss the sale window."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from financial_choice_client import Wire
from financial_choice_release_factorial_bench import (
    BALANCED_OUT, LIMIT, PRICES, ROOT, SETTLEMENT_KEYS, TRANSFER_SEEDS, TRANSFER_TASKS, billing, commitment,
    encode, save_or_check, transfer_fixtures,
)
from financial_choice_release_factorial_bridge_capacity import OUT as KNOWN
from financial_choice_release_factorial_notice import ArrivalPolicy, simulate
from financial_choice_release_factorial_notice_transfer import OUT as MATRIX, domain
from financial_choice_release_factorial_release_gate import EVAL_SEED
from financial_choice_release_factorial_serve import BALANCED_ARRIVAL, PRE_NOTICE_PURCHASE_LIMIT, play_plan
from financial_choice_supplier import DIALECTS, provision

OUT = ROOT / "financial_choice_release_factorial_transfer_uncertain_arrival.json"
PARTS = ROOT / "financial_choice_release_factorial_transfer_uncertain_arrival_parts"
NATIVE = ROOT / "financial_choice_release_factorial_transfer_uncertain_arrival_native.json"
MISS_NATIVE = ROOT / "financial_choice_release_factorial_transfer_uncertain_arrival_miss_native.json"
SENSITIVITY = ROOT / "financial_choice_release_factorial_transfer_uncertain_arrival_sensitivity.json"
MISS_ABLATION = ROOT / "financial_choice_release_factorial_transfer_uncertain_arrival_miss_ablation.json"
FIRST, CLOSE = (step for step, _ in BALANCED_ARRIVAL)
MIX = "arrival-distribution"
PROMPT = "expect-on-sale"
LATE = "expect-at-close"
STALE = "expect-on-sale-no-update"
WAIT = "wait-for-notice"
POLICIES = {
    MIX: ArrivalPolicy(BALANCED_ARRIVAL, FIRST, CLOSE),
    PROMPT: ArrivalPolicy(((FIRST, 1),), FIRST, CLOSE),
    LATE: ArrivalPolicy(((CLOSE, 1),), FIRST, CLOSE),
    STALE: ArrivalPolicy(((FIRST, 1),), FIRST, CLOSE, replan_on_miss=False),
    WAIT: ArrivalPolicy(BALANCED_ARRIVAL, FIRST, CLOSE, allow_early=False),
}


def evaluate(case, task, cards, bank, arrival, *, wire=None, arms=tuple(POLICIES), models=POLICIES):
    spec = tuple((name, arrival, "arrival") for name in arms)
    replay = simulate(case, task, task, cards, bank, wire=wire, interventions=spec,
                      paired=False, arrival_models={name: models[name] for name in arms})
    for arm in arms:
        if sum(step < arrival for step, *_ in replay["receipts"][arm]) > int(models[arm].allow_early):
            raise ValueError("An uncertain-arrival policy exceeded the early cap")
    return replay


def check_pair(on_sale, at_close, *, first=FIRST, arms=tuple(POLICIES)):
    for arm in arms:
        if (on_sale["decisions"][arm][:first] != at_close["decisions"][arm][:first]
                or [r for r in on_sale["receipts"][arm] if r[0] < first]
                != [r for r in at_close["receipts"][arm] if r[0] < first]):
            raise ValueError("The agent used a delivery date before it could observe it")
    if any(on_sale[key][PROMPT] != on_sale[key][STALE] for key in ("summary", "receipts", "decisions")):
        raise ValueError("The absence update changed a run whose notice arrived on time")


def summarize(rows, tasks, known):
    totals = defaultdict(Counter)
    for row in rows:
        task = tasks[row["id"]]
        for at, replay in row["outcomes"].items():
            arrival = int(at)
            baseline = replay["summary"][WAIT]["net"]
            group = f"arrival-{arrival}"
            results = [(name, replay["summary"][name], replay["receipts"][name]) for name in POLICIES]
            oracle_date = known.get((row["id"], at))
            if oracle_date is not None:
                results.append(("known-date", oracle_date["summary"]["one-planned"], oracle_date["receipts"]["one-planned"]))
            for name, outcome, receipts in results:
                purchases = sum(t < arrival for t, *_ in receipts)
                for key in (f"{group}/all", f"{group}/fee-{task['fee']}", f"{group}/{domain(task)}",
                            f"{group}/depth-{task['depth']}"):
                    totals[f"{key}/{name}"].update(tasks=1, net=outcome["net"], gain=outcome["net"] - baseline,
                                                   fees=outcome["audit_fees"], paid=len(receipts), early=purchases,
                                                   harmed=outcome["net"] < baseline,
                                                   bridge=0 < purchases < len(receipts))
    return totals


def prior_sensitivity(report):
    """Reweight complete paired outcomes while keeping all evaluated policies fixed."""
    totals = report["summary"]
    conditions = sorted({key.split("/", 1)[1].rsplit("/", 1)[0] for key in totals if key.startswith(f"arrival-{FIRST}/")})
    results = {}
    for group in conditions:
        early = {arm: totals[f"arrival-{FIRST}/{group}/{arm}"]["net"] for arm in POLICIES}
        late = {arm: totals[f"arrival-{CLOSE}/{group}/{arm}"]["net"] for arm in POLICIES}
        interval = [0.0, 1.0]
        for alternative in (PROMPT, LATE):
            intercept = late[MIX] - late[alternative]
            slope = early[MIX] - early[alternative] - intercept
            if slope > 0:
                interval[0] = max(interval[0], -intercept / slope)
            elif slope < 0:
                interval[1] = min(interval[1], -intercept / slope)
            elif intercept < 0:
                interval = [1.0, 0.0]
                break
        grid = []
        for numerator in range(0, 5):
            # Store numerator of the mixture to avoid rounding paired integer net outcomes.
            values = {arm: numerator * early[arm] + (4 - numerator) * late[arm] for arm in POLICIES}
            grid.append({"on_time_weight": numerator, "total_weight": 4, "net_numerators": values,
                         "vs_best_point_numerator": values[MIX] - max(values[PROMPT], values[LATE])})
        results[group] = {"at_least_best_point_interval": interval if interval[0] <= interval[1] else None,
                          "grid": grid}
    return {"matrix": report["matrix"], "seed": report["seed"], "policies_trained_with": report["prior"],
            "groups": results}


def miss_ablation(report, tasks, *, first=FIRST, late=CLOSE):
    """Attribute the missing-notice update with identical paid and unpaid prefixes."""
    groups = defaultdict(Counter)
    examples = []
    for row in report["rows"]:
        task = tasks[row["id"]]
        replay = row["outcomes"][str(late)]
        updated, stale = (replay["summary"][arm] for arm in (PROMPT, STALE))
        paid_updated, paid_stale = (replay["receipts"][arm] for arm in (PROMPT, STALE))
        decisions_updated, decisions_stale = (replay["decisions"][arm] for arm in (PROMPT, STALE))
        first_change = next((step for step, (a, b) in enumerate(zip(decisions_updated, decisions_stale, strict=True))
                             if a != b), None)
        same_receipts = paid_updated == paid_stale
        if (first_change is not None and first_change < first
                or [r for r in paid_updated if r[0] < first] != [r for r in paid_stale if r[0] < first]):
            raise ValueError("The pending-notice update changed a prefix before a missing delivery")
        net = updated["net"] - stale["net"]
        fees = updated["audit_fees"] - stale["audit_fees"]
        for group in ("all", task["layout"], f"fee-{task['fee']}"):
            groups[group].update(episodes=1, net_delta=net, fee_delta=fees, ordinary_delta=net + fees,
                                 receipt_changes=int(not same_receipts), decision_changes=int(first_change is not None),
                                 same_receipts_delta=net if same_receipts else 0,
                                 wins=int(net > 0), losses=int(net < 0), ties=int(net == 0))
        if first_change is not None or not same_receipts:
            examples.append({"id": row["id"], "net_delta": net, "fee_delta": fees,
                             "same_receipts": same_receipts, "first_decision_change": first_change})
    return {"matrix": report["matrix"], "seed": report["seed"], "arrival": late,
            "groups": groups, "changes": examples}


def panel(cases, matrix, cards, known, *, layout=None, price=None, seed=EVAL_SEED, assemble=False, record=False):
    source = commitment(matrix)
    if matrix["notes"] != commitment(cards) or any(snapshot["matrix"] != source for snapshot in known):
        raise ValueError("The experiment requires the original tasks, release summaries, and notes")
    tasks = {row["id"]: row for row in matrix["rows"] if row["seed"] == seed}
    known_rows = {(row["id"], str(snapshot.get("arrival", FIRST))): row for snapshot in known for row in snapshot["rows"]}
    names, fees = ([layout] if layout else sorted(cases)), ([price] if price is not None else PRICES)
    rows = []
    for name in names:
        for fee in fees:
            selected = [task for task in tasks.values() if task["layout"] == name and task["fee"] == fee]
            if not selected:
                raise ValueError("The layout is absent from the requested transfer cell")
            ids = [task["id"] for task in selected]
            meta = {"matrix": source, "seed": seed, "selection": commitment(ids), "prior": [list(r) for r in BALANCED_ARRIVAL]}
            path = PARTS / f"{name}-seed-{seed}-fee-{fee}.json"
            if assemble or (record and path.exists()):
                shard = billing.load(path)
            else:
                bank = {}
                part = []
                for task in selected:
                    on_sale = evaluate(cases[name], task, cards, bank, FIRST)
                    at_close = evaluate(cases[name], task, cards, bank, CLOSE)
                    check_pair(on_sale, at_close)
                    part.append({"id": task["id"], "outcomes": {str(FIRST): on_sale, str(CLOSE): at_close}})
                shard = {**meta, "rows": part}
                if record:
                    PARTS.mkdir(exist_ok=True)
                save_or_check(path, shard, record)
            if [row["id"] for row in shard["rows"]] != ids or any(shard.get(k) != v for k, v in meta.items()):
                raise ValueError("The arrival checkpoint belongs to a different matrix cell")
            for row in shard["rows"]:
                check_pair(row["outcomes"][str(FIRST)], row["outcomes"][str(CLOSE)])
            rows.extend(shard["rows"])
    return {"matrix": source, "seed": seed, "prior": [list(r) for r in BALANCED_ARRIVAL],
            "tasks": len(rows), "paired_episodes": 2 * len(rows), "summary": summarize(rows, tasks, known_rows), "rows": rows}


def native(cases, matrix, cards, report, *, absence=False):
    if report["matrix"] != commitment(matrix):
        raise ValueError("The signed arrival replay requires the original tasks")
    tasks = {row["id"]: row for row in matrix["rows"]}
    public = billing.load(TRANSFER_TASKS)
    public_tasks = {row["id"]: row for row in public["tasks"]}
    rows = report["rows"]
    if absence:
        def gain(row):
            outcomes = row["outcomes"][str(CLOSE)]["summary"]
            return outcomes[PROMPT]["net"] - outcomes[STALE]["net"]

        chosen = min(rows, key=gain)
        checks = ((chosen, CLOSE, PROMPT), (chosen, CLOSE, STALE))
    else:
        chosen = max(rows, key=lambda row: sum(r["summary"][MIX]["net"] - r["summary"][PROMPT]["net"]
                                              for r in row["outcomes"].values()))
        early_case = max(rows, key=lambda row: (
            int(bool(row["outcomes"][str(FIRST)]["receipts"][MIX])),
            row["outcomes"][str(FIRST)]["summary"][MIX]["net"] - row["outcomes"][str(FIRST)]["summary"][WAIT]["net"],
        ))
        checks = ((chosen, CLOSE, MIX), (early_case, FIRST, MIX))

    def run(root, dialect):
        output = []
        for index, (expected, at, arm) in enumerate(checks):
            uid = expected["id"]
            task = tasks[uid]
            case = cases[task["layout"]]
            expected = expected["outcomes"][str(at)]
            directory = root / f"{dialect}-{index}"
            with Wire(directory, f"arrival-{dialect}-{index}", dialect, provision(directory), response_timeout=60) as wire:
                actual = evaluate(case, task, cards, {}, at, wire=wire, arms=(arm,))
            if any(actual[key][arm] != expected[key][arm] for key in ("decisions", "receipts", "summary")):
                raise ValueError("The signed replay did not reproduce the uncertain-arrival policy")
            probes = {step: history for step, history, _ in actual["receipts"][arm]}
            plan = [(row[0], probes.get(step, -1)) for step, row in enumerate(actual["decisions"][arm])]
            directory = root / f"{dialect}-public-{index}"
            with Wire(directory, f"arrival-public-{dialect}-{index}", dialect,
                      provision(directory), response_timeout=60) as wire:
                score, events = play_plan(case, task, public_tasks[uid], public["interface"], plan,
                                          notice_at=at, arrival_weights=BALANCED_ARRIVAL, wire=wire)
            schedule = [(event["round"], event["version"]) for event in events if event["type"] == "notice"]
            receipts = [[e["round"], *e["receipt"][-2:]] for e in events if e["type"] == "receipt"]
            if (events[0].get("notice_arrival_weights") != BALANCED_ARRIVAL or "notice_reveal_round" in events[0]
                    or events[0].get("pre_notice_purchase_limit") != PRE_NOTICE_PURCHASE_LIMIT
                    or schedule != [(0, "archived"), (at, "current")] or receipts != actual["receipts"][arm]
                    or {k: score[k] for k in SETTLEMENT_KEYS} != expected["summary"][arm]):
                raise ValueError("The public uncertain-arrival trace did not reproduce the signed ledger")
            witness = {"id": uid, "arrival": at, "net": score["net"], "receipts": receipts}
            if absence:
                witness["policy"] = arm
            output.append(witness)
        return output

    with TemporaryDirectory(prefix="financial-uncertain-arrival-") as scratch, ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(run, Path(scratch), dialect) for dialect in DIALECTS]
        verified = [job.result() for job in jobs]
    if verified[0] != verified[1]:
        raise ValueError("The signed tool dialects disagreed on the arrival policy")
    return {"matrix": report["matrix"], "dialects": list(DIALECTS), "confirmed": verified[0]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--layout")
    modes.add_argument("--assemble", action="store_true")
    modes.add_argument("--native", action="store_true")
    modes.add_argument("--native-miss", action="store_true")
    modes.add_argument("--sensitivity", action="store_true")
    modes.add_argument("--miss-ablation", action="store_true")
    parser.add_argument("--seed", type=int, choices=TRANSFER_SEEDS, default=EVAL_SEED)
    parser.add_argument("--fee", type=int, choices=PRICES)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    if args.fee is not None and not args.layout:
        parser.error("A fee partition requires a layout")
    cases, matrix, cards = transfer_fixtures(), billing.load(MATRIX), billing.load(BALANCED_OUT)["cards"]
    output, signed = OUT, MISS_NATIVE if args.native_miss else NATIVE
    sensitivity, absence = SENSITIVITY, MISS_ABLATION
    if args.seed != EVAL_SEED:
        output = OUT.with_name(f"{OUT.stem}_seed_{args.seed}.json")
        signed = signed.with_name(f"{signed.stem}_seed_{args.seed}.json")
        sensitivity = SENSITIVITY.with_name(f"{SENSITIVITY.stem}_seed_{args.seed}.json")
        absence = MISS_ABLATION.with_name(f"{MISS_ABLATION.stem}_seed_{args.seed}.json")
    if args.native or args.native_miss:
        result = native(cases, matrix, cards, billing.load(output), absence=args.native_miss)
        save_or_check(signed, result, args.record)
        print(encode(result))
    elif args.sensitivity:
        result = prior_sensitivity(billing.load(output))
        save_or_check(sensitivity, result, args.record)
        print(encode(result["groups"]["all"]))
    elif args.miss_ablation:
        tasks = {row["id"]: row for row in matrix["rows"]}
        result = miss_ablation(billing.load(output), tasks)
        save_or_check(absence, result, args.record)
        print(encode(result["groups"]["all"]))
    else:
        known = [billing.load(KNOWN), billing.load(KNOWN.with_name(KNOWN.stem + "_at_close.json"))]
        result = panel(cases, matrix, cards, known, layout=args.layout, price=args.fee, seed=args.seed,
                       assemble=args.assemble, record=args.record)
        if args.assemble:
            save_or_check(output, result, args.record)
        print(encode({name: row for name, row in result["summary"].items() if "/all/" in name}))
