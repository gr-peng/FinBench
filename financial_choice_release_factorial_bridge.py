"""Learn when and which one receipt to buy before a scheduled rule disclosure."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from functools import cache
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

from financial_choice_client import Wire
from financial_choice_release_belief import action_relations, forecasts, shifted
from financial_choice_release_coverage import suite
from financial_choice_release_factorial_bench import (
    BALANCED_OUT, FOCUS, LIMIT, PRICES, ROOT, SETTLEMENT_KEYS, TRANSFER_TASKS, billing, commitment, encode, menu,
    save_or_check, scope, tape, target_possible, transfer_fixtures,
)
from financial_choice_release_factorial_first_payment_labels import BRIDGE
from financial_choice_release_factorial_notice import PurchaseState, eligible_probes, simulate
from financial_choice_release_factorial_notice_transfer import ARM as ANTICIPATE, AT, NEUTRAL, OUT as MATRIX, WAIT, domain
from financial_choice_release_factorial_release_gate import (
    EVAL_SEED, OUT as GATE, TRAIN_SEED, feature_values, static_features,
)
from financial_choice_release_factorial_serve import play_plan
from financial_choice_release_information_oracle import margin
from financial_choice_release_opportunity_gate import estimate, fit
from financial_choice_release_policy_learning import ABSTAIN
from financial_choice_release_reactive import footprint
from financial_choice_release_signal_native import menus
from financial_choice_supplier import DIALECTS, provision

MODELS = ROOT / "financial_choice_release_factorial_transfer_bridge_models.json"
OUT = ROOT / "financial_choice_release_factorial_transfer_bridge_policy.json"
PARTS = ROOT / "financial_choice_release_factorial_transfer_bridge_policy_parts"
NATIVE = ROOT / "financial_choice_release_factorial_transfer_bridge_policy_native.json"
ARM = "bridge-learned"
OPEN = "bridge-opening-only"
SPOT = "bridge-spot"
ARMS = (ARM, OPEN, SPOT)
KEYS = ("spread", "unlock", "public_support", "credit", "cash_after_receipt", "future_reuse", "first_reuse",
        "rounds_to_notice", "cash_after_settlement_fee", "branch_balance", "still_certifiable", "spot_value")


class PublicEconomics:
    def __init__(self, case):
        releases, self.evidence, self.reference, _ = suite(case, ())
        self.ranking = forecasts(releases, self.evidence)
        _, self.announced = menus(case, full=False)
        self.releases = releases

    @cache
    def static(self, briefing, calendar, fee):
        return static_features(self.evidence, self.announced, self.ranking, self.releases, self.reference,
                               briefing, calendar, fee)

    @cache
    def promised(self, wallet):
        return tuple(mean(self.evidence.prediction(terms, wallet, action)[0] for terms in self.announced)
                     for action in range(ABSTAIN + 1))

    def candidates(self, state, partitions, task, *, notice_at=AT):
        if not partitions:
            return {}
        fee = task["fee"]
        common = feature_values(self.static(task["scope"], tuple(task["response_calendar"]), fee),
                                state.wallet, state.credit, fee)
        before = self.promised(state.wallet)
        after = self.promised(replace(state.wallet, cash=state.wallet.cash - fee))

        def best(belief, debit, predicted):
            return max(predicted[action] for action, pairs in action_relations(
                belief, self.ranking, state.own, state.reference, state.baseline, state.wallet, debit)
                       if state.credit + margin(pairs) >= 0)

        waiting = best(state.belief, 0, before)
        count = len(state.belief)
        candidates = {}
        for history, no, yes in partitions:
            branches = (no, yes)
            spot = sum(len(branch) * best(branch, fee, after) for branch in branches) / count - waiting - fee
            certifiable = sum(len(branch) for branch in branches if target_possible(branch, self.ranking, menu(), 1))
            candidates[history] = {
                **common,
                "rounds_to_notice": notice_at - state.round,
                "cash_after_settlement_fee": state.wallet.cash - fee - state.wallet.fee,
                "branch_balance": min(len(no), len(yes)) / count,
                "still_certifiable": certifiable / count,
                "spot_value": spot,
            }
        return candidates


def action_examples(cases, matrix, labels):
    if labels["matrix"] != commitment(matrix) or labels.get("pre_release_limit") != 1:
        raise ValueError("Training needs the matched one-receipt labels")
    tasks = {row["id"]: row for row in matrix["rows"]}
    if {uid for group in labels["rows"] for uid in group["worlds"]} != set(tasks):
        raise ValueError("The receipt labels do not cover the frozen panel")
    economics = {layout: PublicEconomics(case) for layout, case in cases.items()}
    examples, seen = [], set()
    for group in labels["rows"]:
        worlds = [tasks[uid] for uid in group["worlds"]]
        task, *siblings = worlds
        name = task["layout"]
        case, market = cases[name], economics[name]
        calendar = tuple(task["response_calendar"])
        common = ("layout", "scope", "fee", "seed", "response_calendar", "entry_credit")
        if (any(uid in seen for uid in group["worlds"]) or len({row["rule"] for row in worlds}) != len(worlds)
                or any(any(row[key] != task[key] for key in common) for row in siblings)
                or len(group["first_actions"]) != AT):
            raise ValueError("The labels must share an indistinguishable prefix")
        seen.update(group["worlds"])
        prefix = task["decisions"][WAIT][:AT]
        if any(row["decisions"][WAIT][:AT] != prefix for row in siblings):
            raise ValueError("The wait policy took different actions in indistinguishable worlds")
        wallets = (wallet for _, epoch, wallet, _, _ in tape(task)(case, task["seed"], len(calendar)) if epoch == FOCUS)
        belief, own, reference = scope(task["scope"]), 0, 0
        for step, (logged, observed) in enumerate(zip(group["first_actions"], prefix, strict=True)):
            wallet = next(wallets)
            baseline = market.reference.decide("announced", wallet)
            action, paid, credit, support_count = observed
            if (paid or support_count != len(belief)
                    or (step, credit, own, wallet.cash, baseline) != tuple(
                        logged[key] for key in ("round", "credit", "history", "cash", "baseline"))):
                raise ValueError("The exact label and the executable wait state do not match")
            state = PurchaseState(step, wallet, baseline, credit, own, reference, belief)
            choices = market.candidates(state, eligible_probes(state, market.ranking, task["fee"]), task)
            values = logged["values"]
            if {f"probe-{history}" for history in choices} != values.keys() - {"wait"}:
                raise ValueError("Training and execution expose different paid receipt menus")
            examples.append({"group": task["id"], "domain": domain(task), "seed": task["seed"], "fee": task["fee"],
                             "round": step, "choices": choices,
                             "gains": {p: (values[f"probe-{p}"] - values["wait"]) / len(worlds) for p in choices},
                             "returns": {p: (values[f"probe-{p}"] - group["wait"]) / len(worlds) for p in choices}})
            own, reference = shifted(own, footprint(action)), shifted(reference, footprint(baseline))
    return examples


def select(scores):
    return max((probe for probe, value in scores.items() if value > 0), key=lambda probe: (scores[probe], -probe),
               default=None)


def scores_for(model, step, candidates):
    fit_model = model["by_round"][str(step)] if "by_round" in model else model
    return {probe: estimate(fit_model, features) for probe, features in candidates.items()}


def fit_backward(training):
    """Fit the gain over the action the learned continuation would actually take."""
    deferred = defaultdict(float)
    by_round = {}
    for step in reversed(range(AT)):
        current = [row for row in training if row["round"] == step]
        data = [{"features": {"current": features}, "gain": row["returns"][probe] - deferred[row["group"]]}
                for row in current for probe, features in row["choices"].items()]
        model = fit(data, KEYS, include_stale=False, target=lambda row: row["gain"])
        by_round[str(step)] = model
        for row in current:
            buy = select(scores_for(model, step, row["choices"]))
            if buy is not None:
                deferred[row["group"]] = row["returns"][buy]
    return {"by_round": by_round}


def train(cases, matrix, labels, *, backward=False):
    examples = action_examples(cases, matrix, labels)
    folds, agreement = {}, defaultdict(Counter)
    for held in sorted({row["domain"] for row in examples}):
        for fee in PRICES:
            training = [row for row in examples if row["domain"] != held and row["seed"] == TRAIN_SEED
                        and row["fee"] != fee]
            evaluation = [row for row in examples if row["domain"] == held and row["seed"] == EVAL_SEED
                          and row["fee"] == fee]
            sampled = [{"features": {"current": features}, "gain": row["gains"][probe]}
                       for row in training for probe, features in row["choices"].items()]
            model = (fit_backward(training) if backward else
                     fit(sampled, KEYS, include_stale=False, target=lambda row: row["gain"]))
            key = f"{held}/fee-{fee}"
            folds[key] = {"fit": model, "training_group_ids": sorted({row["group"] for row in training}),
                          "training_actions": len(sampled)}
            for row in evaluation:
                scores = scores_for(model, row["round"], row["choices"])
                best = max((0.0, *row["gains"].values()))
                action = select(scores)
                value = row["gains"].get(action, 0.0)
                for bucket in ("all", key):
                    agreement[bucket].update(states=1, teacher_would_buy=best > 0, predicted_buy=action is not None,
                                             correct_start=action is not None and value > 0,
                                             regret=round(best - value, 6))
    return {"matrix": commitment(matrix), "labels": commitment(labels), "folds": folds,
            "train_seed": TRAIN_SEED, "test_seed": EVAL_SEED, "diagnostic": agreement}


def replay(case, task, market, cards, fit_model, banks, *, wire=None, arms=ARMS):
    logs = {name: [] for name in arms}

    def selector(name):
        def choose(state, options):
            candidates = market.candidates(state, options, task)
            scores = ({probe: features["spot_value"] for probe, features in candidates.items()} if name == SPOT else
                      scores_for(fit_model, state.round, candidates))
            probe = None if name == OPEN and state.round else select(scores)
            logs[name].append({"round": state.round, "scores": {str(p): round(v, 8) for p, v in scores.items()},
                               "probe": probe})
            return probe

        return choose

    observed = simulate(case, task, task, cards, banks, wire=wire,
                        interventions=tuple((name, AT, "wait") for name in arms),
                        first_receipt_selectors={name: selector(name) for name in arms})
    for name in arms:
        receipts = observed["receipts"][name]
        early = [row for row in receipts if row[0] < AT]
        if len(early) > 1:
            raise ValueError("The bridge spent more than one receipt before publication")
        first = early[0][0] if early else len(task["response_calendar"])
        if (task["decisions"][WAIT][:first] != observed["decisions"][name][:first]
                or task["summary"][f"{WAIT}-passive"] != observed["summary"][f"{name}-passive"]
                or (not early and (receipts != task["receipts"][WAIT]
                                   or observed["summary"][name] != task["summary"][WAIT]))):
            raise ValueError("The control changed outside the early-purchase intervention")
    return {**observed, "choices": logs}


def summarize(rows, tasks, gate):
    totals = defaultdict(Counter)
    for row in rows:
        task = tasks[row["id"]]
        base = task["summary"][WAIT]["net"]
        arms = {arm: (row["summary"][arm], row["receipts"][arm]) for arm in ARMS}
        for arm in (WAIT, NEUTRAL, ANTICIPATE, "opening-gate"):
            route = gate[row["id"]] if arm == "opening-gate" else arm
            arms[arm] = task["summary"][route], task["receipts"][route]
        for arm, (actual, paid) in arms.items():
            early = sum(step < AT for step, *_ in paid)
            delta = actual["net"] - base
            for bucket in ("all", f"fee-{task['fee']}", domain(task), f"depth-{task['depth']}"):
                totals[f"{bucket}/{arm}"].update(tasks=1, net=actual["net"], gain=delta, early=early, paid=len(paid),
                                                 harmed=delta < 0, helped=delta > 0, pairs=len(paid) == LIMIT,
                                                 across_release=0 < early < len(paid))
    return totals


def check_blindness(rows, tasks):
    groups = defaultdict(list)
    for row in rows:
        task = tasks[row["id"]]
        key = task["layout"], task["scope"], task["fee"], task["seed"], tuple(task["response_calendar"])
        groups[key].append(row)
    for members in groups.values():
        for arm in ARMS:
            if any(row["choices"][arm] != members[0]["choices"][arm] for row in members):
                raise ValueError("A probe choice used rule information before its authenticated receipt")


def verify_rollouts(report, labels):
    actual = {row["id"]: row for row in report["rows"]}
    for group in labels["rows"]:
        runs = [actual[uid] for uid in group["worlds"] if uid in actual]
        if not runs:
            continue
        for arm in ARMS:
            path = [(step, probe) for step, probe, _ in runs[0]["receipts"][arm] if step < AT]
            if path:
                step, probe = path[0]
                bound = group["first_actions"][step]["values"][f"probe-{probe}"]
            else:
                bound = group["wait"]
            if sum(row["summary"][arm]["net"] for row in runs) != bound:
                raise ValueError("An executable first-receipt policy did not reproduce its counterfactual payoff")


def panel(cases, matrix, models, gate, cards, *, layout=None, assemble=False, record=False, parts=PARTS):
    matrix_id, model_id = commitment(matrix), commitment(models)
    if matrix_id != models["matrix"] or matrix_id != gate["matrix"] or matrix["notes"] != commitment(cards):
        raise ValueError("The tested policies were fitted from a different matrix")
    chosen = {row["id"]: row["routes"]["mean"] for row in gate["rows"]}
    tasks = {row["id"]: row for row in matrix["rows"] if row["seed"] == EVAL_SEED}
    names = [layout] if layout else sorted(cases)
    rows = []
    for name in names:
        candidates = [task for task in tasks.values() if task["layout"] == name]
        if not candidates:
            raise ValueError("The layout is absent from the evaluation fold")
        ids = [task["id"] for task in candidates]
        metadata = {"matrix": matrix_id, "models": model_id, "selection": commitment(ids)}
        path = parts / f"{name}.json"
        if assemble or (record and path.exists()):
            shard = billing.load(path)
        else:
            case, bank = cases[name], {}
            market = PublicEconomics(case)
            shard = {**metadata, "rows": []}
            for task in candidates:
                key = f"{domain(task)}/fee-{task['fee']}"
                model = models["folds"][key]["fit"]
                shard["rows"].append({"id": task["id"], **replay(case, task, market, cards, model, bank)})
            if record:
                parts.mkdir(exist_ok=True)
            save_or_check(path, shard, record)
        if [row["id"] for row in shard["rows"]] != ids or any(shard.get(k) != v for k, v in metadata.items()):
            raise ValueError("The bridge checkpoint does not match its fitted fold")
        check_blindness(shard["rows"], tasks)
        rows.extend(shard["rows"])
    return {"matrix": matrix_id, "models": model_id, "tasks": len(rows), "summary": summarize(rows, tasks, chosen), "rows": rows}


def native(cases, matrix, models, report, cards):
    if report["matrix"] != commitment(matrix) or report["models"] != commitment(models):
        raise ValueError("The signed replay requires the recorded folds")
    tasks = {row["id"]: row for row in matrix["rows"]}
    public = billing.load(TRANSFER_TASKS)
    public_tasks = {row["id"]: row for row in public["tasks"]}
    bought = [row for row in report["rows"] if any(step < AT for step, _, _ in row["receipts"][ARM])]

    def delta(row):
        return row["summary"][ARM]["net"] - tasks[row["id"]]["summary"][WAIT]["net"]

    selected = [max(bought, key=delta), min(bought, key=delta)] if bought else report["rows"][:1]
    if selected[0] == selected[-1]:
        selected = selected[:1]

    def run(root, dialect):
        output = {}
        for i, expected in enumerate(selected):
            uid = expected["id"]
            task = tasks[uid]
            case = cases[task["layout"]]
            model = models["folds"][f"{domain(task)}/fee-{task['fee']}"]["fit"]
            directory = root / f"{dialect}-{i}"
            with Wire(directory, f"bridge-{dialect}-{i}", dialect, provision(directory), response_timeout=60) as wire:
                observed = replay(case, task, PublicEconomics(case), cards, model, {}, wire=wire, arms=(ARM,))
            for key in ("summary", "receipts", "decisions", "choices"):
                if observed[key][ARM] != expected[key][ARM]:
                    raise ValueError("The signed bridge selected a different trajectory")

            probes = {step: probe for step, probe, _ in expected["receipts"][ARM]}
            plan = [(row[0], probes.get(step, -1)) for step, row in enumerate(expected["decisions"][ARM])]
            directory = root / f"{dialect}-public-{i}"
            with Wire(directory, f"bridge-public-{dialect}-{i}", dialect,
                      provision(directory), response_timeout=60) as wire:
                score, events = play_plan(case, task, public_tasks[uid], public["interface"], plan, notice_at=AT, wire=wire)
            received = [[e["round"], *e["receipt"][-2:]] for e in events if e["type"] == "receipt"]
            if ({key: score[key] for key in SETTLEMENT_KEYS} != expected["summary"][ARM]
                    or received != expected["receipts"][ARM]):
                raise ValueError("The signed public receipt or settlement disagrees with the policy replay")
            output[uid] = {"summary": expected["summary"][ARM], "receipts": received, "delta_to_wait": delta(expected)}
        return output

    with TemporaryDirectory(prefix="financial-bridge-") as scratch, ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(run, Path(scratch), dialect) for dialect in DIALECTS]
        verified = [job.result() for job in jobs]
    if verified[0] != verified[1]:
        raise ValueError("The signed dialects disagree on the bridge policy")
    return {"matrix": report["matrix"], "models": report["models"], "dialects": list(DIALECTS),
            "confirmed": verified[0]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--fit", action="store_true")
    modes.add_argument("--layout")
    modes.add_argument("--assemble", action="store_true")
    modes.add_argument("--native", action="store_true")
    targets = parser.add_mutually_exclusive_group()
    targets.add_argument("--rollouts", action="store_true")
    targets.add_argument("--backward", action="store_true")
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    cases, matrix = transfer_fixtures(), billing.load(MATRIX)
    model_path, result_path, parts, native_path, label_path = MODELS, OUT, PARTS, NATIVE, BRIDGE
    if args.rollouts or args.backward:
        from financial_choice_release_factorial_bridge_rollouts import OUT as ROLLOUTS

        suffix = "_backward" if args.backward else "_rollouts"
        model_path = MODELS.with_name(MODELS.stem + suffix + ".json")
        result_path = OUT.with_name(OUT.stem + suffix + ".json")
        parts = PARTS.with_name(PARTS.name + suffix)
        native_path = NATIVE.with_name(NATIVE.stem + suffix + ".json")
        label_path = ROLLOUTS
    if args.fit:
        result = train(cases, matrix, billing.load(label_path), backward=args.backward)
        save_or_check(model_path, result, args.record)
        print(encode(result["diagnostic"]["all"]))
    elif args.native:
        result = native(cases, matrix, billing.load(model_path), billing.load(result_path), billing.load(BALANCED_OUT)["cards"])
        save_or_check(native_path, result, args.record)
        print(encode(result["confirmed"]))
    else:
        models, gate, cards = billing.load(model_path), billing.load(GATE), billing.load(BALANCED_OUT)["cards"]
        result = panel(cases, matrix, models, gate, cards, layout=args.layout, assemble=args.assemble, record=args.record,
                       parts=parts)
        if args.assemble:
            if args.rollouts or args.backward:
                verify_rollouts(result, billing.load(label_path))
            save_or_check(result_path, result, args.record)
        print(encode({k: value for k, value in result["summary"].items() if k.startswith("all/")}))
