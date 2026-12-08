"""Learn a disclosure-time procurement policy from public opening conditions."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

from financial_choice_client import Wire
from financial_choice_release_belief import TARGET, forecasts, simulation
from financial_choice_release_coverage import suite
from financial_choice_release_factorial_bench import (
    BALANCED_OUT, FOCUS, LIMIT, PRICES, ROOT, TARGET_PAIR, TRANSFER, TRANSFER_SEEDS,
    billing, commitment, encode, save_or_check, scope, tape, transfer_fixtures,
)
from financial_choice_release_factorial_notice import simulate
from financial_choice_release_factorial_notice_transfer import ARM, AT, NEUTRAL, OUT as MATRIX, WAIT, domain
from financial_choice_release_opportunity_gate import estimate, fit, geometry
from financial_choice_release_signal_native import menus
from financial_choice_supplier import DIALECTS, provision

OUT = ROOT / "financial_choice_release_factorial_transfer_release_gate.json"
NATIVE = ROOT / "financial_choice_release_factorial_transfer_release_gate_native.json"
NATIVE_OVERRIDES = ROOT / "financial_choice_release_factorial_transfer_release_gate_native_overrides.json"
TRAIN_SEED, EVAL_SEED = TRANSFER_SEEDS[-1], TRANSFER_SEEDS[0]
ROUTES = {WAIT: "wait", ARM: "anticipate", NEUTRAL: "neutral"}
FEATURES = ("spread", "unlock", "public_support", "credit", "cash_after_receipt", "future_reuse", "first_reuse")
MODES = ("mean", "floor")


def static_features(evidence, announced, ranking, releases, reference, briefing, calendar, fee):
    (_, spread, _), response = geometry(evidence, announced, ranking, releases, reference, len(calendar), fee)
    possible = scope(briefing)
    modeled = dict(zip(scope("full"), response, strict=True))
    first_reactive = next((step for step, active in enumerate(calendar) if active), len(calendar))
    return {
        "spread": spread,
        "unlock": float(mean(modeled[rule][1] for rule in possible)),
        "public_support": mean(TARGET_PAIR in simulation(rule, ranking) for rule in possible),
        "future_reuse": sum(calendar),
        "first_reuse": first_reactive - AT,
    }


def feature_values(static, wallet, credit, fee):
    return {**static, "credit": min(credit, 3 * TARGET.numerator), "cash_after_receipt": wallet.cash - fee}


def public_features(cases, rows):
    frozen = {}
    static_bank, wallet_bank = {}, {}
    for row in rows:
        layout = row["layout"]
        case = cases[layout]
        key = (layout, row["scope"], tuple(row["response_calendar"]), row["fee"])
        if key not in static_bank:
            releases, evidence, reference, _ = suite(case, ())
            ranking = forecasts(releases, evidence)
            _, announced = menus(case, full=False)
            static_bank[key] = static_features(evidence, announced, ranking, releases, reference, *key[1:])
        wallet_key = (layout, row["seed"])
        if wallet_key not in wallet_bank:
            wallet_bank[wallet_key] = next(wallet for _, epoch, wallet, _, _ in tape(row)(
                case, row["seed"], len(row["response_calendar"])) if epoch == FOCUS)
        frozen[row["id"]] = feature_values(static_bank[key], wallet_bank[wallet_key], row["entry_credit"], row["fee"])
    return frozen


def benefit(row, route):
    return row["summary"][route]["net"] - row["summary"][WAIT]["net"]


def grouped(rows, previews):
    groups = defaultdict(list)
    for row in rows:
        groups[row["layout"], row["seed"], row["fee"], row["scope"], tuple(row["response_calendar"])].append(row)
    contexts = []
    for group in groups.values():
        initial = group[0]
        features = previews[initial["id"]]
        if len({row["rule"] for row in group}) != len(group) or any(previews[row["id"]] != features for row in group):
            raise ValueError("The opening features distinguish rule identities before the first purchase")
        values = {arm: [benefit(row, arm) for row in group] for arm in ROUTES}
        contexts.append({
            "domain": domain(initial), "seed": initial["seed"], "fee": initial["fee"],
            "features": {"current": features}, "rows": group,
            "mean": {arm: mean(outcomes) for arm, outcomes in values.items()},
            "floor": {arm: min(outcomes) for arm, outcomes in values.items()},
        })
    return contexts


def pick(models, features):
    predicted = {route: 0.0 if route == WAIT else estimate(models[route], features) for route in ROUTES}
    return max(predicted, key=predicted.get), predicted


def evaluate(cases, source):
    rows = source["rows"]
    previews = public_features(cases, rows)
    contexts = grouped(rows, previews)
    models, report, summary = {}, [], defaultdict(Counter)
    for held in sorted({group["domain"] for group in contexts}):
        for fee in PRICES:
            train = [group for group in contexts if group["domain"] != held and group["seed"] == TRAIN_SEED
                     and group["fee"] != fee]
            test = [group for group in contexts if group["domain"] == held and group["seed"] == EVAL_SEED
                    and group["fee"] == fee]
            if not train or not test:
                raise ValueError("A fold has no training or evaluation contexts")
            fitted = {
                mode: {arm: fit(train, FEATURES, include_stale=False, target=lambda row: row[mode][arm])
                       for arm in (ARM, NEUTRAL)}
                for mode in MODES
            }
            key = f"{held}/fee-{fee}"
            models[key] = {"training_groups": len(train), "validation_groups": len(test), "fits": fitted,
                           "training": commitment([row["id"] for context in train for row in context["rows"]])}
            for context in test:
                features = context["features"]["current"]
                decisions = {mode: pick(fitted[mode], features) for mode in MODES}
                best = max(ROUTES, key=context["mean"].get)
                routes = {arm: arm for arm in ROUTES} | {mode: decision[0] for mode, decision in decisions.items()}
                routes["context-oracle"] = best
                for row in context["rows"]:
                    report.append({"id": row["id"], "fold": key, "features": features,
                                   "predictions": {mode: value[1] for mode, value in decisions.items()}, "routes": routes})
                    for method, selected in routes.items():
                        audit = row["receipts"][selected]
                        row_gain = benefit(row, selected)
                        before = sum(t < AT for t, *_ in audit)
                        for label in ("all", key, held, f"fee-{fee}", f"depth-{row['depth']}"):
                            summary[f"{label}/{method}"].update(scopes=1, net=row["summary"][selected]["net"],
                                                               gain=row_gain, pre_release_receipts=before,
                                                               receipts=len(audit), two_receipts=len(audit) == LIMIT,
                                                               across_release=0 < before < len(audit),
                                                               negative_gain=min(0, row_gain), worse_than_wait=row_gain < 0)
    return {"matrix": commitment(source), "train_seed": TRAIN_SEED, "eval_seed": EVAL_SEED, "features": list(FEATURES),
            "models": models, "summary": summary, "rows": report}


def replay_fold(case, task, observed, selected, folds, cards, *, wire=None):
    chosen = []
    calendar = task["response_calendar"]

    def selector(evidence, announced, ranking, releases, reference, wallet, credit):
        static = static_features(evidence, announced, ranking, releases, reference, task["scope"], calendar, task["fee"])
        features = feature_values(static, wallet, credit, task["fee"])
        if features != selected["features"]:
            raise ValueError("The live opening observation differs from the fitted context")
        route, _ = pick(folds, features)
        chosen.append(route)
        return ROUTES[route]

    arm = "learned"
    replay = simulate(case, task, task, cards, {}, wire=wire, interventions=((arm, AT, "select"),),
                      release_selector=selector)
    expected = selected["routes"]["mean"]
    if chosen != [expected, expected]:
        raise ValueError("Live policy selection did not reproduce both opening decisions")
    if any(replay[key][arm + suffix] != observed[key][expected + suffix]
           for key in ("summary", "receipts", "decisions") for suffix in ("", "-passive")):
        raise ValueError("Live selection did not reproduce the chosen harness policy")
    return {"route": expected, "summary": replay["summary"][arm], "receipts": replay["receipts"][arm]}


def native(cases, source, report, cards, *, overrides=False):
    if report["matrix"] != commitment(source):
        raise ValueError("The signed witnesses must use the original fitted evaluation")
    indexed = {row["id"]: row for row in billing.load(TRANSFER)["rows"]}
    rows = {row["id"]: row for row in source["rows"]}
    selected = [row for row in report["rows"] if not overrides or row["routes"]["mean"] != ARM]
    benchmark = ARM if overrides else WAIT
    if not selected:
        raise ValueError("The selected evaluation has no alternate routing examples")

    def delta(row):
        summary = rows[row["id"]]["summary"]
        return summary[row["routes"]["mean"]]["net"] - summary[benchmark]["net"]

    witnesses = [max(selected, key=delta), min(selected, key=delta)]
    if witnesses[0] == witnesses[1]:
        witnesses = witnesses[:1]

    def run(root, dialect):
        observed = {}
        for i, selection in enumerate(witnesses):
            uid, fold = selection["id"], selection["fold"]
            case = cases[indexed[uid]["layout"]]
            directory = root / f"{dialect}-{i}"
            with Wire(directory, f"release-gate-{dialect}-{i}", dialect, provision(directory), response_timeout=60) as wire:
                observed[uid] = replay_fold(case, indexed[uid], rows[uid], selection,
                                            report["models"][fold]["fits"]["mean"], cards, wire=wire)
        return observed

    with TemporaryDirectory(prefix="financial-release-gate-") as scratch, ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(run, Path(scratch), dialect) for dialect in DIALECTS]
        results = [job.result() for job in jobs]
    if results[0] != results[1]:
        raise ValueError("The two signed tool dialects disagreed on the selected trajectories")
    return {"matrix": report["matrix"], "confirmed": results[0]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    native_check = parser.add_mutually_exclusive_group()
    native_check.add_argument("--native", action="store_true")
    native_check.add_argument("--native-overrides", action="store_true")
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    cases, source = transfer_fixtures(), billing.load(MATRIX)
    if args.native or args.native_overrides:
        result = native(cases, source, billing.load(OUT), billing.load(BALANCED_OUT)["cards"], overrides=args.native_overrides)
        save_or_check(NATIVE_OVERRIDES if args.native_overrides else NATIVE, result, args.record)
        print(encode(result))
    else:
        result = evaluate(cases, source)
        save_or_check(OUT, result, args.record)
        print(encode({name: entry for name, entry in result["summary"].items() if name.startswith("all/")}))
