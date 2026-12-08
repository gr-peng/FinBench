"""Learn receipt acquisition and continuation from matched signed prefixes."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from financial_choice_client import Wire
from financial_choice_release_belief import (
    CALIBRATION, MASK, TARGET, calibration_receipt, certified_subset, forecasts, replay, shifted, simulation, truth_table,
)
from financial_choice_release_coverage import suite
from financial_choice_release_frontier import encode
from financial_choice_release_information_oracle import WindowLearner
from financial_choice_release_opportunity_gate import (
    DOCUMENT, EVALUATION_SEEDS, GEOMETRY, JOINT, PROFILES, SETTLEMENT_KEYS, TRAIN_PROFILES, TWINS_NATIVE,
    AnchoredWindow, briefing_weights, estimate, feature_values, fit, geometry, panel,
)
from financial_choice_release_prior_execution import FAMILY, REGIMES
from financial_choice_release_priors import CODE, HOLDOUT_OUT, RULES
from financial_choice_release_reactive import footprint
from financial_choice_release_receipt_trust import menu
from financial_choice_route_transfer import billing, save_or_check
from financial_choice_rpc_experiment import ROOT
from financial_choice_supplier import DIALECTS, provision

WITNESS = ROOT / "financial_choice_release_receipt_policy_witness.json"
WITNESS_NATIVE = ROOT / "financial_choice_release_receipt_policy_witness_native.json"
LABELS = ROOT / "financial_choice_release_receipt_policy_labels.json"
OUT = ROOT / "financial_choice_release_receipt_policy.json"
CALIBRATED = ROOT / "financial_choice_release_receipt_policy_calibrated.json"
DEPLOYMENT = ROOT / "financial_choice_release_receipt_policy_deployment.json"
NATIVE = ROOT / "financial_choice_release_receipt_policy_native.json"
MISSTOP = ROOT / "financial_choice_release_receipt_policy_misstop_native.json"
FOCUS = 2
OPEN, FIRST_CLOSE, FOLLOW_CLOSE = 2, 6, 8
LENGTH = 18
PREFIX = REGIMES["ordinary"][:FOCUS]
STYLES = ("current", "stale")
DEV_SEEDS = (0, 1)
TRAIN_RULES = tuple(dict.fromkeys(rule for profile in TRAIN_PROFILES for rule in PROFILES[profile]))
TEST_RULES = tuple(dict.fromkeys(rule for profile in PROFILES if profile not in TRAIN_PROFILES for rule in PROFILES[profile]))
FIRST_FEATURES = (*GEOMETRY, *DOCUMENT, *JOINT, "entry_credit", "mass_yes", "value_separation", "permission_separation")
FOLLOW_FEATURES = (*FIRST_FEATURES, "answer", "posterior_immediate", "posterior_future", "posterior_permission",
                   "credit", "cash_after_debit", "remaining", "base_action_changed")


class FirstReceipt(WindowLearner):
    """Use one common paid lookup, then decide whether to enable subsequent purchases."""

    def __init__(self, evidence, announced, ranking, first, follow, *, length=LENGTH, focus=FOCUS):
        super().__init__(evidence, announced, ranking, range(OPEN, FOLLOW_CLOSE), length)
        self.first, self.follow, self.focus = first, follow, focus
        self.records = {}

    def start(self, epoch, end, prior=FAMILY):
        super().start(epoch, end, prior)
        self.entry_credit = self.guard.credit
        self.query, self.selected, self.enabled = None, False, False

    def calibration_queries(self, turn, baseline):
        if self.enabled and self.epoch == self.focus:
            return super().calibration_queries(turn, baseline)
        return ()

    def choose_calibration(self, stream, turn, baseline, wallet, fee, read):
        step = turn % self.length
        if self.epoch == self.focus and OPEN <= step < FIRST_CLOSE and self.audits == 0:
            if not self.selected:
                self.query = self.first(self.entry_credit)
                if self.query is not None and self.query not in menu():
                    raise ValueError("The first receipt escaped the declared query menu")
                self.selected = True
            if self.query is not None and wallet.cash >= fee:
                branches = tuple(certified_subset(self.hypotheses, self.query, bit) for bit in (False, True))
                legal = [self.possibilities(group, baseline, wallet, fee) for group in branches]
                before = self.possibilities(self.hypotheses, baseline, wallet, 0)
                common = [action for action in before if all(action in choices for choices in legal)]
                if common:
                    values = self.planner.values(wallet)
                    action = max(common, key=lambda option: (values[option], -option))
                    label = read(f"{CALIBRATION}-{self.query}")
                    answer = calibration_receipt(label, stream, self.epoch, turn, self.query)
                    self.hypotheses = branches[answer]
                    self.audits += 1
                    first = {
                        "probe": self.query, "answer": answer, "turn": step, "credit": self.guard.credit,
                        "cash_after_debit": wallet.cash - fee, "kept_footprint": footprint(action) == footprint(baseline),
                        "base_action_changed": action != max(before, key=lambda option: (values[option], -option)),
                    }
                    self.records[self.epoch] = first
                    self.enabled = self.follow(first)
                    self.guard.book(legal[answer][action])
                    return action, fee
        return super().choose_calibration(stream, turn, baseline, wallet, fee, read)


def fixed(evidence, announced, ranking, history, follow, length):
    return FirstReceipt(evidence, announced, ranking, lambda _credit: history, follow, length=length)


def verify_common(arms, report, history):
    stop, follow = (arms[f"{history}-{mode}"] for mode in ("stop", "follow"))
    if stop.records != follow.records or stop.entry_credit != follow.entry_credit:
        raise ValueError("The two continuation policies did not share the first paid receipt")
    if not stop.records and any(report[f"fork/epoch-{FOCUS}/{history}-{mode}"]["audited"] for mode in ("stop", "follow")):
        raise ValueError("Continuation purchased evidence without an authenticated first receipt")
    return stop.records.get(FOCUS)


def signed_witness(cases, frozen, *, native=False):
    name, seed = frozen["case"].rsplit("/", 1)
    case = next(layout for layout in cases if layout.case.name == name)
    length = LENGTH
    bound = frozen["bound"]
    positive, negative = (RULES[bound[side]] for side in ("positive", "negative"))
    histories = tuple(h for h in menu() if positive.bit(h) != negative.bit(h))
    if len(histories) != 1:
        raise ValueError("The reference witness must have exactly one separating query in the fixed menu")
    history = histories[0]

    def check(rule, wire=None):
        arms = None

        def make_agents(evidence, announced, ranking, _releases, _reference):
            nonlocal arms
            arms = {
                "no-audit": WindowLearner(evidence, announced, ranking, (), length),
                "deferred": AnchoredWindow(evidence, announced, ranking, range(2, 6), length, FOCUS),
                f"{history}-stop": fixed(evidence, announced, ranking, history, lambda _read: False, length),
                f"{history}-follow": fixed(evidence, announced, ranking, history, lambda _read: True, length),
                "branch": fixed(evidence, announced, ranking, history,
                                lambda receipt: receipt["answer"] == positive.bit(history), length),
            }
            return arms

        report = replay((case,), profiles=("fork",), seed=int(seed), length=length, audit_fee=1, public_rate=0,
                        family=FAMILY, regimes={"fork": (*PREFIX, rule)}, by_epoch=True, make_agents=make_agents, wire=wire)
        receipt = verify_common(arms, report, history)
        if receipt != arms["branch"].records.get(FOCUS):
            raise ValueError("The branching policy did not share the first paid read")
        summary = {mode: report[f"fork/epoch-{FOCUS}/{mode}"] for mode in arms}
        effect = summary["deferred"]["net"] - summary["no-audit"]["net"]
        expected = bound["gain"] if rule == positive else -bound["loss"]
        if effect != expected:
            raise ValueError("The witness failed to reproduce its fixed-policy economic gap")
        return {"receipt": receipt, "summary": summary}

    offline = {CODE[truth_table(rule)]: check(rule) for rule in (positive, negative)}
    if native:
        def signed(scratch, dialect):
            rows = {}
            for rule in (positive, negative):
                code = CODE[truth_table(rule)]
                directory = scratch / f"{dialect}-{code}"
                public = provision(directory)
                with Wire(directory, f"first-receipt-{dialect}-{code}", dialect, public, response_timeout=60) as wire:
                    rows[code] = check(rule, wire)
            return rows

        with TemporaryDirectory(prefix="first-receipt-") as scratch, ThreadPoolExecutor(max_workers=2) as pool:
            jobs = [pool.submit(signed, Path(scratch), dialect) for dialect in DIALECTS]
            for job in jobs:
                if job.result() != offline:
                    raise ValueError("Signed ledgers did not reproduce the independent first-receipt witness")
    return {"case": frozen["case"], "probe": history, "modes": offline}


def features(compiled, weights, credit, probe, receipt=None, *, length=LENGTH):
    static, response = compiled
    result = feature_values(static, response, weights)
    yes = np.array([rule.bit(probe) for rule in FAMILY])
    mass = np.array([weights[rule] for rule in FAMILY], dtype=float)
    probability = float(mass[yes].sum() / mass.sum())
    negative, positive = (np.average(response[keep], axis=0, weights=mass[keep]) for keep in (~yes, yes))
    result.update(entry_credit=min(credit, 3 * TARGET.numerator), mass_yes=probability,
                  value_separation=probability * (1 - probability) * float(abs(positive[0] + positive[1] - negative[0] - negative[1])),
                  permission_separation=probability * (1 - probability) * float(abs(positive[2] - negative[2])))
    if receipt is not None:
        posterior = positive if receipt["answer"] else negative
        result.update(answer=receipt["answer"], posterior_immediate=float(posterior[0]), posterior_future=float(posterior[1]),
                      posterior_permission=float(posterior[2]), credit=min(receipt["credit"], 3 * TARGET.numerator),
                      cash_after_debit=receipt["cash_after_debit"], remaining=length - receipt["turn"] - 1,
                      base_action_changed=receipt["base_action_changed"])
    return result


def collect(cases, cards, *, seeds, fees=(1, 2), rules=(*TRAIN_RULES, *TEST_RULES), length=LENGTH):
    rows = []
    for case, fee in product(cases, fees):
        compiled, arms = None, None

        def make_agents(evidence, announced, ranking, releases, reference):
            nonlocal compiled, arms
            if compiled is None:
                compiled = geometry(evidence, announced, ranking, releases, reference, length, fee)
            arms = {
                "no-audit": WindowLearner(evidence, announced, ranking, (), length),
                "deferred": AnchoredWindow(evidence, announced, ranking, range(2, 6), length, FOCUS),
                **{f"{h}-{name}": fixed(evidence, announced, ranking, h, lambda _read, go=go: go, length)
                   for h, (name, go) in product(menu(), (("stop", False), ("follow", True)))},
            }
            return arms

        for seed, rule in product(seeds, rules):
            active = (*PREFIX, rule)
            report = replay((case,), profiles=("fork",), seed=seed, length=length, audit_fee=fee, public_rate=0,
                            family=FAMILY, regimes={"fork": active}, by_epoch=True, make_agents=make_agents)
            records = {h: verify_common(arms, report, h) for h in menu()}
            context = {style: briefing_weights(cards, active, FOCUS, style == "stale") for style in STYLES}
            estimates = {}
            for style, weights in context.items():
                estimates[style] = {"first": {str(h): features(compiled, weights, arms[f"{h}-stop"].entry_credit, h) for h in menu()},
                                    "follow": {str(h): features(compiled, weights, arms[f"{h}-stop"].entry_credit, h,
                                                               receipt, length=length) for h, receipt in records.items()
                                               if receipt is not None}}
            outcomes = {mode: {key: report[f"fork/epoch-{FOCUS}/{mode}"][key] for key in SETTLEMENT_KEYS} for mode in arms}
            rows.append({"case": case.case.name, "family": case.case.group, "seed": seed, "fee": fee,
                         "rule": CODE[truth_table(rule)], "unseen_rule": rule in TEST_RULES,
                         "outcomes": outcomes, "receipts": records, "features": estimates})
    return {"cases": [case.case.name for case in cases], "length": length, "rows": rows}


def training_row(x, y):
    return {"features": {"current": x}, "delta": y}


def fit_delta(rows, keys):
    if not rows:
        raise ValueError("No examples were available to train the economic estimator")
    return fit(rows, keys, include_stale=False, target=lambda row: row["delta"])


def payoff(row, action, relative_to="no-audit"):
    return row["outcomes"][action]["net"] - row["outcomes"][relative_to]["net"]


def fit_follow(rows):
    return fit_delta([training_row(view["follow"][str(h)], payoff(row, f"{h}-follow", f"{h}-stop"))
                      for row in rows for view in row["features"].values() for h in menu() if str(h) in view["follow"]],
                     FOLLOW_FEATURES)


def follow_choice(model, view, history, threshold=0):
    after = view["follow"].get(str(history))
    return "follow" if after is not None and estimate(model, after) > threshold else "stop"


def fit_policy(rows):
    groups = sorted({row["family"] for row in rows})
    inner = {held: fit_follow([row for row in rows if row["family"] != held]) for held in groups}
    first = {}
    for history in menu():
        samples = []
        for row in rows:
            for view in row["features"].values():
                choice = follow_choice(inner[row["family"]], view, history)
                samples.append(training_row(view["first"][str(history)], payoff(row, f"{history}-{choice}")))
        first[str(history)] = fit_delta(samples, FIRST_FEATURES)
    fixed_modes = ("no-audit", "deferred", *(f"{h}-{step}" for h, step in product(menu(), ("stop", "follow"))))
    mean = {(fee, mode): sum(payoff(row, mode) for row in rows if row["fee"] == fee)
            for fee, mode in product(sorted({row["fee"] for row in rows}), fixed_modes)}
    best_fixed = {str(fee): max(fixed_modes, key=lambda mode: mean[fee, mode]) for fee in sorted({row["fee"] for row in rows})}
    return {"follow": fit_follow(rows), "first": first, "fixed": best_fixed}


def first_score(model, view):
    scores = {history: estimate(model["first"][str(history)], view["first"][str(history)]) for history in menu()}
    chosen = max(scores, key=scores.get)
    return chosen, scores[chosen]


def first_choice(model, view, threshold=0):
    chosen, score = first_score(model, view)
    return chosen if score > threshold else None


def calibrate(rows):
    """Choose price-specific margins only on inner held-out quotation families."""
    validated = defaultdict(list)
    for family in sorted({row["family"] for row in rows}):
        model = fit_policy([row for row in rows if row["family"] != family])
        for row in rows:
            if row["family"] != family:
                continue
            for style, view in row["features"].items():
                h, start = first_score(model, view)
                answer = view["follow"].get(str(h))
                continuation = estimate(model["follow"], answer) if answer is not None else -float("inf")
                validated[row["fee"]].append((style, start, continuation, payoff(row, f"{h}-stop"),
                                                payoff(row, f"{h}-follow"), row["outcomes"][f"{h}-stop"]["audited"],
                                                row["outcomes"][f"{h}-follow"]["audited"]))
    fitted = {}
    for fee, paths in validated.items():
        candidates = []
        for enter, follow in product((0, 1, 2, 4, 8), (-2, -1, 0, 1, 2)):
            expected = Counter()
            spent = 0
            for style, initial, second, stop_value, follow_value, stop_count, follow_count in paths:
                if initial > enter:
                    keep = second > follow
                    expected[style] += follow_value if keep else stop_value
                    spent += follow_count if keep else stop_count
            quality = min(expected[style] for style in STYLES), sum(expected.values()), -spent
            candidates.append((quality, enter, follow, expected))
        _, enter, follow, values = max(candidates, key=lambda row: row[0])
        fitted[str(fee)] = {"entry": enter, "follow": follow, "validation": dict(values)}
    return fitted


def entropy_first(view):
    def uncertainty(history):
        probability = view["first"][str(history)]["mass_yes"]
        return probability * (1 - probability)
    return max(menu(), key=uncertainty)


@cache
def permission_cuts(ranking):
    changes = tuple((shifted(history, not baseline), shifted(history, baseline))
                    for history, baseline in product(range(MASK + 1), (False, True)))
    regions = np.array([[pair in simulation(rule, ranking) for pair in changes] for rule in FAMILY])
    disagreements = np.sum(regions[:, None, :] != regions[None, :, :], axis=-1)
    return {h: disagreements * np.not_equal.outer([rule.bit(h) for rule in FAMILY], [rule.bit(h) for rule in FAMILY])
            for h in menu()}


def permission_first(view, weights, ranking):
    mass = np.array([weights[rule] for rule in FAMILY], dtype=float)
    cuts = permission_cuts(ranking)

    def score(history):
        balance = view["first"][str(history)]["mass_yes"]
        return float(mass @ cuts[history] @ mass), balance * (1 - balance)

    return max(menu(), key=score)


def assess(frozen, cards, cases, *, calibrated=False):
    totals, decisions, models = defaultdict(Counter), [], {}
    rows = frozen["rows"]
    rankings = {}
    for case in cases:
        releases, evidence, _, _ = suite(case, ())
        rankings[case.case.name] = forecasts(releases, evidence)
    for group in sorted({row["family"] for row in rows}):
        train = [row for row in rows if row["family"] != group and row["seed"] in DEV_SEEDS and not row["unseen_rule"]]
        model = models[group] = fit_policy(train)
        if calibrated:
            model["thresholds"] = calibrate(train)
        for row in rows:
            if row["family"] != group or row["seed"] not in EVALUATION_SEEDS:
                continue
            for style, inputs in row["features"].items():
                first = first_choice(model, inputs)
                entropy = entropy_first(inputs)
                weight = briefing_weights(cards, (*PREFIX, RULES[row["rule"]]), FOCUS, style == "stale")
                permission = permission_first(inputs, weight, rankings[row["case"]])
                selected = {
                    "no-audit": "no-audit", "deferred": "deferred", "trained-fixed": model["fixed"][str(row["fee"])],
                    "ranked-follow": f"{entropy}-follow", "ranked-adaptive": f"{entropy}-{follow_choice(model['follow'], inputs, entropy)}",
                    "permission-follow": f"{permission}-follow",
                    "permission-adaptive": f"{permission}-{follow_choice(model['follow'], inputs, permission)}",
                    "learned": "no-audit" if first is None else f"{first}-{follow_choice(model['follow'], inputs, first)}",
                    "learned-follow": "no-audit" if first is None else f"{first}-follow",
                    "learned-stop": "no-audit" if first is None else f"{first}-stop",
                    "hindsight": max(row["outcomes"], key=lambda arm: row["outcomes"][arm]["net"]),
                }
                if calibrated:
                    limits = model["thresholds"][str(row["fee"])]
                    chosen = first_choice(model, inputs, limits["entry"])
                    selected["calibrated"] = ("no-audit" if chosen is None else
                                              f"{chosen}-{follow_choice(model['follow'], inputs, chosen, limits['follow'])}")
                split = "heldout" if row["unseen_rule"] else "seen"
                for mode, arm in selected.items():
                    result = row["outcomes"][arm]
                    key = f"{split}/{style}/fee-{row['fee']}/{mode}"
                    opened = arm not in ("no-audit", "deferred")
                    totals[key].update(**result, gain=payoff(row, arm), scopes=1, selected_query=opened,
                                       purchased_first=opened and result["audited"] > 0)
                audit = {key: row[key] for key in ("case", "family", "seed", "fee", "rule", "unseen_rule")}
                decisions.append(dict(audit, condition=style, selected=selected, outcomes=row["outcomes"]))
    for cohort in sorted({key.rsplit("/", 1)[0] for key in totals}):
        stopped, followed, learned = (totals[f"{cohort}/{arm}"] for arm in ("learned-stop", "learned-follow", "learned"))
        extra = followed["audited"] - stopped["audited"]
        if not stopped["audited"] <= learned["audited"] <= followed["audited"]:
            raise ValueError("Different continuation decisions changed the initial acquisition budget")
        chance = (learned["audited"] - stopped["audited"]) / extra if extra else 0
        if not calibrated:
            totals[f"{cohort}/matched-random-follow"] = {
                "audited": learned["audited"], "scopes": learned["scopes"],
                "net": round(stopped["net"] + chance * (followed["net"] - stopped["net"]), 8),
                "gain": round(stopped["gain"] + chance * (followed["gain"] - stopped["gain"]), 8),
            }
        fixed = totals[f"{cohort}/permission-follow"]
        if calibrated and 0 < fixed["audited"] and learned["audited"] <= fixed["audited"]:
            take = learned["audited"] / fixed["audited"]
            totals[f"{cohort}/budget-matched-permission"] = {
                "audited": learned["audited"], "scopes": learned["scopes"],
                "gain": round(take * fixed["gain"], 8),
            }
    return {"length": frozen["length"], "summary": totals, "models": models, "decisions": decisions}


def deploy_case(case, cards, model, row, *, length, wire=None, compare_follow=False):
    rules = (*PREFIX, RULES[row["rule"]])
    weights = briefing_weights(cards, rules, FOCUS, row["condition"] == "stale")
    agents = {}
    policy = "calibrated" if "thresholds" in model else "learned"
    limits = model.get("thresholds", {}).get(str(row["fee"]), {"entry": 0, "follow": 0})

    def make_agents(evidence, announced, ranking, releases, reference):
        compiled = geometry(evidence, announced, ranking, releases, reference, length, row["fee"])
        entry = {}

        def start_choice(credit):
            entry["credit"] = credit
            view = {"first": {str(h): features(compiled, weights, credit, h) for h in menu()}}
            return first_choice(model, view, limits["entry"])

        def continue_choice(receipt):
            x = features(compiled, weights, entry["credit"], receipt["probe"], receipt, length=length)
            return estimate(model["follow"], x) > limits["follow"]

        agents.update({
            policy: FirstReceipt(evidence, announced, ranking, start_choice, continue_choice, length=length),
            "no-audit": WindowLearner(evidence, announced, ranking, (), length),
            "deferred": AnchoredWindow(evidence, announced, ranking, range(2, 6), length, FOCUS),
        })
        if compare_follow:
            agents["learned-follow"] = FirstReceipt(evidence, announced, ranking, start_choice, lambda _receipt: True, length=length)
        return agents

    observed = replay((case,), profiles=("fork",), seed=row["seed"], length=length, audit_fee=row["fee"], public_rate=0,
                      family=FAMILY, regimes={"fork": rules}, by_epoch=True, make_agents=make_agents, wire=wire)
    report = {mode: observed[f"fork/epoch-{FOCUS}/{mode}"] for mode in agents}
    for mode, result in report.items():
        arm = row["selected"][mode]
        if any(result[key] != row["outcomes"][arm][key] for key in SETTLEMENT_KEYS):
            raise ValueError("The deployed policy did not reproduce its paired economic outcome")
    if compare_follow and agents[policy].records != agents["learned-follow"].records:
        raise ValueError("The misstop comparison changed the first receipt")
    return {"summary": report, "receipt": agents[policy].records.get(FOCUS), "selected": row["selected"][policy]}


def deployment(cases, cards, report, *, native=False, calibrated=False):
    by_name = {case.case.name: case for case in cases}
    fee = 2 if calibrated else 1
    policy = "calibrated" if calibrated else "learned"
    rows = [r for r in report["decisions"] if r["case"] in by_name and r["fee"] == fee and r["unseen_rule"]]
    if native:
        def actually_continued(row):
            arm = row["selected"][policy]
            return arm.endswith("-follow") and row["outcomes"][arm]["audited"] > 1

        def actually_stopped(row):
            arm = row["selected"][policy]
            return arm.endswith("-stop") and row["outcomes"][arm]["audited"] == 1 and row["outcomes"][f"{arm.split('-')[0]}-follow"]["audited"] > 1

        followed = next((row for row in rows if actually_continued(row)), None)
        stopped = next((row for row in rows if actually_stopped(row)), None)
        rows = [row for row in (followed, stopped) if row is not None]
        if not rows:
            raise ValueError("No learned acquisition exercised a follow-or-stop branch")

    def execute(root=None, dialect=None):
        results = {}
        for index, row in enumerate(rows):
            case = by_name[row["case"]]
            model = report["models"][row["family"]]
            if root is None:
                result = deploy_case(case, cards, model, row, length=report["length"])
            else:
                directory = root / f"{dialect}-{index}"
                public = provision(directory)
                with Wire(directory, f"receipt-policy-{dialect}-{index}", dialect, public, response_timeout=60) as wire:
                    result = deploy_case(case, cards, model, row, length=report["length"], wire=wire)
            tag = "/".join(str(row[key]) for key in ("case", "seed", "rule", "condition"))
            results[tag] = result
        return results

    local = execute()
    if native:
        with TemporaryDirectory(prefix="receipt-policy-") as root, ThreadPoolExecutor(max_workers=2) as pool:
            active = [pool.submit(execute, Path(root), dialect) for dialect in DIALECTS]
            for result in active:
                if result.result() != local:
                    raise ValueError("The paid continuation policy differed between signed and local execution")
    totals = defaultdict(Counter)
    for tag, result in local.items():
        condition = tag.rsplit("/", 1)[1]
        for mode, outcome in result["summary"].items():
            totals[f"{condition}/{mode}"].update(outcome)
    return {"scopes": len(local), "summary": totals, "cases": local}


def misstop(cases, cards, report, frozen):
    def missed(row):
        chosen = row["selected"]
        return row["outcomes"][chosen["learned-follow"]]["net"] - row["outcomes"][chosen["learned"]]["net"]

    row = max((r for r in report["decisions"] if r["unseen_rule"] and r["condition"] == "stale" and r["fee"] == 1), key=missed)
    key = ("case", "seed", "fee", "rule")
    label = next(x for x in frozen["rows"] if all(x[k] == row[k] for k in key))
    model = report["models"][row["family"]]
    case = next(case for case in cases if case.case.name == row["case"])
    h = row["selected"]["learned"].split("-")[0]
    expected = estimate(model["follow"], label["features"]["stale"]["follow"][h])
    local = deploy_case(case, cards, model, row, length=report["length"], compare_follow=True)

    def signed(root, dialect):
        public = provision(root)
        with Wire(root, f"receipt-misstop-{dialect}", dialect, public, response_timeout=60) as wire:
            return deploy_case(case, cards, model, row, length=report["length"], wire=wire, compare_follow=True)

    with TemporaryDirectory(prefix="receipt-misstop-") as root, ThreadPoolExecutor(max_workers=2) as pool:
        runs = [pool.submit(signed, Path(root) / dialect, dialect) for dialect in DIALECTS]
        if any(run.result() != local for run in runs):
            raise ValueError("The signed false-stop witness changed the first receipt or net")
    return {"case": {k: row[k] for k in key}, "model_score": expected, "missed_net": missed(row), "result": local}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", action="store_true")
    parser.add_argument("--collect", action="store_true")
    parser.add_argument("--assess", action="store_true")
    parser.add_argument("--calibrated", action="store_true")
    parser.add_argument("--deployment", action="store_true")
    parser.add_argument("--misstop", action="store_true")
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    if args.misstop:
        cards = billing.load(HOLDOUT_OUT)["cards"]
        result = misstop(panel(2), cards, billing.load(OUT), billing.load(LABELS))
        save_or_check(MISSTOP, result, args.record)
        print(encode(result))
    elif args.deployment:
        cards = billing.load(HOLDOUT_OUT)["cards"]
        result = deployment(panel(2) if args.native else panel(1), cards,
                            billing.load(CALIBRATED if args.calibrated else OUT), native=args.native,
                            calibrated=args.calibrated)
        destination = NATIVE if args.native else DEPLOYMENT
        if args.calibrated:
            destination = destination.with_stem(f"{destination.stem}_calibrated")
        save_or_check(destination, result, args.record)
        print(encode({"scopes": result["scopes"], "summary": result["summary"]}))
    elif args.collect:
        cards = billing.load(HOLDOUT_OUT)["cards"]
        result = collect(panel(2), cards, seeds=(*DEV_SEEDS, *EVALUATION_SEEDS))
        save_or_check(LABELS, result, args.record)
        print(encode({"cases": result["cases"], "scopes": len(result["rows"])}))
    elif args.assess:
        result = assess(billing.load(LABELS), billing.load(HOLDOUT_OUT)["cards"], panel(2), calibrated=args.calibrated)
        save_or_check(CALIBRATED if args.calibrated else OUT, result, args.record)
        print(encode(result["summary"]))
    else:
        result = signed_witness(panel(1), billing.load(TWINS_NATIVE), native=args.native)
        save_or_check(WITNESS_NATIVE if args.native else WITNESS, result, args.record)
        print(encode(result))
