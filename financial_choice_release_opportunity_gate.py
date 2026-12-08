"""Learn when to open an early receipt window from paired scope-level outcomes."""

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
    FAVORABLE, MASK, TARGET, UNFAVORABLE, Rule, action_relations, replay, shifted, truth_table,
)
from financial_choice_release_frontier import encode, filing_layouts
from financial_choice_release_information_oracle import WindowLearner, margin
from financial_choice_release_option_native import layouts
from financial_choice_release_policy_learning import ABSTAIN, WALLETS, Wallet
from financial_choice_release_prior_execution import FAMILY, PREDECESSOR, REGIMES, prior_weights
from financial_choice_release_priors import CODE, HOLDOUT_OUT, HOLDOUT_STYLES, RULES
from financial_choice_release_reactive import footprint
from financial_choice_release_value import REACTION_RATE
from financial_choice_route_transfer import billing, save_or_check
from financial_choice_rpc_experiment import ROOT
from financial_choice_supplier import DIALECTS, provision
from finch_release_revalidation import commitment

DATA = ROOT / "financial_choice_release_opportunity_gate_labels.json"
OUT = ROOT / "financial_choice_release_opportunity_gate.json"
FEEDBACK_DATA = ROOT / "financial_choice_release_opportunity_gate_feedback_labels.json"
FEEDBACK_OUT = ROOT / "financial_choice_release_opportunity_gate_feedback.json"
NATIVE = ROOT / "financial_choice_release_opportunity_gate_native.json"
ANCHORED_DATA = ROOT / "financial_choice_release_opportunity_gate_anchored_labels.json"
ANCHORED_OUT = ROOT / "financial_choice_release_opportunity_gate_anchored.json"
ANCHORED_NATIVE = ROOT / "financial_choice_release_opportunity_gate_anchored_native.json"
DEPLOYMENT = ROOT / "financial_choice_release_opportunity_gate_deployment.json"
ROBUST = ROOT / "financial_choice_release_opportunity_gate_robust.json"
ROBUST_DEPLOYMENT = ROOT / "financial_choice_release_opportunity_gate_robust_deployment.json"
TWINS = ROOT / "financial_choice_release_opportunity_gate_twins.json"
TWINS_NATIVE = ROOT / "financial_choice_release_opportunity_gate_twins_native.json"
PASSIVE_STEPS = 2
DEVELOPMENT_SEEDS = (0, 1)
EVALUATION_SEEDS = (2, 3)
TRAIN_PROFILES = tuple(REGIMES)
PROFILES = {
    **REGIMES,
    "heldout-monotone": (Rule(3, "all", True), Rule(4, "any", True), Rule(3, "any", False)),
    "heldout-parity": (Rule(2, "odd", False), Rule(4, "odd", True), Rule(3, "odd", False)),
}
SETTLEMENT_KEYS = ("net", "settled", "audited", "audit_fees", "prefix_breach")
GEOMETRY = ("fee", "settlement_spread", "cash_space", "uniform_immediate", "uniform_future", "uniform_permission")
DOCUMENT = ("doc_favorable_zero", "doc_favorable_steady", "doc_parity_mass", "doc_gated_direction")
JOINT = ("doc_immediate", "doc_future", "doc_permission")


class IndependentScope(WindowLearner):
    """Each scope starts with zero reserve so either paired execution can follow the last."""

    def start(self, epoch, end, prior=FAMILY):
        super().start(epoch, end, prior)
        self.planner.history.clear()
        self.guard.credit = 0


class ObservedScope(WindowLearner):
    def __init__(self, evidence, announced, ranking, releases, length, *, independent=True):
        super().__init__(evidence, announced, ranking, (), length)
        self.good, self.bad = (releases[tag][2] for tag in (FAVORABLE, UNFAVORABLE))
        self.observed, self.public_trace, self.credits = defaultdict(list), defaultdict(list), {}
        self.independent = independent

    def start(self, epoch, end, prior=FAMILY):
        super().start(epoch, end, prior)
        if self.independent:
            self.planner.history.clear()
            self.guard.credit = 0
        self.credits[epoch] = self.guard.credit

    def observe(self, turn, terms, own, shadow, answer, action, baseline):
        if turn % self.length < PASSIVE_STEPS:
            tag = None
            if self.good != self.bad:
                tag = True if terms == self.good else False if terms == self.bad else None
            self.observed[self.epoch].append((self.own, tag))
            self.public_trace[self.epoch].append((action, tuple(term.body for term in terms), own, shadow))
        super().observe(turn, terms, own, shadow, answer, action, baseline)


def panel(limit=3):
    by_group = defaultdict(list)
    for layouts_for_source in (layouts, filing_layouts):
        for layout in layouts_for_source():
            group = by_group[layout.case.group]
            if len(group) < limit:
                group.append(layout)
    return tuple(layout for cases in by_group.values() for layout in cases)


def contexts(reference, length):
    wallets = tuple(Wallet(*terms) for terms in WALLETS)
    baseline_actions = tuple(reference.decide("announced", wallet) for wallet in wallets)
    read_probability = np.mean([footprint(action) for action in baseline_actions])
    start = np.zeros(MASK + 1)
    start[0] = 1.0
    average = np.zeros_like(start)
    for step in range(length):
        if step >= 4:
            average += start / (length - 4)
        future = np.zeros_like(start)
        for history, probability in enumerate(start):
            future[shifted(history, False)] += probability * (1 - read_probability)
            future[shifted(history, True)] += probability * read_probability
        start = future
    return wallets, baseline_actions, average


def geometry(evidence, announced, ranking, releases, reference, length, fee):
    """Compile value bounds from hypothetical quotes and possible certified footprints."""
    wallets, baselines, history_weights = contexts(reference, length)
    expanded = tuple(releases[tag][2] for tag in (UNFAVORABLE, FAVORABLE))
    actions = range(ABSTAIN + 1)

    @cache
    def payouts(quote, wallet):
        return tuple(evidence.prediction(quote, wallet, action)[0] for action in actions)

    advertised = {wallet: np.mean([payouts(quote, wallet) for quote in announced], axis=0) for wallet in wallets}
    stable = [max(payouts(expanded[1], w)) - max(payouts(expanded[0], w)) for w in wallets]
    settlement_spread = float(np.mean(stable))
    cash_space = float(np.mean([wallet.cash - wallet.fee >= fee for wallet in wallets]))

    def permitted(support, history, baseline, wallet):
        return tuple(action for action, pairs in action_relations(support, ranking, history, history, baseline, wallet, 0)
                     if margin(pairs) >= -TARGET.numerator)

    default = {(h, wallet): permitted(FAMILY, h, baseline, wallet)
               for h in range(MASK + 1) if history_weights[h] > 0
               for wallet, baseline in zip(wallets, baselines, strict=True)}
    by_rule = []
    for rule in FAMILY:
        immediate, future, permission, direction = 0.0, 0.0, 0.0, 0.0
        for (history, wallet), normal in default.items():
            baseline = baselines[wallets.index(wallet)]
            offers = payouts(expanded[rule.bit(history)], wallet)
            ev = (1 - REACTION_RATE) * advertised[wallet] + REACTION_RATE * np.array(offers)
            enabled = permitted((rule,), history, baseline, wallet)
            deviations = tuple(action for action in enabled if action not in normal)
            mass = history_weights[history] / len(wallets)
            immediate += mass * (max(ev[action] for action in enabled) - max(ev[action] for action in normal))
            permission += mass * bool(deviations)
            direction += mass * any(footprint(action) is False for action in deviations)
            reference_next = shifted(history, footprint(baseline))
            best = max((int(rule.bit(shifted(history, footprint(action)))) - int(rule.bit(reference_next))
                        for action in enabled), default=0)
            future += mass * best * settlement_spread
        by_rule.append((immediate, future, permission, direction, float(rule.bit(0)),
                        float(np.dot(history_weights, truth_table(rule))), float(rule.kind == "odd")))
    return (fee, settlement_spread, cash_space), np.array(by_rule)


def feature_values(static, response, weights):
    uniform = np.mean(response, axis=0)
    prior = np.average(response, axis=0, weights=[weights[rule] for rule in FAMILY])
    features = (*static, *uniform[:3], *prior[4:], prior[3], *prior[:3])
    return dict(zip(GEOMETRY + DOCUMENT + JOINT, (float(x) for x in features), strict=True))


def briefing_weights(cards, rules, epoch, stale):
    style = HOLDOUT_STYLES[epoch % len(HOLDOUT_STYLES)]
    previous = PREDECESSOR if epoch == 0 else rules[epoch - 1]
    current_key, old_key = (f"{CODE[truth_table(rule)]}/{style}" for rule in (rules[epoch], previous))
    return prior_weights(cards, "flash-stale" if stale else "flash", current_key, old_key)


def revise(weights, observations):
    """A bounded economy-only update from ambiguous post-action quotes."""
    revised = dict(weights)
    for history, answer in observations:
        if answer is not None:
            revised = {rule: weight * (3 if rule.bit(history) == answer else 1) for rule, weight in revised.items()}
    return revised


def collect(cases, cards, *, seeds, fees=(1, 2), length=18, profiles=PROFILES, feedback=False):
    rows = []
    first = PASSIVE_STEPS if feedback else 0
    for layout in cases:
        for fee in fees:
            features = None
            observer = None

            def make_agents(evidence, announced, ranking, releases, reference):
                nonlocal features, observer
                if features is None:
                    features = geometry(evidence, announced, ranking, releases, reference, length, fee)
                observer = ObservedScope(evidence, announced, ranking, releases, length)
                return {"no-audit": observer, **{
                    mode: IndependentScope(evidence, announced, ranking, permitted, length)
                    for mode, permitted in (("early", range(first, first + 4)), ("unrestricted", range(length)))
                }}

            for seed, profile in product(seeds, profiles):
                report = replay((layout,), profiles=(profile,), seed=seed, length=length, audit_fee=fee, public_rate=0.0,
                                family=FAMILY, regimes=profiles, by_epoch=True, make_agents=make_agents)
                for epoch in range(len(profiles[profile])):
                    outcomes = {mode: {k: report[f"{profile}/epoch-{epoch}/{mode}"][k] for k in SETTLEMENT_KEYS}
                                for mode in ("no-audit", "early", "unrestricted")}
                    weights = {condition: briefing_weights(cards, profiles[profile], epoch, stale)
                               for condition, stale in (("current", False), ("stale", True))}
                    flags = {condition: feature_values(*features, mass) for condition, mass in weights.items()}
                    row = {"case": layout.case.name, "family": layout.case.group, "fee": fee, "seed": seed,
                           "profile": profile, "epoch": epoch, "features": flags, "outcomes": outcomes}
                    if feedback:
                        observations = observer.observed[epoch]
                        row["passive_observations"] = observations
                        row["updated_features"] = {condition: feature_values(*features, revise(mass, observations))
                                                   for condition, mass in weights.items()}
                    rows.append(row)
    return {"length": length, "cases": [layout.case.name for layout in cases], "rows": rows,
            **({"purchase_window_start": first} if feedback else {})}


class AnchoredWindow(WindowLearner):
    def __init__(self, evidence, announced, ranking, permitted, length, focus):
        super().__init__(evidence, announced, ranking, permitted, length)
        self.focus = focus

    def calibration_queries(self, turn, baseline):
        if self.epoch == self.focus:
            return super().calibration_queries(turn, baseline)
        return ()


def anchored_collect(cases, cards, *, seeds, fees=(1, 2), length=18, profiles=PROFILES):
    rows = []
    for layout, fee in product(cases, fees):
        features = None
        observer = None

        def make_agents(evidence, announced, ranking, releases, reference):
            nonlocal features, observer
            if features is None:
                features = geometry(evidence, announced, ranking, releases, reference, length, fee)
            observer = ObservedScope(evidence, announced, ranking, releases, length, independent=False)
            windows = {"early": range(4), "deferred": range(PASSIVE_STEPS, PASSIVE_STEPS + 4), "unrestricted": range(length)}
            return {"no-audit": observer, **{
                f"{mode}-{epoch}": AnchoredWindow(evidence, announced, ranking, permitted, length, epoch)
                for (mode, permitted), epoch in product(windows.items(), range(3))
            }}

        for seed, profile in product(seeds, profiles):
            report = replay((layout,), profiles=(profile,), seed=seed, length=length, audit_fee=fee, public_rate=0.0,
                            family=FAMILY, regimes=profiles, by_epoch=True, make_agents=make_agents)
            for epoch in range(len(profiles[profile])):
                choices = {"no-audit": "no-audit", "early": f"early-{epoch}", "deferred": f"deferred-{epoch}",
                           "unrestricted": f"unrestricted-{epoch}"}
                for earlier, arm in product(range(epoch), choices.values()):
                    if report[f"{profile}/epoch-{earlier}/{arm}"] != report[f"{profile}/epoch-{earlier}/no-audit"]:
                        raise ValueError("The paired procurement branches did not share the same rollout prefix")
                outcomes = {key: {metric: report[f"{profile}/epoch-{epoch}/{arm}"][metric] for metric in SETTLEMENT_KEYS}
                            for key, arm in choices.items()}
                prior = {condition: briefing_weights(cards, profiles[profile], epoch, stale)
                         for condition, stale in (("current", False), ("stale", True))}
                observations = observer.observed[epoch]
                credit = observer.credits[epoch]
                flags = {key: dict(feature_values(*features, mass), credit=min(credit, 3 * TARGET.numerator))
                         for key, mass in prior.items()}
                updated = {key: dict(feature_values(*features, revise(mass, observations)), credit=flags[key]["credit"])
                           for key, mass in prior.items()}
                rows.append({"case": layout.case.name, "family": layout.case.group, "fee": fee, "seed": seed,
                             "profile": profile, "epoch": epoch, "features": flags, "updated_features": updated,
                             "passive_observations": observations, "initial_credit": credit, "outcomes": outcomes})
    return {"length": length, "cases": [layout.case.name for layout in cases], "rows": rows}


def twin_replay(layout, seed, rule, *, length=18, wire=None):
    prefix = REGIMES["ordinary"][:2]
    observer = None

    def make_agents(evidence, announced, ranking, releases, _reference):
        nonlocal observer
        observer = ObservedScope(evidence, announced, ranking, releases, length, independent=False)
        return {
            "no-audit": observer,
            "early": AnchoredWindow(evidence, announced, ranking, range(4), length, 2),
            "deferred": AnchoredWindow(evidence, announced, ranking, range(2, 6), length, 2),
        }

    report = replay((layout,), profiles=("twin",), seed=seed, length=length, audit_fee=1,
                    public_rate=0.0, family=FAMILY, regimes={"twin": (*prefix, rule)},
                    by_epoch=True, make_agents=make_agents, wire=wire)
    prior = report["twin/epoch-2/no-audit"]["net"]
    summary = {"rule": CODE[truth_table(rule)], "early": report["twin/epoch-2/early"]["net"] - prior,
               "deferred": report["twin/epoch-2/deferred"]["net"] - prior,
               "credit": observer.credits[2], "two_quotes": commitment(observer.public_trace[2])}
    return summary, report


def twin_cases(cases, *, length=18):
    """Hold the briefing and preceding scope fixed while changing the new response rule."""
    prefix = REGIMES["ordinary"][:2]
    cohort = {}
    for layout, seed in product(cases, EVALUATION_SEEDS):
        outcomes = [twin_replay(layout, seed, rule, length=length)[0] for rule in FAMILY]
        if len({row["credit"] for row in outcomes}) != 1:
            raise ValueError("Counterfactual rules differed before the new scope")

        def bounds(group, mode):
            winning = max(group, key=lambda row: row[mode])
            losing = min(group, key=lambda row: row[mode])
            gain, loss = winning[mode], -losing[mode]
            if gain <= 0 or loss <= 0:
                return None
            return {"gain": gain, "loss": loss, "positive": winning["rule"], "negative": losing["rule"],
                    "minimax_regret": round(gain * loss / (gain + loss), 8)}

        groups = defaultdict(list)
        for row in outcomes:
            groups[row["two_quotes"]].append(row)
        cohort[f"{layout.case.name}/{seed}"] = {"early": bounds(outcomes, "early"), "rules": outcomes,
                                               "deferred": {key: bounds(group, "deferred") for key, group in groups.items()}}
    return {"common_brief": CODE[truth_table(prefix[-1])], "fee": 1, "length": length, "scopes": cohort}


def twin_native(cases, frozen):
    examples = [(case, token, bound) for case, arms in frozen["scopes"].items()
                for token, bound in arms["deferred"].items() if bound]
    case, token, bound = max(examples, key=lambda item: item[2]["minimax_regret"])
    name, seed = case.rsplit("/", 1)
    layout = next(layout for layout in cases if layout.case.name == name)
    codes = (bound["positive"], bound["negative"])
    expected = {row["rule"]: row for row in frozen["scopes"][case]["rules"] if row["rule"] in codes}

    def check(root=None, dialect=None):
        reports = {}
        for code in codes:
            if root is None:
                summary, report = twin_replay(layout, int(seed), RULES[code], length=frozen["length"])
            else:
                directory = root / f"{dialect}-{code}"
                public = provision(directory)
                with Wire(directory, f"release-twin-{dialect}-{code}", dialect, public, response_timeout=60) as wire:
                    summary, report = twin_replay(layout, int(seed), RULES[code], length=frozen["length"], wire=wire)
            if summary != expected[code] or summary["two_quotes"] != token:
                raise ValueError("The native twin did not reproduce the identical public quote prefix and payoff")
            reports[code] = report
        return reports

    with TemporaryDirectory(prefix="release-twins-") as scratch, ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(check, Path(scratch), dialect) for dialect in DIALECTS]
        first, second = (job.result() for job in jobs)
    if first != second or first != check():
        raise ValueError("The twin consequences disagree with the independent replay")
    return {"case": case, "common_brief": frozen["common_brief"], "two_quotes": token,
            "bound": bound, "summary": first}


def gain(row):
    return row["outcomes"]["early"]["net"] - row["outcomes"]["no-audit"]["net"]


def fit(rows, keys, include_stale=True, *, target=gain):
    x = np.array([[variant[key] for key in keys]
                  for row in rows for variant in (row["features"].values() if include_stale else (row["features"]["current"],))])
    actual = np.array([target(row) for row in rows for _ in range(2 if include_stale else 1)], dtype=float)
    center, scale = np.mean(x, axis=0), np.std(x, axis=0)
    scale = np.where(scale > 1e-9, scale, 1)
    normal = np.clip((x - center) / scale, -3, 3)
    offset = float(np.mean(actual))
    penalty = len(x) * 0.1
    coef = np.linalg.solve(normal.T @ normal + penalty * np.eye(len(keys)), normal.T @ (actual - offset))
    return {"keys": list(keys), "center": center.tolist(), "scale": scale.tolist(), "coef": coef.tolist(), "offset": offset}


def estimate(model, features):
    if "blend" in model:
        geometry_model, joint_model = model["blend"]
        mix = model["document_mix"]
        return (1 - mix) * estimate(geometry_model, features) + mix * estimate(joint_model, features)
    if "leaf" in model:
        leaf = model["leaf"]
        return leaf["above"] if leaf["key"] and features[leaf["key"]] > leaf["threshold"] else leaf["below"]
    x = np.array([features[key] for key in model["keys"]])
    normal = np.clip((x - model["center"]) / model["scale"], -3, 3)
    return float(model["offset"] + np.dot(normal, model["coef"]))


def fit_stump(rows, keys):
    x = {key: np.array([variant[key] for row in rows for variant in row["features"].values()]) for key in keys}
    y = np.repeat(np.array([gain(row) for row in rows], dtype=float), 2)
    base = float(np.mean(y))
    best = max(0, base)
    selected = {"key": None, "threshold": 0.0, "above": base, "below": base}
    minimum = len(rows) // 4
    for key, values in x.items():
        for cut in np.unique(np.quantile(values, (0.25, 0.5, 0.75))):
            above = values > cut
            if min(above.sum(), (~above).sum()) < minimum or np.all(above) or not np.any(above):
                continue
            plus, minus = float(np.mean(y[above])), float(np.mean(y[~above]))
            score = (above.sum() * max(0, plus) + (~above).sum() * max(0, minus)) / len(y)
            if score > best:
                best = score
                selected = {"key": key, "threshold": float(cut), "above": plus, "below": minus}
    return {"leaf": selected}


def fit_robust_mix(rows, *, anchored):
    """Tune document reliance on fully held-out inner families and both brief conditions."""
    credit = ("credit",) if anchored else ()
    prediction = []
    groups = sorted({row["family"] for row in rows})
    for family in groups:
        other = [row for row in rows if row["family"] != family]
        a, b = fit(other, (*GEOMETRY, *credit)), fit(other, (*MODELS["joint"], *credit))
        for row in rows:
            if row["family"] == family:
                prediction.extend((condition, gain(row), estimate(a, features), estimate(b, features))
                                  for condition, features in row["features"].items())
    scores = {}
    for mix in (0.0, 0.25, 0.5, 0.75, 1.0):
        realized = {condition: 0 for condition in ("current", "stale")}
        for condition, value, geometry_score, joint_score in prediction:
            if (1 - mix) * geometry_score + mix * joint_score > 0:
                realized[condition] += value
        scores[mix] = realized
    best = max(scores, key=lambda mix: (min(scores[mix].values()), sum(scores[mix].values()), -mix))
    return best, scores


class GateScope(ObservedScope):
    def __init__(self, evidence, announced, ranking, releases, length, *,
                 static, weights, model, feedback, focus=None, carry=False):
        super().__init__(evidence, announced, ranking, releases, length, independent=not carry and focus is None)
        self.static, self.weights, self.model = static, weights, model
        self.feedback, self.focus = feedback, focus
        first = PASSIVE_STEPS if feedback else 0
        self.permitted = range(first, first + 4)

    def start(self, epoch, end, prior=FAMILY):
        super().start(epoch, end, prior)
        self.enabled = None

    def calibration_queries(self, turn, baseline):
        if turn % self.length not in self.permitted or (self.focus is not None and self.epoch != self.focus):
            return ()
        if self.enabled is None:
            weights = self.weights[self.epoch]
            if self.feedback:
                weights = revise(weights, self.observed[self.epoch])
            features = dict(feature_values(*self.static, weights), credit=min(self.credits[self.epoch], 3 * TARGET.numerator))
            score = estimate(self.model, features)
            self.enabled = score > 0
        return super().calibration_queries(turn, baseline) if self.enabled else ()


def signed_check(cases, cards, report, *, length=18, feedback=False, anchored=False):
    # Exercise a learned decision that actually charges a receipt and a learned rejection.
    rows = report["decisions"]
    candidates = defaultdict(list)
    for row in rows:
        if row["fee"] == 1:
            scope = row["epoch"] if anchored else -1
            candidates[(row["case"], row["seed"], row["profile"], row["condition"], scope)].append(row)

    def paid(scopes):
        return any(row["predictions"]["joint"] > 0 and row["outcomes"]["early"]["audited"] for row in scopes)

    def rejected(scopes):
        return any(row["predictions"]["joint"] <= 0 and row["outcomes"]["early"]["audited"] for row in scopes)

    examples = sorted(candidates)
    purchased = next((key for key in examples if paid(candidates[key])), None)
    declined = next((key for key in examples if key != purchased and rejected(candidates[key])), None)
    selected = tuple(key for key in (purchased, declined) if key is not None)
    if not selected:
        raise ValueError("No paid opportunity tested the gate")
    by_name = {layout.case.name: layout for layout in cases}

    def check_one(key, wire=None):
        name, seed, profile, condition, scope = key
        layout = by_name[name]
        weights = tuple(briefing_weights(cards, PROFILES[profile], epoch, condition == "stale") for epoch in range(3))
        model = report["models"][layout.case.group]["fits"]["joint"]

        def make_agents(evidence, announced, ranking, releases, reference):
            features = geometry(evidence, announced, ranking, releases, reference, length, 1)
            return {f"gate-{condition}": GateScope(evidence, announced, ranking, releases, length, static=features,
                                                    weights=weights, model=model, feedback=feedback,
                                                    focus=scope if anchored else None)}

        result = replay((layout,), profiles=(profile,), seed=seed, length=length, audit_fee=1, public_rate=0.0,
                        family=FAMILY, regimes=PROFILES, by_epoch=True, make_agents=make_agents, wire=wire)
        for row in candidates[key]:
            arm = "early" if row["predictions"]["joint"] > 0 else "no-audit"
            expected = row["outcomes"][arm]
            actual = result[f"{profile}/epoch-{row['epoch']}/gate-{condition}"]
            if any(actual[name] != expected[name] for name in SETTLEMENT_KEYS):
                raise ValueError("Closed-loop settlement did not reproduce the selected counterfactual scope")
        return result

    def signed(root, dialect):
        root.mkdir()
        ledger = {}
        for index, key in enumerate(selected):
            directory = root / str(index)
            public = provision(directory)
            with Wire(directory, f"release-opportunity-{dialect}", dialect, public, response_timeout=60) as wire:
                ledger["/".join(map(str, key))] = check_one(key, wire)
        return ledger

    with TemporaryDirectory(prefix="release-opportunity-") as scratch, ThreadPoolExecutor(max_workers=2) as pool:
        runs = [pool.submit(signed, Path(scratch) / dialect, dialect) for dialect in DIALECTS]
        first, second = (job.result() for job in runs)
    offline = {"/".join(map(str, key)): check_one(key) for key in selected}
    if first != second or first != offline:
        raise ValueError("The signed gate arms disagreed with independent replay")
    return {"feedback": feedback, "examples": selected, "summary": first}


def deployment(cases, cards, report, *, length=18, robust=False):
    """Carry each deployed arm's own balance across consecutive learned decisions."""
    totals, traces = defaultdict(Counter), {}
    for layout, seed, profile in product(cases, EVALUATION_SEEDS, PROFILES):
        stages = ("early",) if robust else ("early", "updated")
        fits = {stage: report[stage]["models"][layout.case.group]["fits"] for stage in stages}

        def make_agents(evidence, announced, ranking, releases, reference):
            features = geometry(evidence, announced, ranking, releases, reference, length, 1)
            arms = {
                mode: WindowLearner(evidence, announced, ranking, permit, length)
                for mode, permit in (("no-audit", ()), ("early", range(4)), ("deferred", range(2, 6)),
                                     ("unrestricted", range(length)))
            }
            for condition in ("current", "stale"):
                weights = tuple(briefing_weights(cards, PROFILES[profile], i, condition == "stale") for i in range(3))
                for stage in stages:
                    rules = ("geometry", "joint", "robust", "fixed-blend") if robust else ("joint", "stump")
                    for rule in rules:
                        arms[f"{stage}-{rule}-{condition}"] = GateScope(
                            evidence, announced, ranking, releases, length, static=features, weights=weights,
                            model=fits[stage][rule], feedback=stage == "updated", carry=True,
                        )
            return arms

        observed = replay((layout,), profiles=(profile,), seed=seed, length=length, audit_fee=1, public_rate=0.0,
                          family=FAMILY, regimes=PROFILES, make_agents=make_agents)
        traces[f"{layout.case.name}/{seed}/{profile}"] = observed
        for mode, result in observed.items():
            if result.get("prefix_breach"):
                raise ValueError("A deployed gate failed the coverage guard")
            totals[mode].update(result)
    return {"length": length, "cases": [layout.case.name for layout in cases], "summary": totals, "rows": traces}


MODELS = {
    "geometry": GEOMETRY,
    "document": ("fee", *DOCUMENT),
    "joint": (*GEOMETRY, *DOCUMENT, *JOINT),
}


def assess(frozen, *, use_feedback=False, anchored=False, deferred=False, robust=False):
    rows = frozen["rows"]
    if use_feedback:
        rows = [dict(row, features=row["updated_features"]) for row in rows]
    if deferred:
        rows = [dict(row, outcomes={**row["outcomes"], "early": row["outcomes"]["deferred"]}) for row in rows]
    models, decisions = {}, []
    for family in sorted({row["family"] for row in rows}):
        train = [row for row in rows if row["family"] != family and row["seed"] in DEVELOPMENT_SEEDS
                 and row["profile"] in TRAIN_PROFILES]
        with_credit = ("credit",) if anchored else ()
        fitted = {mode: fit(train, (*keys, *with_credit)) for mode, keys in MODELS.items()}
        fitted["current-only"] = fit(train, (*MODELS["joint"], *with_credit), include_stale=False)
        if anchored:
            fitted["stump"] = fit_stump(train, (*MODELS["joint"], *with_credit))
        entry = {"training_scopes": len(train), "fits": fitted}
        if robust:
            mix, validation = fit_robust_mix(train, anchored=anchored)
            pair = [fitted["geometry"], fitted["joint"]]
            fitted["robust"] = {"blend": pair, "document_mix": mix}
            fitted["fixed-blend"] = {"blend": pair, "document_mix": 0.5}
            entry["inner_validation"] = validation
        models[family] = entry
        for row in rows:
            if row["family"] != family or row["seed"] not in EVALUATION_SEEDS:
                continue
            context = {k: row[k] for k in ("case", "family", "fee", "seed", "profile", "epoch")}
            for condition, features in row["features"].items():
                estimates = {mode: estimate(model, features) for mode, model in fitted.items()}
                decisions.append(dict(context, condition=condition, predictions=estimates, outcomes=row["outcomes"]))
    return {"models": models, "scores": metrics(decisions), "decisions": decisions}


def metrics(decisions):
    totals = defaultdict(Counter)
    for row in decisions:
        split = "seen" if row["profile"] in TRAIN_PROFILES else "heldout"
        group = f"{split}/{row['condition']}/fee-{row['fee']}"
        chosen = {mode: "early" if predicted > 0 else "no-audit" for mode, predicted in row["predictions"].items()}
        chosen.update({"best-of-pair": "early" if gain(row) > 0 else "no-audit"})
        chosen.update({mode: mode for mode in ("early", "no-audit", "unrestricted")})
        for mode, selection in chosen.items():
            actual = row["outcomes"][selection]
            for segment in group, f"{group}/{row['profile']}":
                out = totals[f"{segment}/{mode}"]
                out.update(**actual, scopes=1, enabled=selection != "no-audit", gain=actual["net"] - row["outcomes"]["no-audit"]["net"],
                           profitable_enabled=selection == "early" and gain(row) > 0,
                           unprofitable_enabled=selection == "early" and gain(row) < 0)
    cohorts = {key.rsplit("/", 1)[0] for key in totals}
    for cohort in sorted(cohorts):
        all_early, selective = totals[f"{cohort}/early"], totals[f"{cohort}/joint"]
        fraction = selective["audited"] / all_early["audited"] if all_early["audited"] else 0
        totals[f"{cohort}/matched-random"] = {
            "scopes": all_early["scopes"], "audited": selective["audited"],
            "gain": round(fraction * all_early["gain"], 8),
            "net": round(totals[f"{cohort}/no-audit"]["net"] + fraction * all_early["gain"], 8),
        }
    return totals


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", action="store_true")
    parser.add_argument("--feedback", action="store_true")
    parser.add_argument("--anchored", action="store_true")
    parser.add_argument("--native", action="store_true")
    parser.add_argument("--deployment", action="store_true")
    parser.add_argument("--robust", action="store_true")
    parser.add_argument("--twins", action="store_true")
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    if args.twins and args.native:
        result = twin_native(panel(1), billing.load(TWINS))
        save_or_check(TWINS_NATIVE, result, args.record)
        print(encode(result["bound"]))
    elif args.twins:
        result = twin_cases(panel(1))
        save_or_check(TWINS, result, args.record)
        print(encode({key: {"early": row["early"], "deferred": [item for item in row["deferred"].values() if item]}
                      for key, row in result["scopes"].items()}))
    elif args.deployment:
        cards = billing.load(HOLDOUT_OUT)["cards"]
        result = deployment(panel(1), cards, billing.load(ROBUST if args.robust else ANCHORED_OUT), robust=args.robust)
        save_or_check(ROBUST_DEPLOYMENT if args.robust else DEPLOYMENT, result, args.record)
        print(encode(result["summary"]))
    elif args.robust:
        result = {"early": assess(billing.load(ANCHORED_DATA), anchored=True, robust=True)}
        save_or_check(ROBUST, result, args.record)
        print(encode({k: v for k, v in result["early"]["scores"].items() if k.count("/") == 3}))
    elif args.anchored and args.collect:
        cards = billing.load(HOLDOUT_OUT)["cards"]
        result = anchored_collect(panel(), cards, seeds=(*DEVELOPMENT_SEEDS, *EVALUATION_SEEDS))
        save_or_check(ANCHORED_DATA, result, args.record)
        print(encode({"cases": result["cases"], "scopes": len(result["rows"])}))
    elif args.anchored and not args.native:
        frozen = billing.load(ANCHORED_DATA)
        result = {"early": assess(frozen, anchored=True),
                  "deferred": assess(frozen, anchored=True, deferred=True),
                  "updated": assess(frozen, anchored=True, deferred=True, use_feedback=True)}
        save_or_check(ANCHORED_OUT, result, args.record)
        print(encode({stage: {k: v for k, v in row["scores"].items() if k.count("/") == 3}
                      for stage, row in result.items()}))
    elif args.native:
        cards = billing.load(HOLDOUT_OUT)["cards"]
        if args.anchored:
            report = billing.load(ANCHORED_OUT)["updated" if args.feedback else "early"]
        else:
            report = billing.load(FEEDBACK_OUT)["updated"] if args.feedback else billing.load(OUT)
        result = signed_check(panel(), cards, report, feedback=args.feedback, anchored=args.anchored)
        target = ANCHORED_NATIVE if args.anchored else NATIVE
        destination = target.with_stem(f"{target.stem}_feedback") if args.feedback else target
        save_or_check(destination, result, args.record)
        print(encode({"examples": result["examples"]}))
    elif args.collect:
        cards = billing.load(HOLDOUT_OUT)["cards"]
        result = collect(panel(), cards, seeds=(*DEVELOPMENT_SEEDS, *EVALUATION_SEEDS), feedback=args.feedback)
        save_or_check(FEEDBACK_DATA if args.feedback else DATA, result, args.record)
        print(encode({"cases": result["cases"], "scopes": len(result["rows"])}))
    elif args.feedback:
        frozen = billing.load(FEEDBACK_DATA)
        result = {"unchanged": assess(frozen), "updated": assess(frozen, use_feedback=True)}
        save_or_check(FEEDBACK_OUT, result, args.record)
        print(encode({stage: {k: v for k, v in row["scores"].items() if k.count("/") == 3}
                      for stage, row in result.items()}))
    else:
        result = assess(billing.load(DATA))
        save_or_check(OUT, result, args.record)
        print(encode({k: v for k, v in result["scores"].items() if k.count("/") == 3}))
