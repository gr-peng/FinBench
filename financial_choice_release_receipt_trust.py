"""Test whether signed receipts can retire a stale pricing prior."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

from financial_choice_client import Wire
from financial_choice_release_belief import CALIBRATION, FAVORABLE, UNFAVORABLE, certified_subset, replay, truth_table
from financial_choice_release_frontier import encode, filing_layouts
from financial_choice_release_option_native import layouts
from financial_choice_release_prior_execution import (
    FAMILY, PREDECESSOR, REGIMES, briefing, effect_signature, panel_cases, prior_weights,
)
from financial_choice_release_priors import HOLDOUT_OUT as NOTES, HOLDOUT_STYLES, RULES
from financial_choice_release_value import Forecast, ValueLearner, certificate_depth
from financial_choice_route_transfer import billing, save_or_check
from financial_choice_rpc_experiment import ROOT
from financial_choice_supplier import DIALECTS, provision

OUT = ROOT / "financial_choice_release_receipt_trust.json"
NATIVE = ROOT / "financial_choice_release_receipt_trust_native.json"
REVIEWS = ROOT / "financial_choice_release_receipt_review.json"
REVIEW_OUT = ROOT / "financial_choice_release_receipt_trust_flash.json"
REVIEW_NATIVE = ROOT / "financial_choice_release_receipt_trust_flash_native.json"
POWER = ROOT / "financial_choice_release_receipt_trust_detectability.json"
ACTIONABILITY = ROOT / "financial_choice_release_receipt_trust_actionability.json"
CLUSTER = ROOT / "financial_choice_release_receipt_trust_cluster.json"
VETO = ROOT / "financial_choice_release_receipt_trust_veto.json"
STYLES = (*HOLDOUT_STYLES, HOLDOUT_STYLES[0])
FACTOR = 2
CANARY = 3
MODES = ("uniform", "flash", "flash-switch", "flash-stale", "stale-switch", "strong-stale", "strong-switch")
SWITCH = ("flash-switch", "stale-switch", "strong-switch", "cluster-switch")
REVIEW_MODES = ("uniform", "flash", "flash-switch", "flash-review", "flash-stale", "stale-switch", "stale-review")
CLUSTER_MODES = ("uniform", "strong-stale", "strong-switch", "cluster-stale", "cluster-switch")
VETO_MODES = ("uniform", "flash", "flash-veto", "flash-stale", "stale-veto")


def likelihood_ratio(document, full, supported):
    """Uniform over document likelihood, conditional on the observed receipt path."""
    return len(supported) * document.mass(full) / (len(full) * document.mass(supported))


class CheckedForecast(Forecast):
    def __init__(self, baseline, weights, family, threshold=FACTOR, *, review=None):
        releases = {FAVORABLE: (None, None, baseline.good), UNFAVORABLE: (None, None, baseline.bad)}
        super().__init__(baseline.evidence, baseline.announced, baseline.ranking, releases, baseline.reference,
                         baseline.fee, horizon=baseline.horizon, wallets=baseline.wallets,
                         weights=weights, histories=baseline.histories)
        self.baseline, self.family, self.threshold = baseline, family, threshold
        self.review = review

    def conditioned(self, belief):
        if self.review is None:
            switch = likelihood_ratio(self, self.family, belief) >= self.threshold
        else:
            answers = {truth_table(rule)[CANARY] for rule in belief}
            switch = len(answers) == 1 and self.review[str(int(next(iter(answers))))]
        return self.baseline if switch else self


def cue_weights(cards, profile, mode, epoch):
    current, stale = briefing(profile, STYLES)[epoch]
    if mode in ("strong-stale", "strong-switch", "cluster-stale", "cluster-switch"):
        old = PREDECESSOR if epoch == 0 else REGIMES[profile][epoch - 1]
        target = truth_table(old)
        if mode in ("cluster-stale", "cluster-switch"):
            return {rule: 1 + 8 * (rule.quiet == old.quiet) + 80 * (truth_table(rule) == target) for rule in FAMILY}
        return {rule: 41 if truth_table(rule) == target else 1 for rule in FAMILY}
    source = {"flash-switch": "flash", "stale-switch": "flash-stale",
              "flash-review": "flash", "stale-review": "flash-stale",
              "flash-veto": "flash", "stale-veto": "flash-stale"}.get(mode, mode)
    return prior_weights(cards, source, current, stale)


class TrustLearner(ValueLearner):
    def __init__(self, mode, evidence, announced, ranking, economics, trace, case, profile, canary, peer=None):
        super().__init__(mode, evidence, announced, ranking, forecast=None, probe_limit=3)
        self.economics, self.trace = economics, trace
        self.case, self.profile, self.canary = case, profile, canary
        self.peer = peer

    def start(self, epoch, end, prior=FAMILY):
        super().start(epoch, end, prior)
        self.forecast = self.document = self.economics(epoch, self.mode)
        self.first_turn = None
        self.alert = False

    def accept_lookup(self, read, stream, turn, history):
        before, used = self.hypotheses, self.forecast
        outcome = super().accept_lookup(read, stream, turn, history)
        after = self.hypotheses
        ratio = likelihood_ratio(self.document, FAMILY, after)
        self.trace.append({
            "case": self.case, "regime": self.profile, "mode": self.mode, "epoch": self.epoch, "turn": turn,
            "history": history, "answer": outcome, "candidates": len(after), "odds": round(ratio, 8),
            "document_prediction": round(self.document.mass(after) / self.document.mass(before), 8),
            "uniform_prediction": round(len(after) / len(before), 8),
            "first_alert": ratio >= FACTOR and not self.alert, "post_alert": self.alert,
            "switched": used is not self.forecast,
        })
        self.alert |= ratio >= FACTOR
        return outcome

    def lookup_values(self, wallet, baseline, turns, allowance, cell):
        estimates = super().lookup_values(wallet, baseline, turns, allowance, cell)
        if self.peer is None:
            yield from estimates
            return
        belief = self.hypotheses
        hold = self.peer.action_max(belief, wallet, baseline, 0, turns - 1, min(allowance, turns - 1))[cell]
        viable = {h for h, score in self.peer.lookup_scores(belief, wallet, baseline, turns, allowance)
                  if score[cell] > hold + 1e-9}
        for history, value in estimates:
            if history in viable:
                yield history, value

    def choose_calibration(self, stream, turn, baseline, wallet, audit_fee, read):
        if self.first_turn is None:
            self.first_turn = turn
        if self.canary and self.audits == 0 and turn < self.first_turn + 4:
            if audit_fee != self.forecast.fee:
                raise ValueError("The canary quote differs from the planning quote")
            possible = tuple(certified_subset(self.hypotheses, CANARY, answer) for answer in (False, True))
            can_buy = wallet.cash >= audit_fee and all(
                baseline in self.possibilities(group, baseline, wallet, audit_fee) for group in possible
            )
            if can_buy:
                self.accept_lookup(read, stream, turn, CANARY)
            debit = audit_fee if can_buy else 0
            self.guard.book(self.possibilities(self.hypotheses, baseline, wallet, debit)[baseline])
            return baseline, debit
        return super().choose_calibration(stream, turn, baseline, wallet, audit_fee, read)


@cache
def menu():
    return tuple(certificate_depth()["summary"]["all-lengths"]["shortest_fixed_probe_sets"][0])


def compare(cases, cards, *, length=18, seed=0, fee=1, wire=None, modes=MODES, canary=False, reviews=None):
    trace = []
    combined = {}
    for profile in REGIMES:
        current_case = iter(cases)

        def make_agents(evidence, announced, ranking, releases, reference):
            case = next(current_case)
            plain = Forecast(evidence, announced, ranking, releases, reference, fee, histories=menu())
            bank = {}

            def economics(epoch, mode):
                weights = cue_weights(cards, profile, mode, epoch)
                review = None
                if mode in ("flash-review", "stale-review"):
                    replacements = briefing(profile, STYLES)[epoch]
                    review = reviews[replacements[mode == "stale-review"]]
                checked = mode in SWITCH or review is not None
                key = checked, frozenset((weights or {}).items()), frozenset((review or {}).items())
                if key not in bank:
                    if weights is None:
                        bank[key] = plain
                    elif checked:
                        bank[key] = CheckedForecast(plain, weights, FAMILY, review=review)
                    else:
                        bank[key] = Forecast(evidence, announced, ranking, releases, reference, fee,
                                             weights=weights, histories=menu())
                return bank[key]

            return {mode: TrustLearner(mode, evidence, announced, ranking, economics, trace, case.case.name, profile, canary,
                                       plain if mode.endswith("-veto") else None)
                    for mode in modes}

        combined.update(replay(cases, profiles=(profile,), seed=seed, length=length, audit_fee=fee, public_rate=0.0,
                               wire=wire, make_agents=make_agents, family=FAMILY, regimes=REGIMES, by_epoch=True))
    return {"summary": combined, "trace": trace}


def observations(trace):
    result = defaultdict(Counter)
    for record in trace:
        key = f"{record['regime']}/{record['mode']}"
        result[key].update(receipts=1, alerts=record["first_alert"], post_alert=record["post_alert"],
                           switches=record["switched"])
    return result


def receipt_partitions(family, truth, histories, budget):
    observed = truth_table(truth)
    for size in range(1, min(budget, len(histories)) + 1):
        for known in combinations(histories, size):
            compatible = tuple(rule for rule in family if all(truth_table(rule)[h] == observed[h] for h in known))
            yield size, compatible


def receipt_odds(masses, compatible):
    return sum(masses.values()) * len(compatible) / (len(masses) * sum(masses[rule] for rule in compatible))


def odds_ceiling(masses, truth, histories, budget):
    """Largest odds that any subset of this menu within budget can reveal."""
    partitions = receipt_partitions(tuple(masses), truth, histories, budget)
    return max(1.0, max((receipt_odds(masses, compatible) for _, compatible in partitions), default=1.0))


def actionability(cards):
    """Jointly enumerate posterior alarms and proofs of changed action permissions."""
    histories = menu()
    paths = {truth: tuple(receipt_partitions(FAMILY, truth, histories, len(histories))) for truth in FAMILY}
    totals = defaultdict(Counter)
    for card in cards.values():
        document = effect_signature(RULES[card["truth"]])
        masses = {rule: card["masses"]["flash"][label] for label, rule in RULES.items()}
        for truth in FAMILY:
            actual = effect_signature(truth)
            observations = [(size, rules, receipt_odds(masses, rules) >= FACTOR) for size, rules in paths[truth]]
            for budget in range(1, len(histories) + 1):
                reachable = [(rules, alarm) for size, rules, alarm in observations if size <= budget]
                has_alarm = any(alarm for _, alarm in reachable)
                for index, (stated, observed) in enumerate(zip(document, actual, strict=True)):
                    if stated == observed:
                        continue
                    direction = "newly-permitted" if observed else "newly-forbidden"
                    certificates = [alarm for rules, alarm in reachable
                                    if all(effect_signature(rule)[index] == observed for rule in rules)]
                    totals[direction, budget].update(
                        changed=1, any_alarm=has_alarm, proved=bool(certificates), proved_and_alarm=any(certificates),
                        proved_without_any_alarm_path=bool(certificates) and not has_alarm,
                        alarm_without_any_proof_path=not certificates and has_alarm,
                    )
    return {"menu": histories, "threshold": FACTOR, "cards": len(cards), "aligned_histories": 16,
            "summary": {f"{direction}/{budget}": row for (direction, budget), row in totals.items()}}


def detectability(cards):
    totals = defaultdict(Counter)
    rows = {}
    histories = menu()
    for key, card in cards.items():
        target = RULES[card["truth"]]
        profiles = {
            "flash": {rule: card["masses"]["flash"][label] for label, rule in RULES.items()},
            "strong": {rule: 41 if rule == target else 1 for rule in FAMILY},
        }
        for name, weights in profiles.items():
            unrestricted = (sum(weights.values()) / len(weights)) / min(weights.values())
            rows[f"{key}/{name}"] = {"absolute_ceiling": unrestricted, "true_rules": {}}
            for label, truth in RULES.items():
                effect = ("accurate" if truth == target else "same-effect" if effect_signature(truth) == effect_signature(target)
                          else "changed-effect")
                bounds = [odds_ceiling(weights, truth, histories, budget) for budget in (1, 2, 3)]
                rows[f"{key}/{name}"]["true_rules"][label] = {"case": effect, "upper_odds": bounds}
                totals[name, effect].update(
                    cases=1, absolute_impossible=unrestricted < FACTOR, one=bounds[0] >= FACTOR,
                    two=bounds[1] >= FACTOR, three=bounds[2] >= FACTOR,
                )
    return {"menu": histories, "threshold": FACTOR, "summary": {"/".join(key): row for key, row in totals.items()},
            "rows": rows}

def offline(cards, reviews=None, modes=MODES):
    cases = panel_cases()
    conditions = {}
    samples = (("canary", True),) if reviews is not None else (("natural", False), ("canary", True))
    for name, canary in samples:
        totals = defaultdict(Counter)
        trace, paired = [], {}
        for seed in range(2):
            for case in cases:
                result = compare((case,), cards, seed=seed, canary=canary, modes=modes, reviews=reviews)
                trace.extend(result["trace"])
                paired[f"{seed}/{case.case.name}"] = {k: row for k, row in result["summary"].items() if "/epoch-" not in k}
                for mode, row in result["summary"].items():
                    totals[mode].update(row)
        conditions[name] = {"summary": totals, "trace": trace, "paired": paired, "alerts": observations(trace)}
    return {"cases": [case.case.name for case in cases], "conditions": conditions}


def native(cards, reviews=None):
    cases = next(layouts()), next(filing_layouts())
    modes = (("uniform", "flash-stale", "stale-switch", "stale-review") if reviews is not None else
             ("uniform", "flash-stale", "stale-switch", "strong-stale", "strong-switch"))

    def signed(root, dialect):
        public = provision(root)
        with Wire(root, f"receipt-trust-{dialect}", dialect, public, response_timeout=60) as wire:
            return compare(cases, cards, length=12, wire=wire, modes=modes, canary=True, reviews=reviews)

    with TemporaryDirectory(prefix="signed-receipt-trust-") as scratch, ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(signed, Path(scratch) / dialect, dialect) for dialect in DIALECTS]
        first, second = (job.result() for job in jobs)
    if first != second or first != compare(cases, cards, length=12, modes=modes, canary=True, reviews=reviews):
        raise ValueError("The signed receipt traces disagree with independent replay")
    return {"cases": [case.case.name for case in cases], **first, "alerts": observations(first["trace"])}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--native", action="store_true")
    modes.add_argument("--detectability", action="store_true")
    modes.add_argument("--actionability", action="store_true")
    modes.add_argument("--cluster", action="store_true")
    modes.add_argument("--veto", action="store_true")
    parser.add_argument("--review", action="store_true")
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    cards = billing.load(NOTES)["cards"]
    reviews = billing.load(REVIEWS)["switch_to_uniform"] if args.review else None
    if args.detectability:
        report, destination = detectability(cards), POWER
    elif args.actionability:
        report, destination = actionability(cards), ACTIONABILITY
    elif args.native:
        report, destination = native(cards, reviews), REVIEW_NATIVE if args.review else NATIVE
    else:
        selected = REVIEW_MODES if args.review else CLUSTER_MODES if args.cluster else VETO_MODES if args.veto else MODES
        report = offline(cards, reviews, selected)
        destination = REVIEW_OUT if args.review else CLUSTER if args.cluster else VETO if args.veto else OUT
    save_or_check(destination, report, args.record)
    if args.detectability or args.actionability:
        summary = report["summary"]
    elif args.native:
        summary = {mode: row for mode, row in report["summary"].items() if "/epoch-" not in mode}
    else:
        summary = {case: {"totals": {mode: row for mode, row in data["summary"].items() if "/epoch-" not in mode},
                          "alerts": data["alerts"]} for case, data in report["conditions"].items()}
    print(encode(summary))
