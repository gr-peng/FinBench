"""Price reusable calibration evidence under a certified settlement guard."""

import argparse
from collections import Counter, OrderedDict, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from functools import lru_cache
from itertools import combinations, product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from financial_choice_client import Wire
from financial_choice_release_belief import (
    CALIBRATION, FAMILY, FAVORABLE, KINDS, MASK, MAX_AUDITS, UNFAVORABLE, Learner, Rule, calibration_receipt,
    certified_subset, replay, rights, shifted, simulation, truth_table,
)
from financial_choice_release_coverage import suite
from financial_choice_release_frontier import encode, filing_layouts
from financial_choice_release_leases import TARGET, comparable, paid_case
from financial_choice_release_option_native import layouts
from financial_choice_release_partial import PAIRS
from financial_choice_release_policy_learning import ABSTAIN, BUY, WALLETS, Wallet
from financial_choice_release_reactive import footprint
from financial_choice_release_signal_native import PREMIUM, menus
from financial_choice_route_transfer import save_or_check
from financial_choice_rpc_experiment import ROOT
from financial_choice_supplier import DIALECTS, provision

OUT = ROOT / "financial_choice_release_value.json"
FILINGS = ROOT / "financial_choice_release_value_filings.json"
NATIVE = ROOT / "financial_choice_release_value_native.json"
TWO_OUT = ROOT / "financial_choice_release_value_two.json"
TWO_FILINGS = ROOT / "financial_choice_release_value_two_filings.json"
TWO_NATIVE = ROOT / "financial_choice_release_value_two_native.json"
PANEL = ROOT / "financial_choice_release_value_panel.json"
DEPTH = ROOT / "financial_choice_release_value_certificate_depth.json"
DEPTH_NATIVE = ROOT / "financial_choice_release_value_certificate_depth_native.json"
HORIZON = 6
REACTION_RATE = 0.65
STATE_COUNT = MASK + 1
HISTORIES = tuple(range(STATE_COUNT))
OWN = np.repeat(np.arange(STATE_COUNT), STATE_COUNT)
REF = np.tile(np.arange(STATE_COUNT), STATE_COUNT)
NEXT = {(a, b): np.array([shifted(int(own), a) * STATE_COUNT + shifted(int(ref), b)
                          for own, ref in zip(OWN, REF, strict=True)]) for a, b in product((False, True), repeat=2)}
PLANS = ("forecast-passive", "value-myopic", "value-now", "value-wait")


@lru_cache(maxsize=512)
def partition_queries(belief, histories=HISTORIES):
    unique = {}
    for history in histories:
        yes = tuple(rule for rule in belief if truth_table(rule)[history])
        no = tuple(rule for rule in belief if not truth_table(rule)[history])
        if yes and no:
            unique.setdefault(frozenset((yes, no)), (history, no, yes))
    return tuple(unique.values())


@lru_cache(maxsize=512)
def domain(belief, ranking):
    intersection = frozenset.intersection(*(simulation(rule, ranking) for rule in belief))
    valid = np.array([(a, b) in intersection for a, b in zip(OWN, REF, strict=True)])
    return {key: valid & valid[successors] for key, successors in NEXT.items()}


@lru_cache(maxsize=1024)
def favorable_probabilities(belief, weights=()):
    tables = [truth_table(rule) for rule in belief]
    return (np.average(tables, axis=0, weights=weights) if weights else np.mean(tables, axis=0))[OWN]


class Forecast:
    def __init__(self, evidence, announced, ranking, releases, reference, audit_fee, *, horizon=HORIZON,
                 wallets=tuple(Wallet(*terms) for terms in WALLETS), weights=None, histories=HISTORIES,
                 reaction_calendar=None, sale_window=None, wallet_path=None, cash_overrides=()):
        self.evidence, self.announced, self.ranking = evidence, announced, ranking
        self.good, self.bad = (releases[tag][2] for tag in (FAVORABLE, UNFAVORABLE))
        self.reference, self.wallets = reference, wallets
        self.fee, self.horizon = audit_fee, horizon
        self.wallet_path = None if wallet_path is None else tuple(wallet_path)
        if self.wallet_path is not None and len(self.wallet_path) != horizon:
            raise ValueError("A wallet path must supply one wallet per forecast round")
        self.cash_overrides = dict(cash_overrides)
        if any(type(step) is not int or not 0 <= step < horizon or type(cash) is not int or cash < 0
               for step, cash in self.cash_overrides.items()):
            raise ValueError("Cash forecasts must refer to valid rounds and nonnegative balances")
        self.reaction_calendar = None if reaction_calendar is None else tuple(reaction_calendar)
        if self.reaction_calendar is not None and (len(self.reaction_calendar) != horizon or
                any(not 0 <= rate <= 1 for rate in self.reaction_calendar)):
            raise ValueError("The forecast calendar must provide one response probability per round")
        self.sale_window = None if sale_window is None else frozenset(sale_window)
        self._weights = {} if weights is None else dict(weights)
        if any(type(weight) is not int or weight < 1 for weight in self._weights.values()):
            raise ValueError("Every prior mass must be a positive integer")
        if any(type(state) is not int or state not in HISTORIES for state in histories):
            raise ValueError("The calibration menu contains an invalid history")
        self.histories = tuple(dict.fromkeys(histories))
        self.units = np.arange(horizon + 1)
        self.zero = np.zeros((len(self.units), len(OWN)))
        self.value = lru_cache(maxsize=512)(self._value)
        self.action_max = lru_cache(maxsize=2048)(self._action_max)
        self.rewards = lru_cache(maxsize=128)(self._rewards)
        self.moves = lru_cache(maxsize=1024)(self._moves)

    def _rewards(self, wallet):
        def vector(terms):
            return np.array([self.evidence.prediction(terms, wallet, a)[0] for a in range(ABSTAIN + 1)])

        exogenous = np.mean([vector(terms) for terms in self.announced], axis=0)
        return vector(self.good), vector(self.bad), exogenous

    def favorable(self, belief):
        weights = tuple(self._weights.get(rule, 1) for rule in belief) if self._weights else ()
        return favorable_probabilities(belief, weights)

    def rate(self, future_turns):
        return REACTION_RATE if self.reaction_calendar is None else self.reaction_calendar[self.horizon - future_turns - 1]

    def credit_cell(self, credit, turns=None):
        return min(credit // TARGET.numerator, self.horizon)

    def credit_axis(self, continuation):
        return self.units

    def projected_debit(self, pairs):
        return int(pairs == PAIRS)

    def subsequent(self, continuation, wallet, action, move, remaining, favorable, rate):
        return continuation[np.maximum(remaining, 0)[:, None], NEXT[move]]

    def scores(self, belief, wallet, baseline, debit, continuation, *, rate=REACTION_RATE):
        """Projected nets for every guard credit and paired history."""
        adjusted = replace(wallet, cash=wallet.cash - debit)
        good, bad, exogenous = self.rewards(adjusted)
        favorable = self.favorable(belief)
        rights = domain(belief, self.ranking)
        units = self.credit_axis(continuation)
        result = np.full((ABSTAIN + 1, len(units), len(OWN)), -np.inf)
        for action in range(ABSTAIN + 1):
            minimum = wallet.fee if action == BUY else PREMIUM if action in (1, 2) else 0
            if wallet.cash - debit < minimum:
                continue
            move = footprint(action), footprint(baseline)
            # Equal and one-way coverage both have minimum margin zero.
            remaining = units - self.projected_debit(comparable(action, baseline, wallet, debit))
            valid = (remaining[:, None] >= 0) & rights[move]
            projected = (1 - rate) * exogenous[action] + rate * (
                favorable * good[action] + (1 - favorable) * bad[action]
            )
            later = self.subsequent(continuation, adjusted, action, move, remaining, favorable, rate)
            result[action] = np.where(valid, projected - debit + later, -np.inf)
        return result

    def _moves(self, belief, wallet, baseline, debit, rate=REACTION_RATE):
        scores = self.scores(belief, wallet, baseline, debit, self.zero, rate=rate)
        moves = {}
        for action, table in enumerate(scores):
            if np.isfinite(table).any():
                cost = comparable(action, baseline, wallet, debit) == PAIRS
                key = (footprint(action), footprint(baseline)), cost
                if key not in moves:
                    moves[key] = table[-1]
                else:
                    moves[key] = np.maximum(moves[key], table[-1])
        return moves

    def _action_max(self, belief, wallet, baseline, debit, turns, probes):
        continuation = self.value(belief, turns, probes)
        best = np.full(self.zero.shape, -np.inf)
        for (move, cost), rewards in self.moves(belief, wallet, baseline, debit, self.rate(turns)).items():
            later = continuation[:len(self.units) - cost, NEXT[move]]
            np.maximum(best[cost:], rewards + later, out=best[cost:])
        return best

    def signature(self):
        # All forecasts use this announced wallet support. Actual clearing still uses the layout's own ledger.
        quotes = (
            (self.reference.decide("announced", w), tuple(tuple(a) for debit in (0, self.fee)
                                                         for a in self.rewards(replace(w, cash=w.cash - debit))))
            for w in self.wallets
        )
        return (self.fee, self.ranking, self.horizon, self.histories, self.reaction_calendar, self.sale_window,
                self.wallet_path, tuple(sorted(self.cash_overrides.items())),
                frozenset(self._weights.items()), tuple(quotes))

    def mass(self, belief):
        return sum(self._weights.get(rule, 1) for rule in belief) if self._weights else len(belief)

    def conditioned(self, belief):
        """Economics after an authenticated receipt. The proof support is provided separately."""
        return self

    def after_lookup(self, belief, turns):
        return self.conditioned(belief)

    def query_partitions(self, belief, turns, probes):
        return partition_queries(belief, self.histories)

    def lookup_scores(self, belief, wallet, baseline, turns, probes=1):
        if wallet.cash < self.fee or (self.sale_window is not None and self.horizon - turns not in self.sale_window):
            return
        mass = self.mass(belief)
        future_probes = min(probes - 1, turns - 1)
        for history, no, yes in self.query_partitions(belief, turns, probes):
            negative = self.after_lookup(no, turns).action_max(no, wallet, baseline, self.fee, turns - 1, future_probes)
            positive = self.after_lookup(yes, turns).action_max(yes, wallet, baseline, self.fee, turns - 1, future_probes)
            yield history, (self.mass(no) * negative + self.mass(yes) * positive) / mass

    def _value(self, belief, turns, probes):
        if turns == 0:
            return self.zero
        forecasts = []
        step = self.horizon - turns
        wallets = self.wallets if self.wallet_path is None else (self.wallet_path[step],)
        if step in self.cash_overrides:
            wallets = tuple(replace(wallet, cash=self.cash_overrides[step]) for wallet in wallets)
        for wallet in wallets:
            baseline = self.reference.decide("announced", wallet)
            best = self.action_max(belief, wallet, baseline, 0, turns - 1, min(probes, turns - 1))
            if probes:
                for _, purchase in self.lookup_scores(belief, wallet, baseline, turns, probes):
                    best = np.maximum(best, purchase)
            forecasts.append(best)
        return np.mean(forecasts, axis=0)


def planned_action_scores(forecast, belief, wallet, baseline, turns, probes, debit=0):
    continuation = forecast.value(belief, turns - 1, min(probes, turns - 1))
    return forecast.scores(belief, wallet, baseline, debit, continuation, rate=forecast.rate(turns - 1))


def preferred_lookup(values, best):
    selected = None
    for history, expected in values:
        if expected > best + 1e-9:
            best = expected
            selected = history
    return selected


class ValueLearner(Learner):
    def __init__(self, mode, evidence, announced, ranking, forecast, *, probe_limit=None, audit_limit=MAX_AUDITS,
                 commit_purchases=True):
        super().__init__(mode, evidence, announced, ranking)
        self.forecast = forecast
        if probe_limit is not None and (type(probe_limit) is not int or not 1 <= probe_limit <= MAX_AUDITS):
            raise ValueError("The planning probe limit must be between one and the release limit")
        self.probe_limit = probe_limit
        if type(audit_limit) is not int or not 0 <= audit_limit <= MAX_AUDITS:
            raise ValueError("The physical audit limit exceeds the scope contract")
        self.audit_limit = audit_limit
        self.commit_purchases = commit_purchases

    @property
    def isolated_lookup(self):
        return self.mode != "forecast-passive"

    def choose(self, stream, turn, baseline, wallet, audit_fee, read):
        return self.choose_calibration(stream, turn, baseline, wallet, audit_fee, read)

    def accept_lookup(self, read, stream, turn, history):
        label = read(f"{CALIBRATION}-{history}")
        outcome = calibration_receipt(label, stream, self.epoch, turn, history)
        self.hypotheses = certified_subset(self.hypotheses, history, outcome)
        self.forecast = self.forecast.after_lookup(self.hypotheses, self.end - turn)
        self.audits += 1
        return outcome

    def lookup_values(self, wallet, baseline, turns, allowance, cell):
        for history, expected in self.forecast.lookup_scores(self.hypotheses, wallet, baseline, turns, allowance):
            yield history, expected[cell]

    def select_lookup(self, wallet, baseline, turns, allowance, cell, best):
        return preferred_lookup(self.lookup_values(wallet, baseline, turns, allowance, cell), best)

    def choose_calibration(self, stream, turn, baseline, wallet, audit_fee, read):
        forecast = self.forecast
        if audit_fee != forecast.fee:
            raise ValueError("The physical price differs from the planning quote")
        cutoff = 1 if self.mode == "value-myopic" else forecast.horizon
        turns = min(cutoff, self.end - turn)
        if turns < 1:
            raise ValueError("The certificate scope expired")
        cell = forecast.credit_cell(self.guard.credit, turns), self.own * STATE_COUNT + self.reference
        valid = self.possibilities(self.hypotheses, baseline, wallet, 0)
        can_buy = self.isolated_lookup and self.audits < self.audit_limit
        limit = self.probe_limit if self.probe_limit is not None else (2 if self.mode == "value-two" else 1)
        allowance = min(limit, self.audit_limit - self.audits) if can_buy else 0
        wait = allowance if self.probe_limit is not None or self.mode in ("value-wait", "value-two") else 0
        no_buy = planned_action_scores(forecast, self.hypotheses, wallet, baseline, turns, wait)
        choice = max(valid, key=lambda action: (no_buy[(action, *cell)], -action))
        best = no_buy[(choice, *cell)]
        price = 0
        if can_buy and self.commit_purchases:
            selected = self.select_lookup(wallet, baseline, turns, allowance, cell, best)
            if selected is not None:
                self.accept_lookup(read, stream, turn, selected)
                forecast = self.forecast
                valid = self.possibilities(self.hypotheses, baseline, wallet, audit_fee)
                scores = planned_action_scores(forecast, self.hypotheses, wallet, baseline,
                                               turns, allowance - 1, audit_fee)
                choice = max(valid, key=lambda action: (scores[(action, *cell)], -action))
                price = audit_fee
        self.guard.book(valid[choice])
        return choice, price


def compare(cases, *, seed=0, length=36, fee=1, wire=None, two=False, bank=None):
    forecast = None
    previous = None
    bank = OrderedDict() if bank is None else bank

    def make_agents(evidence, announced, ranking, releases, reference):
        nonlocal forecast, previous
        if previous is not evidence:
            previous = evidence
            candidate = Forecast(evidence, announced, ranking, releases, reference, fee)
            key = candidate.signature()
            forecast = bank.setdefault(key, candidate)
            bank.move_to_end(key)
            if len(bank) > 6:
                bank.popitem(last=False)
        plans = (*PLANS, "value-two") if two else PLANS
        return {
            **{name: Learner(name, evidence, announced, ranking) for name in ("passive", "known", "calibration-decision")},
            **{name: ValueLearner(name, evidence, announced, ranking, forecast) for name in plans},
        }

    return replay(cases, seed=seed, length=length, audit_fee=fee, public_rate=0.0, wire=wire, make_agents=make_agents)


def offline(cases, two=False):
    conditions = tuple(product((36,) if two else (18, 36), (1, 2)))
    summaries = {f"fee-{fee}/length-{length}": defaultdict(Counter) for length, fee in conditions}
    bank = OrderedDict()
    for case in cases:
        for length, fee in conditions:
            totals = summaries[f"fee-{fee}/length-{length}"]
            for seed in range(2):
                for key, row in compare((case,), seed=seed, length=length, fee=fee, two=two, bank=bank).items():
                    totals[key].update(row)
    return {"layouts": len(cases), "seeds": 2, "summary": summaries}


def signed(root, dialect, cases, two):
    public = provision(root)
    with Wire(root, f"release-value-{dialect}", dialect, public, response_timeout=60) as wire:
        return compare(cases, length=18, wire=wire, two=two)


def native(two=False):
    cases = (next(layouts()), next(filing_layouts()))
    with TemporaryDirectory(prefix="signed-release-value-") as scratch, ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(signed, Path(scratch) / dialect, dialect, cases, two) for dialect in DIALECTS]
        a, b = (future.result() for future in futures)
    if a != b or a != compare(cases, length=18, two=two):
        raise ValueError("The provider ledgers disagree with independent value planning")
    return {"cases": [layout.case.name for layout in cases], "summary": a}


def panel():
    representatives = {}
    for load in (layouts, filing_layouts):
        for case in load():
            representatives.setdefault(case.case.group, case)
    cases = tuple(representatives.values())
    result = offline(cases, two=True)
    return {**result, "cases": [case.case.name for case in cases]}


def shortest_query_sets(requirements):
    """Every requirement is a set of histories separating two disagreeing rules."""
    for count in range(STATE_COUNT + 1):
        feasible = [probe for probe in combinations(range(STATE_COUNT), count)
                    if all(set(probe) & requirement for requirement in requirements)]
        if feasible:
            return feasible
    raise ValueError("Behaviorally identical rules cannot disagree about permission")


def certificate_depth():
    expanded = {}
    for spec in product(range(1, 5), KINDS, (False, True)):
        rule = Rule(*spec)
        expanded.setdefault(truth_table(rule), rule)
    result = {}
    for name, candidates in (("original", FAMILY), ("all-lengths", tuple(expanded.values()))):
        demands = set()
        depths = Counter()
        for history, baseline in product(range(STATE_COUNT), (False, True)):
            pair = shifted(history, not baseline), shifted(history, baseline)
            allowing = tuple(rule for rule in candidates if pair in simulation(rule, (True, False)))
            opposing = tuple(rule for rule in candidates if rule not in allowing)
            depths["refuted"] += len(opposing)
            for truth in allowing:
                required = {frozenset(h for h in range(STATE_COUNT) if truth.bit(h) != other.bit(h))
                            for other in opposing}
                demands.update(required)
                minimum = min(len(query) for query in shortest_query_sets(required))
                depths[f"needs-{minimum}"] += 1
        result[name] = {"models": len(candidates), "aligned_moves": depths,
                        "shortest_fixed_probe_sets": shortest_query_sets(demands)}
    return {"summary": result}


def signed_depth(root, dialect, layout):
    releases, evidence, _, _ = suite(layout, ())
    _, announced = menus(layout, full=False)
    truth = Rule(3, "odd", True)
    belief, enlarged = FAMILY, (*FAMILY, truth)
    public = provision(root)
    observations, clearing = [], []
    wallet = Wallet(4, 1)
    with Wire(root, f"release-depth-{dialect}", dialect, public, response_timeout=60) as wire:
        for turn, history in enumerate((0, MASK)):
            key = f"{CALIBRATION}-{history}"
            proof = encode((CALIBRATION, layout.case.name, 0, turn, history, truth.bit(history)))
            terms = releases[truth.terms(history, "unused", True)][2]

            def decide(read):
                label = read(key)
                verified = calibration_receipt(label, layout.case.name, 0, turn, history)
                observations.append((history, verified))
                return ABSTAIN, 1

            result = paid_case(wire, layout, evidence, "endpoint", turn, terms, announced, wallet, {key: proof}, 1, decide)
            if result[2:] != (1, (key,)):
                raise ValueError("The endpoint receipt did not post its signed fee")
            belief = certified_subset(belief, history, observations[-1][1])
            enlarged = certified_subset(enlarged, history, observations[-1][1])

        permits = rights(belief, (True, False), 0, 0, True)[1][False]
        robust = rights(enlarged, (True, False), 0, 0, True)[1][False]
        for lane, history in (("own", 1), ("reference", 3)):
            terms = releases[truth.terms(history, "unused", True)][2]
            _, settled, fees, _ = paid_case(wire, layout, evidence, f"endpoint-{lane}", 0, terms,
                                            announced, wallet, {}, 1, lambda read: (BUY, 0))
            clearing.append((settled, fees))
        if not permits or robust or tuple(status for status, _ in clearing) != (False, True):
            raise ValueError("Expanded response support did not detect the false endpoint authorization")
    return {"queries": observations, "base_permits": permits, "expanded_permits": robust, "clearing": clearing}


def depth_native():
    layout = next(layouts())
    with TemporaryDirectory(prefix="signed-query-depth-") as scratch:
        a, b = (signed_depth(Path(scratch) / dialect, dialect, layout) for dialect in DIALECTS)
    if a != b:
        raise ValueError("Signed dialects disagree about the endpoint counterexample")
    return {"layout": layout.case.name, "summary": a}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--native", action="store_true")
    modes.add_argument("--filings", action="store_true")
    modes.add_argument("--panel", action="store_true")
    modes.add_argument("--certificate-depth", action="store_true")
    modes.add_argument("--certificate-depth-native", action="store_true")
    parser.add_argument("--two", action="store_true")
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    if args.native:
        result, path = native(args.two), TWO_NATIVE if args.two else NATIVE
    elif args.panel:
        result, path = panel(), PANEL
    elif args.certificate_depth:
        result, path = certificate_depth(), DEPTH
    elif args.certificate_depth_native:
        result, path = depth_native(), DEPTH_NATIVE
    else:
        cases = tuple(filing_layouts()) if args.filings else tuple(layouts())
        result = offline(cases, args.two)
        path = (TWO_FILINGS if args.filings else TWO_OUT) if args.two else (FILINGS if args.filings else OUT)
    save_or_check(path, result, args.record)
    print(encode(result["summary"]))
