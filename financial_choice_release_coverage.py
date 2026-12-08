"""Preserve a signed settlement baseline while learning to reduce all-in fees."""

import argparse
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from fractions import Fraction
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

from financial_choice_client import Wire
from financial_choice_release_availability import expanded_variants
from financial_choice_release_fee_replay import terminal_charge, terminal_plan
from financial_choice_release_frontier import encode, filing_layouts
from financial_choice_release_option_native import layouts
from financial_choice_release_policy_learning import (
    ABSTAIN, BUY, PROFILES, WINDOW, Learner, afford, availability, best, execute, take, tape,
)
from financial_choice_release_signal_native import PREMIUM, menus
from financial_choice_route_transfer import save_or_check
from financial_choice_rpc_experiment import ROOT
from financial_choice_supplier import DIALECTS, provision
from sqlite_financial_contract_transfer import billing

OUT = ROOT / "financial_choice_release_coverage.json"
NATIVE = ROOT / "financial_choice_release_coverage_native.json"
FILINGS = ROOT / "financial_choice_release_coverage_filings.json"
NATIVE_FILINGS = ROOT / "financial_choice_release_coverage_native_filings.json"
STRESS = ROOT / "financial_choice_release_coverage_delayed.json"
FRONTIER = ROOT / "financial_choice_release_coverage_frontier.json"
LOOKAHEAD = ROOT / "financial_choice_release_coverage_lookahead.json"
NATIVE_LOOKAHEAD = ROOT / "financial_choice_release_coverage_native_lookahead.json"
STATES = {
    "baseline": (None, False),
    "net": (None, False),
    "net-abstain": (None, True),
    "forecast-90": (Fraction(9, 10), True),
    "floor-90": (Fraction(9, 10), False),
    "floor-90-abstain": (Fraction(9, 10), True),
    "floor-95-abstain": (Fraction(19, 20), True),
    "floor-100-abstain": (Fraction(1), True),
}
NATIVE_MODES = ("baseline", "net", "net-abstain", "floor-90", "floor-90-abstain")
PLANNED_MODES = {"safe-greedy-90": (Fraction(9, 10), True), "lookahead-90": (Fraction(9, 10), True)}


def credit_floor(action, baseline, wallet, numerator):
    # At this surplus, a paid query still buys any historically permitted reservation.
    dominates = action == baseline or (action == BUY and wallet.cash - wallet.fee >= PREMIUM)
    return 0 if dominates else -numerator


class CoverageLedger:
    """Carry a lower bound on prefix coverage until signed outcomes are available."""

    def __init__(self, target):
        self.p, self.q = target.numerator, target.denominator
        self.confirmed = 0
        self.pending = {}
        self.liability = 0
        self.next_turn = 0

    @property
    def credit(self):
        return self.confirmed + self.liability

    def admit(self, turn, action, baseline, wallet):
        if turn != self.next_turn:
            raise ValueError("Settlement rounds must be admitted in sequence")
        lower = credit_floor(action, baseline, wallet, self.p)
        if self.credit + lower < 0:
            action, lower = baseline, 0
        self.pending[turn] = lower
        self.liability += lower
        self.next_turn += 1
        return action

    def reconcile(self, turn, success, reference_success):
        if turn not in self.pending:
            raise ValueError("A settlement round had no unreconciled admission")
        lower = self.pending[turn]
        increment = self.q * int(success) - self.p * int(reference_success)
        if increment < lower:
            raise ValueError("A signed settlement contradicted the coverage lower bound")
        del self.pending[turn]
        self.liability -= lower
        self.confirmed += increment


class EvidenceCost:
    def __init__(self, layout):
        self.layout = layout
        self.signatures = {}
        self.expected = {}
        self.replayed = {}
        self.forecasts = {}

    def signature(self, products):
        if products not in self.signatures:
            self.signatures[products] = availability(self.layout, products)
        return self.signatures[products]

    def prediction(self, products, wallet, action):
        if action == ABSTAIN:
            return 0.0, False
        quote = products, wallet, action
        if quote not in self.forecasts:
            decision = take(self.signature(products), wallet, action)
            surplus = wallet.cash - wallet.fee * decision.read
            key = products, decision.hold, surplus
            if key not in self.expected:
                planner, plan = terminal_plan(self.layout, *key)
                expected = 0.0 if plan is None else plan.cost / planner.worlds
                self.expected[key] = self.layout.prefix_fee + expected
            self.forecasts[quote] = decision.utility(wallet) - self.expected[key], decision.settled
        return self.forecasts[quote]

    def charge(self, products, wallet, action):
        decision = take(self.signature(products), wallet, action)
        if action == ABSTAIN:
            return decision, 0
        key = products, decision.hold, wallet.cash - wallet.fee * decision.read
        if key not in self.replayed:
            settled, debit, _ = terminal_charge(self.layout, *key)
            if settled != decision.settled:
                raise ValueError("The independent fee replay changed settlement feasibility")
            self.replayed[key] = debit
        return decision, self.replayed[key] + decision.advance


class Strategy:
    def __init__(self, name, announced, evidence, reference, *, delay=0):
        self.name, self.evidence, self.reference = name, evidence, reference
        self.history, self.announced = deque(maxlen=WINDOW), announced
        self.target, self.abstain = STATES[name] if name in STATES else PLANNED_MODES[name]
        self.guard = CoverageLedger(self.target) if name.startswith("floor-") or name in PLANNED_MODES else None
        self.on_tape = 0
        self.delay = delay
        self.wallets = deque(maxlen=WINDOW)

    def projected(self, samples, wallet, actions):
        return tuple(tuple(self.evidence.prediction(terms, wallet, action) for action in actions) for terms in samples)

    def readiness_value(self, samples, actions):
        quotes = Counter(self.wallets)
        conditional = 0.0
        for wallet, count in quotes.items():
            baseline = self.reference.decide("announced", wallet)
            predictions = self.projected(samples, wallet, actions)
            values = tuple(sum(m * row[a][0] for m, row in zip(samples.values(), predictions, strict=True)) for a in actions)
            without_credit = max(values[a] for a in actions if credit_floor(a, baseline, wallet, self.guard.p) == 0)
            conditional += count * (max(values) - without_credit)
        return conditional / (sum(quotes.values()) * sum(samples.values()))

    def plan(self, samples, predictions, actions, means, wallet, baseline):
        p, q, credit = self.guard.p, self.guard.q, self.guard.credit
        bounds = {a: credit_floor(a, baseline, wallet, p) for a in actions}
        allowed = {a: lower for a, lower in bounds.items() if credit + lower >= 0}
        if self.name == "safe-greedy-90":
            return max(allowed, key=lambda a: (means[a], -a))
        ready = self.readiness_value(samples, actions)
        size = sum(samples.values())
        scores = {}
        for action, lower in allowed.items():
            if self.delay:
                # Later receipts can only release this lower bound. They are not available next round.
                probability = float(credit + lower >= p)
            else:
                probability = sum(m for m, row in zip(samples.values(), predictions, strict=True)
                                  if credit + q * row[action][1] - p * row[baseline][1] >= p) / size
            scores[action] = means[action] + ready * probability
        return max(scores, key=lambda a: (scores[a], -a))

    def choose(self, turn, wallet, baseline):
        if self.name == "baseline":
            return baseline, baseline
        if self.name in PLANNED_MODES:
            self.wallets.append(wallet)
        samples = Counter(self.history or self.announced)
        n = sum(samples.values())
        actions = range(ABSTAIN + int(self.abstain))
        predictions = self.projected(samples, wallet, actions)
        means = tuple(sum(m * row[action][0] for m, row in zip(samples.values(), predictions, strict=True)) / n
                      for action in actions)
        desired = best(means)
        if self.guard is not None:
            planned = self.plan(samples, predictions, actions, means, wallet, baseline) if self.name in PLANNED_MODES else desired
            return self.guard.admit(turn, planned, baseline, wallet), desired
        if self.target is not None:
            p, q = self.target.numerator, self.target.denominator
            delta = sum(m * (q * row[desired][1] - p * row[baseline][1])
                        for m, row in zip(samples.values(), predictions, strict=True)) / n
            return (desired if self.on_tape + delta >= 0 else baseline), desired
        return desired, desired

    def reveal(self, turn, wallet, products, settled):
        self.history.append(products)
        baseline = self.reference.decide("announced", wallet)
        shadow = take(self.evidence.signature(products), wallet, baseline).settled
        if self.guard is not None:
            self.guard.reconcile(turn, settled, shadow)
        if self.target is not None:
            self.on_tape += self.target.denominator * int(settled) - self.target.numerator * int(shadow)


def suite(layout, modes, *, delay=0):
    _, announced = menus(layout, full=False)
    terms = {tag: (tag, branch, actual) for tag, branch, actual, _ in expanded_variants(layout, announced)}
    evidence = EvidenceCost(layout)
    reference = Learner(tuple(evidence.signature(item) for item in announced))
    return terms, evidence, reference, {mode: Strategy(mode, announced, evidence, reference, delay=delay) for mode in modes}


def combine(total, *, wallet, outcome, debit, baseline, chosen, desired, opportunity, prefix, target):
    settled = outcome.settled
    total.update(cases=1, settled=settled, baseline=baseline, available=opportunity, fees=debit,
                 reads=outcome.read, abstained=chosen == ABSTAIN, advance=outcome.advance,
                 utility=wallet.value * settled - debit, blocked=chosen != desired,
                 prefix_breaches_90=10 * prefix[0] < 9 * prefix[1],
                 prefix_breaches_target=(target is not None and target.denominator * prefix[0] < target.numerator * prefix[1]))


def offline(cases, *, modes=tuple(STATES), delay=0, seeds=3):
    totals = defaultdict(Counter)
    for layout in cases:
        terms, evidence, reference, _ = suite(layout, ())
        _, announced = menus(layout, full=False)
        for profile, seed in product(PROFILES, range(seeds)):
            agents = {mode: Strategy(mode, announced, evidence, reference, delay=delay) for mode in modes}
            running, tickets = defaultdict(lambda: [0, 0]), defaultdict(deque)
            for turn, (segment, wallet, tag) in enumerate(tape(layout, profile, seed, 60)):
                actual = terms[tag][2]
                baseline = reference.decide("announced", wallet)
                signature = evidence.signature(actual)
                baseline_success = take(signature, wallet, baseline).settled
                for mode, agent in agents.items():
                    chosen, desired = agent.choose(turn, wallet, baseline)
                    outcome, debit = evidence.charge(actual, wallet, chosen)
                    prefix = running[mode]
                    prefix[0] += outcome.settled
                    prefix[1] += baseline_success
                    combine(totals[profile, mode], wallet=wallet, outcome=outcome, debit=debit, baseline=baseline_success,
                            chosen=chosen, desired=desired, opportunity=any(afford(signature, wallet.cash)),
                            prefix=prefix, target=agent.target)
                    tickets[mode].append((turn, wallet, actual, outcome.settled))
                    if len(tickets[mode]) > delay:
                        agent.reveal(*tickets[mode].popleft())
                    if agent.guard is not None and (agent.guard.credit < 0 or
                                                    agent.guard.q * prefix[0] - agent.guard.p * prefix[1] < agent.guard.credit):
                        raise ValueError("Coverage credit exceeded certified progress")
    return {"layouts": len(cases), "seeds": seeds, "delay": delay,
            "summary": {f"{profile}/{mode}": score for (profile, mode), score in totals.items()}}


def replay(root, dialects, cases, *, delay, length, modes):
    totals, rows = defaultdict(Counter), {}
    public = provision(root)
    profile = "meaning_shift"
    for i, layout in enumerate(cases):
        terms, evidence, reference, agents = suite(layout, modes, delay=delay)
        running, tickets = defaultdict(lambda: [0, 0]), defaultdict(deque)
        dialect = dialects[i % len(dialects)]
        with Wire(root, f"coverage-{i}-{dialect}", dialect, public, response_timeout=60) as wire:
            for turn, (segment, wallet, tag) in enumerate(tape(layout, profile, 0, length)):
                baseline = reference.decide("announced", wallet)
                for mode, agent in agents.items():
                    chosen, desired = agent.choose(turn, wallet, baseline)
                    authenticated = []

                    def remember(products, truth, omitted):
                        authenticated.append((products, truth))

                    outcome, truth, _, settled, debit = execute(wire, layout, mode, turn, terms[tag], wallet, chosen,
                                                                 on_publication=remember)
                    products, signature = authenticated[0]
                    expected, charged = evidence.charge(products, wallet, chosen)
                    if (expected, charged) != (outcome, debit):
                        raise ValueError("The full-cost projection disagreed with the physical authority")
                    base_success = take(signature, wallet, baseline).settled
                    prefix = running[mode]
                    prefix[0] += settled
                    prefix[1] += base_success
                    combine(totals[segment, mode], wallet=wallet, outcome=outcome, debit=debit, baseline=base_success,
                            chosen=chosen, desired=desired, opportunity=any(afford(truth, wallet.cash)),
                            prefix=prefix, target=agent.target)
                    tickets[mode].append((turn, wallet, products, settled))
                    if len(tickets[mode]) > delay:
                        agent.reveal(*tickets[mode].popleft())
                    credit = agent.guard.credit if agent.guard is not None else None
                    if agent.guard is not None and (credit < 0 or agent.guard.q * prefix[0] - agent.guard.p * prefix[1] < credit):
                        raise ValueError("Signed settlement coverage fell below the guard")
                    rows[f"{layout.case.name}/{turn}/{mode}"] = (tag, chosen, desired, settled, base_success, debit, credit)
    return {"cases": [layout.case.name for layout in cases], "profile": profile, "length": length, "delay": delay,
            "summary": {f"{segment}/{mode}": score for (segment, mode), score in totals.items()}, "rows": rows}


def native(cases, *, filing_quotes=False, planned=False):
    distinct = {}
    for layout in cases:
        distinct.setdefault(layout.case.group, layout)
    dialects = tuple(DIALECTS)
    length = 18 if filing_quotes else 36
    if filing_quotes:
        modes = ("baseline", "floor-90", "floor-90-abstain")
    elif planned:
        modes = ("floor-90-abstain", *PLANNED_MODES)
    else:
        modes = NATIVE_MODES
    with TemporaryDirectory(prefix="signed-release-coverage-") as scratch, ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(replay, Path(scratch) / order[0], order, tuple(distinct.values()), delay=4, length=length, modes=modes)
                for order in (dialects, dialects[::-1])]
        first, second = [job.result() for job in jobs]
    if first != second:
        raise ValueError("Signed tool interfaces disagreed on covered settlement")
    return first


def hindsight_frontier(choices, reference, target, *, every_prefix):
    """Minimum all-in fees for each final settlement count on a known tape."""
    active = {0: 0}
    baseline = 0
    for step, (possible, succeeded) in enumerate(zip(choices, reference, strict=True)):
        baseline += succeeded
        required = ((target.numerator * baseline + target.denominator - 1) // target.denominator
                    if every_prefix or step + 1 == len(reference) else 0)
        following = {}
        for count, spent in active.items():
            for settled, fee in possible:
                next_count, next_fee = count + int(settled), spent + fee
                if next_count >= required and (next_count not in following or next_fee < following[next_count]):
                    following[next_count] = next_fee
        active = following
    return active


def frontier(cases):
    """Compare causal execution to a clairvoyant optimum under the same prefix floor."""
    totals, rows = defaultdict(Counter), {}
    signed = billing.load(NATIVE)
    signed_rows = signed["rows"]
    expected_cases = set(signed["cases"])
    for layout in cases:
        if layout.case.name not in expected_cases:
            continue
        terms, evidence, reference, _ = suite(layout, ())
        for value in (6, 8, 10):
            possible, baseline, baseline_paid, maximum = [], [], 0, 0
            for turn, (_, base_wallet, tag) in enumerate(tape(layout, signed["profile"], 0, signed["length"])):
                wallet = replace(base_wallet, value=value)
                products = terms[tag][2]
                outcomes = tuple(evidence.charge(products, wallet, action) for action in range(ABSTAIN + 1))
                possible.append(tuple(sorted({(outcome.settled, fee) for outcome, fee in outcomes})))
                maximum += any(outcome.settled for outcome, _ in outcomes)
                baseline_outcome, paid = outcomes[reference.decide("announced", wallet)]
                baseline.append(baseline_outcome.settled)
                baseline_paid += paid
                if value == 6:
                    for mode in NATIVE_MODES:
                        row = signed_rows[f"{layout.case.name}/{turn}/{mode}"]
                        outcome, fee = outcomes[row[1]]
                        if (tag, outcome.settled, fee) != (row[0], row[3], row[5]):
                            raise ValueError("A hindsight menu disagreed with a signed execution choice")
            rows[f"{layout.case.name}/{value}"] = {}
            for percent, target in ((90, Fraction(9, 10)), (95, Fraction(19, 20)), (100, Fraction(1))):
                result = {"baseline": sum(baseline), "baseline_fees": baseline_paid, "feasible": maximum}
                guarded = hindsight_frontier(possible, baseline, target, every_prefix=True)
                terminal = hindsight_frontier(possible, baseline, target, every_prefix=False)
                for method, fees in (("prefix", guarded), ("terminal", terminal)):
                    booked = max(fees, key=lambda n: (value * n - fees[n], n))
                    result.update({f"{method}_settled": booked, f"{method}_fees": fees[booked],
                                   f"{method}_utility": value * booked - fees[booked]})
                if value == 6 and percent == 90:
                    mode = "floor-90-abstain"
                    executed = [signed_rows[f"{layout.case.name}/{turn}/{mode}"] for turn in range(len(baseline))]
                    result["signed_settled"] = sum(row[3] for row in executed)
                    result["signed_fees"] = sum(row[5] for row in executed)
                    result["signed_utility"] = value * result["signed_settled"] - result["signed_fees"]
                    if result["signed_utility"] > result["prefix_utility"]:
                        raise ValueError("A signed causal policy exceeded the hindsight prefix optimum")
                rows[f"{layout.case.name}/{value}"][percent] = result
                totals[value, percent].update(result)
    return {"cases": signed["cases"], "rows": rows,
            "summary": {f"{value}/{percent}": score for (value, percent), score in totals.items()}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--native", action="store_true")
    modes.add_argument("--filings", action="store_true")
    modes.add_argument("--native-filings", action="store_true")
    modes.add_argument("--delay", action="store_true")
    modes.add_argument("--frontier", action="store_true")
    modes.add_argument("--lookahead", action="store_true")
    modes.add_argument("--native-lookahead", action="store_true")
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    filing_quotes = args.filings or args.native_filings
    cases = tuple(filing_layouts()) if filing_quotes else tuple(layouts())
    if args.native or args.native_filings or args.native_lookahead:
        report = native(cases, filing_quotes=args.native_filings, planned=args.native_lookahead)
        path = NATIVE_FILINGS if args.native_filings else NATIVE_LOOKAHEAD if args.native_lookahead else NATIVE
    elif args.frontier:
        report, path = frontier(cases), FRONTIER
    elif args.lookahead:
        cohort = cases[::3]
        comparisons = ("baseline", "floor-90-abstain", *PLANNED_MODES)
        report = {"cases": [layout.case.name for layout in cohort],
                  "runs": {delay: offline(cohort, modes=comparisons, delay=delay, seeds=2) for delay in (0, 4, 12)}}
        path = LOOKAHEAD
    elif args.delay:
        cohort = cases[::3]
        report = {"cases": [l.case.name for l in cohort], "runs": {n: offline(cohort, delay=n, seeds=2) for n in (0, 4, 12)}}
        path = STRESS
    else:
        report, path = offline(cases), FILINGS if args.filings else OUT
    if filing_quotes:
        report["provenance"] = {layout.case.name: layout.case.bundle.provenance for layout in cases
                                if not args.native_filings or layout.case.name in report["cases"]}
    save_or_check(path, report, args.record)
    print(encode(report.get("summary", tuple(report.get("runs", {})))))
