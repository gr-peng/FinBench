"""Bound attainable evidence utility on the same censored settlement ledger."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from functools import cache
from itertools import product
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

from financial_choice_client import Wire
from financial_choice_release_belief import (
    CALIBRATION, MAX_AUDITS, TARGET, Learner, action_relations, calibration_receipt, certified_subset, forecasts,
    release_stream, replay, shifted,
)
from financial_choice_release_coverage import suite
from financial_choice_release_frontier import encode
from financial_choice_release_policy_learning import Wallet
from financial_choice_release_prior_execution import FAMILY, REGIMES, panel_cases
from financial_choice_release_priors import HOLDOUT_OUT
from financial_choice_release_reactive import footprint
from financial_choice_release_receipt_trust import compare, menu
from financial_choice_release_value import partition_queries
from financial_choice_route_transfer import billing, save_or_check
from financial_choice_rpc_experiment import ROOT
from financial_choice_supplier import DIALECTS, provision

OUT = ROOT / "financial_choice_release_information_oracle.json"
WINDOWS = ROOT / "financial_choice_release_information_oracle_windows.json"
ONLINE = ROOT / "financial_choice_release_information_oracle_online_windows.json"
NATIVE = ROOT / "financial_choice_release_information_oracle_native.json"
COUNTERFACTUALS = ("no-audit", "shared", "separate", "free", "known")
POLICIES = ("forecast-passive", "uniform", "flash", "flash-stale")
P, Q = TARGET.numerator, TARGET.denominator


@dataclass(frozen=True)
class Release:
    epoch: int
    wallet: Wallet
    tag: str
    reactive: bool
    baseline: int
    reference_history: int
    shadow: bool
    paired: bool


def releases_for(layout, evidence, listings, reference, rules, seed, length, *, stream_source=release_stream):
    grader = Random(f"provenance-censor-{layout.case.name}-{seed}")
    history = 0
    for round_index, epoch, wallet, tag, reactive in stream_source(layout, seed, length):
        if round_index % length == 0:
            history = 0
        baseline = reference.decide("announced", wallet)
        exposed = rules[epoch].terms(history, tag, reactive)
        outcome, _ = evidence.charge(listings[exposed][2], wallet, baseline)
        grader.random()  # The online replay also draws for public transition evidence, at rate zero.
        paired = grader.random() < 0.5
        yield Release(epoch, wallet, tag, reactive, baseline, history, outcome.settled, paired)
        history = shifted(history, footprint(baseline))


def retain(frontier, history, support, count, credit, score):
    by_credit = frontier[history, support, count]
    if credit not in by_credit or score > by_credit[credit]:
        by_credit[credit] = score


def prune(frontier):
    selected = defaultdict(dict)
    for key, credits in frontier.items():
        best = None
        for credit, score in sorted(credits.items(), reverse=True):
            if best is None or score > best:
                selected[key][credit] = score
                best = score
    return selected


@cache
def margin(pairs, own=None, shadow=None):
    return min(Q * s - P * b for s, b in pairs if (own is None or own == s) and (shadow is None or shadow == b))


def advance(tape, rules, ranking, charge, fee, mode, active, *, start=0, stop=None, purchase_turns=None,
            return_plan=False, family=FAMILY, histories=None, audit_limit=MAX_AUDITS, credited_turns=None, paired_credit=True):
    """Advance a settlement frontier along an interval on the full phase clock."""
    histories = menu() if histories is None else histories
    previous = tape[start - 1].epoch if start else None
    for index in range(start, len(tape) if stop is None else stop):
        release = tape[index]
        truth = rules[release.epoch]
        if release.epoch != previous:
            reset = defaultdict(dict)
            for credits in active.values():
                for credit, score in credits.items():
                    retain(reset, 0, (truth,) if mode == "known" else family, 0, credit, score)
            active = prune(reset)
            previous = release.epoch
        wallet, baseline, ref = release.wallet, release.baseline, release.reference_history
        following = defaultdict(dict)
        for (own, belief, count), credits in active.items():
            tag = truth.terms(own, release.tag, release.reactive)

            def options(support, debit):
                return action_relations(support, ranking, own, ref, baseline, wallet, debit)

            plans = [(belief, 0, 0, -1, 0)]
            if mode == "known" and wallet.cash >= fee:
                # Full knowledge can mimic any former cash cap without buying evidence.
                plans.append((belief, fee, 0, -1, 0))
            can_purchase = purchase_turns is None or index in purchase_turns
            if mode in ("shared", "separate", "free") and count < audit_limit and can_purchase:
                bill = 0 if mode == "free" else fee
                debits = (fee,) if mode == "shared" else (0, fee)
                for history, no, yes in partition_queries(belief, histories):
                    actual = yes if truth.bit(history) else no
                    for debit in debits:
                        if wallet.cash < debit:
                            continue
                        left, right = options(no, debit), options(yes, debit)
                        if left and right:
                            reserve = max(-max(margin(pairs) for _, pairs in arm) for arm in (left, right))
                            plans.append((actual, debit, bill, history, reserve))

            for support, debit, bill, history, reserve in plans:
                purchased = history >= 0
                adjusted = replace(wallet, cash=wallet.cash - debit)
                for action, pairs in options(support, debit):
                    settled, charge_total = charge(tag, adjusted, action)
                    if (settled, release.shadow) not in pairs:
                        raise ValueError("Hindsight clearing escaped the certified outcome relation")
                    observed = (margin(pairs, settled, release.shadow if release.paired and paired_credit else None)
                                if credited_turns is None or index in credited_turns else margin(pairs))
                    required = max(reserve, -margin(pairs))
                    successor = shifted(own, footprint(action))
                    gain = wallet.value * settled - charge_total - bill
                    for credit, (net, cleared, neg_count, path) in credits.items():
                        if credit >= required:
                            carry = min(credit + observed, P * (len(tape) - index - 1))
                            steps = (*path, (action, history)) if return_plan else ()
                            keep = net + gain, cleared + settled, neg_count - purchased, steps
                            retain(following, successor, support, count + purchased, carry, keep)
        active = prune(following)
        if not active:
            raise ValueError("Every supported state must preserve a viable coverage path")
    return active


def optimum(tape, rules, ranking, charge, fee, mode, *, purchase_turns=None, return_plan=False,
            family=FAMILY, histories=None, initial_credit=0, audit_limit=MAX_AUDITS, by_purchase_count=False,
            credited_turns=None, paired_credit=True):
    """Hindsight can select the intervention, but pre-action guard credit is censored."""
    active = {(0, family, 0): {initial_credit: (0, 0, 0, ())}}
    active = advance(tape, rules, ranking, charge, fee, mode, active, purchase_turns=purchase_turns,
                     return_plan=return_plan, family=family, histories=histories, audit_limit=audit_limit,
                     credited_turns=credited_turns, paired_credit=paired_credit)
    net, settled, count, path = max(score for credits in active.values() for score in credits.values())
    results = {"net": net, "settled": settled, "audited": -count,
               "audit_fees": -count * fee if mode in ("shared", "separate") else 0}
    if return_plan:
        results["plan"] = path
    if by_purchase_count:
        frontier = {}
        for (_, _, purchased), credits in active.items():
            best = max(credits.values())[0]
            frontier[purchased] = max(frontier.get(purchased, best), best)
        results["net_by_purchases"] = frontier
    return results


class Witness(Learner):
    def __init__(self, mode, evidence, announced, ranking, plan):
        super().__init__(mode, evidence, announced, ranking)
        self.plan = plan

    @property
    def isolated_lookup(self):
        return True

    def choose_calibration(self, stream, turn, baseline, wallet, fee, read):
        action, history = self.plan[turn]
        debit = 0
        if history >= 0:
            if self.audits >= MAX_AUDITS or history not in menu():
                raise ValueError("The witness exceeded its approved calibration menu or budget")
            partitions = tuple(certified_subset(self.hypotheses, history, answer) for answer in (False, True))
            if not all(self.possibilities(support, baseline, wallet, fee) for support in partitions):
                raise ValueError("A proposed witness purchase cannot protect coverage for both outcomes")
            label = read(f"{CALIBRATION}-{history}")
            answer = calibration_receipt(label, stream, self.epoch, turn, history)
            self.hypotheses = partitions[answer]
            self.audits += 1
            debit = fee
        self.guard.book(self.possibilities(self.hypotheses, baseline, wallet, debit)[action])
        return action, debit


def native(layout, *, length=12, fee=1):
    listings, evidence, reference, _ = suite(layout, ())
    ranking = forecasts(listings, evidence)

    @cache
    def charge(tag, wallet, action):
        outcome, cost = evidence.charge(listings[tag][2], wallet, action)
        return outcome.settled, cost

    plans = {}
    for profile, rules in REGIMES.items():
        tape = tuple(releases_for(layout, evidence, listings, reference, rules, 0, length))
        plans[profile] = {mode: optimum(tape, rules, ranking, charge, fee, mode, return_plan=True)
                          for mode in ("no-audit", "shared")}

    def check(wire=None):
        verified = {}
        for profile, arms in plans.items():
            def make_agents(evidence, announced, ranking, _releases, _reference):
                return {mode: Witness(mode, evidence, announced, ranking, item["plan"]) for mode, item in arms.items()}

            rows = replay((layout,), profiles=(profile,), seed=0, length=length, audit_fee=fee, wire=wire,
                          public_rate=0.0, family=FAMILY, regimes=REGIMES, make_agents=make_agents)
            for mode, item in arms.items():
                observed = rows[f"{profile}/{mode}"]
                if observed["prefix_breach"] or any(observed[key] != item[key] for key in item if key != "plan"):
                    raise ValueError("Signed settlement did not attain the hindsight witness value")
            verified.update(rows)
        return verified

    def signed(root, dialect):
        public = provision(root)
        with Wire(root, f"release-information-{dialect}", dialect, public, response_timeout=60) as wire:
            return check(wire)

    with TemporaryDirectory(prefix="release-information-") as scratch, ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(signed, Path(scratch) / dialect, dialect) for dialect in DIALECTS]
        first, second = (job.result() for job in jobs)
    if first != second or first != check():
        raise ValueError("Signed hindsight witnesses disagree with independent replay")
    return {"layout": layout.case.name, "length": length, "fee": fee, "plans": plans, "summary": first}


class WindowLearner(Learner):
    def __init__(self, evidence, announced, ranking, permitted, length):
        super().__init__("calibration-decision", evidence, announced, ranking)
        self.permitted, self.length = permitted, length

    def calibration_queries(self, turn, baseline):
        if turn % self.length not in self.permitted:
            return ()
        return tuple(history for history in super().calibration_queries(turn, baseline) if history in menu())


def online_windows(layouts, *, length=18, seeds=(0, 1), fees=(1, 2)):
    permitted = {"no-audit": (), "early": range(4), "late": range(length - 4, length), "unrestricted": range(length)}
    totals, rows = defaultdict(Counter), {}

    def make_agents(evidence, announced, ranking, _releases, _reference):
        return {mode: WindowLearner(evidence, announced, ranking, turns, length) for mode, turns in permitted.items()}

    for layout, seed, fee in product(layouts, seeds, fees):
        report = replay((layout,), profiles=tuple(REGIMES), seed=seed, length=length, audit_fee=fee, public_rate=0.0,
                        family=FAMILY, regimes=REGIMES, make_agents=make_agents)
        rows[f"fee-{fee}/{layout.case.name}/{seed}"] = report
        for mode, result in report.items():
            totals[f"fee-{fee}/{mode}"].update(result)
    return {"length": length, "layouts": [layout.case.name for layout in layouts], "seeds": seeds,
            "fees": fees, "summary": totals, "rows": rows}


def evaluate(layouts, notes, *, length, seeds, fees, include_policies, limit_windows=False):
    totals, rows = defaultdict(Counter), {}
    windows = {} if not limit_windows else {
        "early": frozenset(t for t in range(3 * length) if t % length < 4),
        "late": frozenset(t for t in range(3 * length) if t % length >= length - 4),
    }
    for layout in layouts:
        listings, evidence, reference, _ = suite(layout, ())
        ranking = forecasts(listings, evidence)

        @cache
        def charge(tag, wallet, action):
            outcome, cost = evidence.charge(listings[tag][2], wallet, action)
            return outcome.settled, cost

        for seed, fee in product(seeds, fees):
            observed = (compare((layout,), notes, length=length, fee=fee, seed=seed, modes=POLICIES)["summary"]
                        if include_policies else {})
            for profile, rules in REGIMES.items():
                tape = tuple(releases_for(layout, evidence, listings, reference, rules, seed, length))
                oracle = {mode: optimum(tape, rules, ranking, charge, fee, mode) for mode in COUNTERFACTUALS}
                nets = [oracle[mode]["net"] for mode in COUNTERFACTUALS]
                if nets != sorted(nets):
                    raise ValueError("Hindsight bounds violate nesting of admissible actions")
                timed = {}
                for window, turns in windows.items():
                    limited = {mode: optimum(tape, rules, ranking, charge, fee, mode, purchase_turns=turns)
                               for mode in ("shared", "separate")}
                    if not oracle["no-audit"]["net"] <= limited["shared"]["net"] <= limited["separate"]["net"]:
                        raise ValueError("A funding window violated the ordering of hindsight bounds")
                    if any(result["net"] > oracle[mode]["net"] for mode, result in limited.items()):
                        raise ValueError("A restricted buying window beat the unrestricted one")
                    timed.update({f"{mode}-{window}": result for mode, result in limited.items()})
                causal = {mode: observed[f"{profile}/{mode}"] for mode in POLICIES} if include_policies else {}
                for mode, outcome in causal.items():
                    bound = oracle["no-audit" if mode == "forecast-passive" else "shared"]["net"]
                    if outcome["net"] > bound or outcome["prefix_breach"]:
                        raise ValueError("The paired policy exceeded its hindsight bound or breached coverage")
                key = f"fee-{fee}/{profile}"
                detail = {"hindsight": oracle, "online": causal}
                if limit_windows:
                    detail["windows"] = timed
                rows[f"{key}/{layout.case.name}/{seed}"] = detail
                for mode, result in (oracle | timed | causal).items():
                    totals[f"{key}/{mode}"].update({k: result[k] for k in ("net", "settled", "audited", "audit_fees")})
    return {"length": length, "layouts": [layout.case.name for layout in layouts], "seeds": seeds,
            "fees": fees, "summary": totals, "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--smoke", action="store_true")
    modes.add_argument("--windows", action="store_true")
    modes.add_argument("--native", action="store_true")
    modes.add_argument("--online-windows", action="store_true")
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    sample = panel_cases()
    if args.native:
        result, destination = native(sample[0]), NATIVE
    elif args.online_windows:
        result, destination = online_windows(sample), ONLINE
    else:
        notes = billing.load(HOLDOUT_OUT)["cards"]
        result = evaluate(sample[:1] if args.smoke else sample, notes, length=12 if args.smoke else 18,
                          seeds=(0,) if args.smoke else (0, 1), fees=(1,) if args.smoke else (1, 2),
                          include_policies=not args.windows, limit_windows=args.windows)
        destination = WINDOWS if args.windows else OUT
    if not args.smoke:
        save_or_check(destination, result, args.record)
    print(encode(result["summary"]))
