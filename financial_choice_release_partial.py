"""Protect settlement coverage when only part of each paired result arrives."""

import argparse
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from itertools import product
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from financial_choice_client import Wire
from financial_choice_release_coverage import CoverageLedger, EvidenceCost, Strategy, credit_floor
from financial_choice_release_frontier import encode, filing_layouts
from financial_choice_release_option_native import layouts
from financial_choice_release_policy_learning import ABSTAIN, Learner, execute, take, tape
from financial_choice_release_signal_native import menus
from financial_choice_release_availability import expanded_variants
from financial_choice_route_transfer import save_or_check
from financial_choice_rpc_experiment import ROOT
from financial_choice_supplier import DIALECTS, provision
from finch_release_revalidation import commitment, encoding

OUT = ROOT / "financial_choice_release_partial.json"
NATIVE = ROOT / "financial_choice_release_partial_native.json"
FILINGS = ROOT / "financial_choice_release_partial_filings.json"
PAIRS = frozenset(product((False, True), repeat=2))
EQUAL = frozenset((s, b) for s, b in PAIRS if s == b)
DOMINATES = frozenset((s, b) for s, b in PAIRS if s >= b)
TARGET = Fraction(9, 10)
MODES = ("baseline", "paired-only", "own", "baseline-upper", "zero-after-timeout")
RECEIPT = "release-coverage-partial/v1"


def relation(action, baseline, wallet):
    if action == baseline:
        return EQUAL
    return DOMINATES if credit_floor(action, baseline, wallet, 1) == 0 else PAIRS


class PartialLedger:
    """Sum the worst margin compatible with trusted evidence for every round."""

    def __init__(self, target=TARGET):
        self.p, self.q = target.numerator, target.denominator
        self.rows = []
        self.credit = 0

    def floor(self, pairs):
        return min(self.q * s - self.p * b for s, b in pairs)

    def book(self, pairs, *, reserve=0):
        if not pairs or not pairs <= PAIRS:
            raise ValueError("Invalid settlement possibilities")
        lower = self.floor(pairs)
        if self.credit + lower < reserve:
            raise ValueError("Insufficient certified coverage for this decision")
        self.rows.append(pairs)
        self.credit += lower

    def admit(self, action, baseline, wallet):
        pairs = relation(action, baseline, wallet)
        if self.credit + self.floor(pairs) < 0:
            action, pairs = baseline, EQUAL
        self.book(pairs)
        return action

    def observe(self, turn, *, own=None, baseline=None, upper=None):
        if type(turn) is not int or not 0 <= turn < len(self.rows):
            raise ValueError("Unknown coverage round")
        if any(bit is not None and type(bit) is not bool for bit in (own, baseline, upper)):
            raise ValueError("Invalid coverage evidence")
        previous = self.rows[turn]
        narrower = frozenset((s, b) for s, b in previous if (own is None or s == own)
                             and (baseline is None or b == baseline) and (upper is None or b <= upper))
        if not narrower:
            raise ValueError("Authenticated feedback contradicts earlier settlement evidence")
        self.credit += self.floor(narrower) - self.floor(previous)
        self.rows[turn] = narrower


def receive(public, envelope, scope, turn, wallet, action, baseline):
    if not isinstance(envelope, dict) or envelope.keys() != {"body", "signature"}:
        raise ValueError("Malformed coverage evidence")
    body = envelope["body"]
    try:
        public.verify(bytes.fromhex(envelope["signature"]), encoding(body))
    except (InvalidSignature, ValueError, TypeError) as error:
        raise ValueError("Coverage evidence was not issued by the trusted referee") from error
    binding = commitment((scope, turn, wallet.cash, wallet.fee, wallet.value, action, baseline))
    if (not isinstance(body, (tuple, list)) or len(body) != 4 or tuple(body[:2]) != (RECEIPT, binding)
            or body[2] not in ("own", "baseline", "upper") or type(body[3]) is not bool):
        raise ValueError("Coverage evidence belongs to a different signed decision")
    return {body[2]: body[3]}


def receipt(key, scope, turn, wallet, action, baseline, label, bit):
    binding = commitment((scope, turn, wallet.cash, wallet.fee, wallet.value, action, baseline))
    body = RECEIPT, binding, label, bool(bit)
    return {"body": body, "signature": key.sign(encoding(body)).hex()}


class Censored:
    def __init__(self, mode, layout, announced, evidence, reference, public, stream):
        self.mode = mode
        self.planner = Strategy("net-abstain", announced, evidence, reference)
        self.guard = CoverageLedger(TARGET) if mode == "zero-after-timeout" else PartialLedger()
        self.pending = deque()
        self.scope = (stream, commitment(layout.snapshot.quote.body), layout.case.name, mode)
        self.public = public

    def choose(self, turn, wallet, baseline):
        if self.mode == "baseline":
            return self.guard.admit(baseline, baseline, wallet)
        desired, _ = self.planner.choose(turn, wallet, baseline)
        if self.mode == "zero-after-timeout":
            return self.guard.admit(turn, desired, baseline, wallet)
        return self.guard.admit(desired, baseline, wallet)

    def feedback(self, turn, wallet, action, baseline, terms, own, paired, upper):
        def verify(envelope, label):
            if envelope is None:
                return {}
            evidence = (dict((envelope,)) if self.public is None else
                        receive(self.public, envelope, self.scope, turn, wallet, action, baseline))
            if evidence.keys() != {label}:
                raise ValueError("A coverage claim arrived in the wrong receipt channel")
            return evidence

        actual, reference = verify(own, "own"), verify(paired, "baseline")
        if self.mode in ("own", "baseline-upper"):
            self.guard.observe(turn, **actual)
        if self.mode == "baseline-upper" and upper is not None:
            self.guard.observe(turn, **verify(upper, "upper"))
        self.pending.append((turn, terms, actual, reference))
        if len(self.pending) > 4:
            idx, terms, own_evidence, shadow_evidence = self.pending.popleft()
            if terms is not None:
                self.planner.history.append(terms)
            if self.mode == "zero-after-timeout":
                self.guard.reconcile(idx, own_evidence["own"], shadow_evidence.get("baseline", False))
            elif terms is not None:
                self.guard.observe(idx, **own_evidence, **shadow_evidence)


def replay(cases, *, censor, seed, length, wire=None, key=None):
    totals, rows = defaultdict(Counter), {}
    for layout in cases:
        _, announced = menus(layout, full=False)
        releases = {tag: (tag, branch, actual) for tag, branch, actual, _ in expanded_variants(layout, announced)}
        evidence = EvidenceCost(layout)
        reference = Learner(tuple(evidence.signature(terms) for terms in announced))
        public = key.public_key() if key is not None else None
        stream = (censor, seed, length)
        agents = {mode: Censored(mode, layout, announced, evidence, reference, public, stream) for mode in MODES}
        running = Counter()
        reference_count = 0
        disclosure = Random(f"relay:{layout.case.name}:{seed}")
        for turn, (_, wallet, tag) in enumerate(tape(layout, "meaning_shift", seed, length)):
            products = releases[tag][2]
            shadow = reference.decide("announced", wallet)
            shadow_success = take(evidence.signature(products), wallet, shadow).settled
            reference_count += shadow_success
            cutoff = 0.65 if censor == "random" else 0.87 if shadow_success else 0.28
            paired = disclosure.random() >= cutoff
            for mode, agent in agents.items():
                chosen = agent.choose(turn, wallet, shadow)
                outcome, charge = evidence.charge(products, wallet, chosen)
                settled = bool(outcome.settled)
                if wire is not None:
                    authenticated = []
                    signed, _, _, result, fee = execute(wire, layout, mode, turn, releases[tag], wallet, chosen,
                                                         on_publication=lambda offer, *_: authenticated.append(offer))
                    products = authenticated[0]
                    if (signed, result, fee) != (outcome, settled, charge):
                        raise ValueError("Censored replay disagreed with the executed decision")
                def make(label, bit):
                    return ((label, bit) if key is None else receipt(key, agent.scope, turn, wallet, chosen, shadow, label, bit))

                veto = mode == "baseline-upper" and not paired and not shadow_success
                agent.feedback(turn, wallet, chosen, shadow, products if paired else None, make("own", settled),
                               make("baseline", shadow_success) if paired else None, make("upper", False) if veto else None)
                running[mode] += settled
                margin = TARGET.denominator * running[mode] - TARGET.numerator * reference_count
                if mode != "zero-after-timeout" and not 0 <= agent.guard.credit <= margin:
                    raise ValueError("A coverage certificate overstated the matched settlement margin")
                totals[mode].update(cases=1, baseline=shadow_success, settled=settled, fees=charge, censored=not paired,
                                    vetoes=veto, prefix_breaches=margin < 0, false_credit=agent.guard.credit > margin,
                                    abstained=chosen == ABSTAIN, net=wallet.value * settled - charge)
                if wire is not None:
                    rows[f"{layout.case.name}/{turn}/{mode}"] = (chosen, shadow, settled, shadow_success, charge,
                                                                   paired, veto, agent.guard.credit, margin)
    return {"summary": totals, "rows": rows}


def offline(cases):
    summary = {}
    for censor in ("random", "selective"):
        total = defaultdict(Counter)
        for seed in range(3):
            for mode, score in replay(cases, censor=censor, seed=seed, length=36)["summary"].items():
                total[mode].update(score)
        summary[censor] = total
    return {"layouts": len(cases), "seeds": 3, "summary": summary}


def signed_replay(root, dialect, cases):
    public = provision(root)
    referee = Ed25519PrivateKey.generate()
    with Wire(root, f"partial-{dialect}", dialect, public, response_timeout=60) as wire:
        return replay(cases, censor="selective", seed=0, length=18, wire=wire, key=referee)


def native(cases):
    selected = {}
    for layout in cases:
        selected.setdefault(layout.case.group, layout)
    with TemporaryDirectory(prefix="signed-censored-coverage-") as scratch, ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(signed_replay, Path(scratch) / dialect, dialect, tuple(selected.values()))
                   for dialect in DIALECTS]
        first, second = (f.result() for f in futures)
    if first != second:
        raise ValueError("Censored coverage changed when the signed tool dialect changed")
    return {"cases": tuple(layout.case.name for layout in selected.values()), **first}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--native", action="store_true")
    modes.add_argument("--filings", action="store_true")
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    cases = tuple(filing_layouts()) if args.filings else tuple(layouts())
    if args.native:
        report, destination = native(cases), NATIVE
    else:
        report, destination = offline(cases), FILINGS if args.filings else OUT
    if args.filings:
        report["provenance"] = {layout.case.name: layout.case.bundle.provenance for layout in cases}
    save_or_check(destination, report, args.record)
    print(encode(report["summary"]))
