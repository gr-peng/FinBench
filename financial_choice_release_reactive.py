"""Keep separate settlement ledgers when supplier revisions depend on prior actions."""

import argparse
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

from financial_choice_client import Wire
from financial_choice_release_coverage import CoverageLedger, suite
from financial_choice_release_frontier import encode, filing_layouts
from financial_choice_release_option_native import layouts
from financial_choice_release_partial import PAIRS, TARGET, PartialLedger, relation
from financial_choice_release_policy_learning import ABSTAIN, BUY, WINDOW, Wallet, execute, take, tape
from financial_choice_release_signal_native import menus
from financial_choice_route_transfer import save_or_check
from financial_choice_rpc_experiment import ROOT
from financial_choice_supplier import DIALECTS, provision

OUT = ROOT / "financial_choice_release_reactive.json"
NATIVE = ROOT / "financial_choice_release_reactive_native.json"
FILINGS = ROOT / "financial_choice_release_reactive_filings.json"
CENSORED = ROOT / "financial_choice_release_reactive_censored.json"
NATIVE_CENSORED = ROOT / "financial_choice_release_reactive_censored_native.json"
WITNESS = ROOT / "financial_choice_release_reactive_witness.json"
MODES = ("reference", "local-shadow", "same-footprint", "recouple")


def footprint(action):
    """The publisher reacts to a paid read, never to a particular reservation."""
    return action == BUY


def publication(tag, history, responsive):
    if responsive:
        return "unlisted-reissued" if any(history) else "unlisted-withdrawn"
    return tag


class Coupled:
    """Book worst-case credit for all rounds lost until matched footprints restore state."""

    def __init__(self, memory, *, paired_only=False):
        if type(memory) is not int or memory < 1:
            raise ValueError("A supplier needs a known positive memory horizon")
        self.memory = memory
        self.paired_only = paired_only
        self.guard = PartialLedger()
        self.tail = deque([True] * memory, maxlen=memory)

    def select(self, ranking, baseline, wallet):
        aligned = all(self.tail)
        if not aligned:
            choice, pairs, reserve = baseline, PAIRS, 0
        else:
            choice, pairs, reserve = baseline, relation(baseline, baseline, wallet), 0
            for action in ranking:
                transitions_match = footprint(action) == footprint(baseline)
                if self.paired_only and not transitions_match:
                    continue
                required = 0 if transitions_match else self.memory * self.guard.p
                possibilities = relation(action, baseline, wallet)
                if self.guard.credit + self.guard.floor(possibilities) >= required:
                    choice, pairs, reserve = action, possibilities, required
                    break
        self.guard.book(pairs, reserve=reserve)
        self.tail.append(footprint(choice) == footprint(baseline))
        return choice


class Controller:
    def __init__(self, mode, memory, announced, evidence):
        self.mode = mode
        self.announced = announced
        self.evidence = evidence
        self.history = deque(maxlen=WINDOW)
        self.pending = deque()
        self.guard = (CoverageLedger(TARGET) if mode == "local-shadow" else
                      Coupled(memory, paired_only=mode == "same-footprint"))
        self.market_state = deque([False] * memory, maxlen=memory)

    @property
    def credit(self):
        return self.guard.credit if self.mode == "local-shadow" else self.guard.guard.credit

    def choose(self, turn, wallet, baseline):
        prior = Counter(self.history or self.announced)
        values = {a: sum(n * self.evidence.prediction(terms, wallet, a)[0] for terms, n in prior.items())
                  for a in range(ABSTAIN + 1)}
        ranking = tuple(sorted(values, key=lambda a: (values[a], -a), reverse=True))
        if self.mode == "local-shadow":
            action = self.guard.admit(turn, ranking[0], baseline, wallet)
        else:
            action = self.guard.select(ranking, baseline, wallet)
        return action, ranking[0]

    def observe(self, turn, action, terms, actual_success, local_shadow, independent_shadow, *, delay, censor=False):
        self.market_state.append(footprint(action))
        shadow = local_shadow if self.mode == "local-shadow" else independent_shadow
        if censor and self.mode != "local-shadow":
            self.guard.guard.observe(turn, own=bool(actual_success))
        self.pending.append((turn, terms, bool(actual_success), None if shadow is None else bool(shadow)))
        if len(self.pending) > delay:
            idx, confirmed_terms, own, reference = self.pending.popleft()
            self.history.append(confirmed_terms)
            if self.mode == "local-shadow":
                self.guard.reconcile(idx, own, reference)
            else:
                self.guard.guard.observe(idx, own=own, baseline=reference)


def enact(wire, layout, evidence, label, turn, offer, wallet, action):
    decision, charge = evidence.charge(offer[2], wallet, action)
    if wire is None:
        return decision, charge, offer[2]
    signed = []
    observed, _, _, success, fee = execute(wire, layout, label, turn, offer, wallet, action,
                                            on_publication=lambda catalogue, *_: signed.append(catalogue))
    if (observed, success, fee) != (decision, decision.settled, charge):
        raise ValueError("The signed trajectory diverged from its audited physical payoff")
    return observed, fee, signed[0]


def replay(cases, *, memory, response, seed, length, wire=None, delay=4, censor=False):
    totals, rows = defaultdict(Counter), {}
    for layout in cases:
        releases, evidence, reference, _ = suite(layout, ())
        _, announced = menus(layout, full=False)
        agents = {mode: Controller(mode, memory, announced, evidence) for mode in MODES if mode != "reference"}
        state = deque([False] * memory, maxlen=memory)
        draw = Random(f"publisher-response:{layout.case.name}:{seed}")
        relay = Random(f"shadow-disclosure:{layout.case.name}:{seed}")
        prefixes, reference_count, local_count = Counter(), 0, Counter()
        for turn, (_, wallet, tag) in enumerate(tape(layout, "meaning_shift", seed, length)):
            baseline = reference.decide("announced", wallet)
            responsive = draw.random() < response
            ref_tag = publication(tag, state, responsive)
            shadow, shadow_fee, _ = enact(wire, layout, evidence, "reference", turn, releases[ref_tag], wallet, baseline)
            visible = not censor or relay.random() >= (0.8 if shadow.settled else 0.25)
            totals["reference"].update(cases=1, settled=shadow.settled, fees=shadow_fee,
                                       net=wallet.value * shadow.settled - shadow_fee)
            reference_count += shadow.settled
            for mode, controller in agents.items():
                if mode != "local-shadow" and all(controller.guard.tail) != (controller.market_state == state):
                    raise ValueError("The claimed supplier coupling did not match both histories")
                label = publication(tag, controller.market_state, responsive)
                chosen, proposed = controller.choose(turn, wallet, baseline)
                actual, fee, terms = enact(wire, layout, evidence, mode, turn, releases[label], wallet, chosen)
                local = take(evidence.signature(terms), wallet, baseline).settled
                controller.observe(turn, chosen, terms, actual.settled, local, shadow.settled if visible else None,
                                   delay=delay, censor=censor)
                prefixes[mode] += actual.settled
                local_count[mode] += local
                margin = TARGET.denominator * prefixes[mode] - TARGET.numerator * reference_count
                matched_margin = TARGET.denominator * prefixes[mode] - TARGET.numerator * local_count[mode]
                supported_margin = matched_margin if mode == "local-shadow" else margin
                if not 0 <= controller.credit <= supported_margin:
                    raise ValueError("A coverage certificate overstated its authorized reference")
                totals[mode].update(cases=1, settled=actual.settled, fees=fee, net=wallet.value * actual.settled - fee,
                                    local_baseline=local, trajectory_baseline=shadow.settled, different_release=label != ref_tag,
                                    blocked=chosen != proposed, local_breach=matched_margin < 0, trajectory_breach=margin < 0,
                                    hidden_trajectory_breach=margin < 0 and matched_margin >= 0)
                if censor:
                    totals[mode].update(shadow_withheld=not visible)
                if wire is not None:
                    rows[f"{layout.case.name}/{turn}/{mode}"] = (label, ref_tag, chosen, baseline, actual.settled,
                                                                   local, shadow.settled, fee, controller.credit, margin)
            state.append(footprint(baseline))
    return {"summary": totals, "rows": rows}


def offline(cases, *, censor=False):
    summary = {}
    for memory, response in product((1, 2), ((0.35, 0.7) if censor else (0.0, 0.35, 0.7))):
        totals = defaultdict(Counter)
        for seed in range(2):
            for mode, score in replay(cases, memory=memory, response=response, seed=seed, length=30, censor=censor)["summary"].items():
                totals[mode].update(score)
        summary[f"memory-{memory}/response-{response}"] = totals
    return {"layouts": len(cases), "seeds": 2, "summary": summary}


def signed_replay(root, dialect, cases, *, censor):
    public = provision(root)
    with Wire(root, f"reactive-{dialect}", dialect, public, response_timeout=60) as wire:
        return replay(cases, memory=2, response=0.7, seed=0, length=18, wire=wire, censor=censor)


def native(cases, *, censor=False):
    selected = {}
    for layout in cases:
        selected.setdefault(layout.case.group, layout)
    with TemporaryDirectory(prefix="signed-reactive-coverage-") as scratch, ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(signed_replay, Path(scratch) / dialect, dialect, tuple(selected.values()), censor=censor)
                   for dialect in DIALECTS]
        first, second = (f.result() for f in futures)
    if first != second:
        raise ValueError("The policy-dependent trajectory changed between signed dialects")
    return {"cases": tuple(layout.case.name for layout in selected.values()), "memory": 2, "response": 0.7, **first}


def signed_witness(root, dialect, layout):
    """Both lanes must have two consecutive paid replies for the replacement menu."""
    public = provision(root)
    terms, evidence, _, _ = suite(layout, ())
    rows = {}
    wallet = Wallet(3, 1)
    always = BUY
    with Wire(root, f"reactive-witness-{dialect}", dialect, public, response_timeout=60) as wire:
        for declared in (1, 2):
            policy = Coupled(declared)
            history = deque((True, True), maxlen=2)
            divergence_at = (declared + 1) * TARGET.numerator
            margin = 0
            refused = False
            trace = []
            for turn in range(divergence_at + 4):
                if turn == divergence_at and policy.guard.credit != divergence_at:
                    raise ValueError("The witness did not get the intended initial coverage credit")
                ranking = (ABSTAIN, always) if turn == divergence_at else (always,)
                action = policy.select(ranking, always, wallet)
                label = "unlisted-reissued" if all(history) else "unlisted-withdrawn"
                reference, _, _ = enact(wire, layout, evidence, f"witness-{declared}-ref", turn, terms["unlisted-reissued"], wallet, always)
                chosen, fee, _ = enact(wire, layout, evidence, f"witness-{declared}-own", turn, terms[label], wallet, action)
                history.append(footprint(action))
                margin += TARGET.denominator * int(chosen.settled) - TARGET.numerator * int(reference.settled)
                try:
                    policy.guard.observe(turn, own=bool(chosen.settled), baseline=bool(reference.settled))
                except ValueError as error:
                    if declared == 2 or "contradicts" not in str(error):
                        raise
                    refused = True
                trace.append((turn, action, label, int(chosen.settled), int(reference.settled), margin, fee, refused))
                if refused:
                    break
            if (declared == 1 and (not refused or margin >= 0)) or (declared == 2 and (refused or min(row[5] for row in trace) != 0)):
                raise ValueError("The declared memory did not induce the expected tight signed boundary")
            rows[str(declared)] = {"first_deviation": divergence_at, "trace": trace}
    return rows


def witness(cases):
    layout = cases[0]
    with TemporaryDirectory(prefix="signed-reactive-witness-") as scratch, ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(signed_witness, Path(scratch) / dialect, dialect, layout) for dialect in DIALECTS]
        first, second = (job.result() for job in jobs)
    if first != second:
        raise ValueError("The signed memory witness differed between dialects")
    return {"case": layout.case.name, "true_memory": 2, "summary": first}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--native", action="store_true")
    modes.add_argument("--filings", action="store_true")
    modes.add_argument("--censored", action="store_true")
    modes.add_argument("--native-censored", action="store_true")
    modes.add_argument("--witness", action="store_true")
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    cases = tuple(filing_layouts()) if args.filings else tuple(layouts())
    if args.witness:
        report, destination = witness(cases), WITNESS
    elif args.native or args.native_censored:
        report, destination = native(cases, censor=args.native_censored), NATIVE_CENSORED if args.native_censored else NATIVE
    else:
        report, destination = offline(cases, censor=args.censored), FILINGS if args.filings else CENSORED if args.censored else OUT
    if args.filings:
        report["provenance"] = {layout.case.name: layout.case.bundle.provenance for layout in cases}
    save_or_check(destination, report, args.record)
    print(encode(report["summary"]))
