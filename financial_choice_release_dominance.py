"""Admit action changes that preserve paired future settlement feasibility."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

from financial_choice_client import Wire
from financial_choice_release_coverage import suite
from financial_choice_release_frontier import encode, filing_layouts
from financial_choice_release_leases import (
    HORIZONS, Planner, TARGET, comparable, offered_release, paid_case, release_stream,
)
from financial_choice_release_option_native import layouts
from financial_choice_release_policy_learning import ABSTAIN
from financial_choice_release_reactive import footprint
from financial_choice_release_signal_native import menus
from financial_choice_route_transfer import save_or_check
from financial_choice_rpc_experiment import ROOT
from financial_choice_supplier import DIALECTS, provision

OUT = ROOT / "financial_choice_release_dominance.json"
FILINGS = ROOT / "financial_choice_release_dominance_filings.json"
NATIVE = ROOT / "financial_choice_release_dominance_native.json"


def greatest_simulation(states, follow, dominates):
    """Find the largest feasibility order preserved by every shared action."""
    relation = {(own, baseline) for own, baseline in product(states, repeat=2) if dominates(own, baseline)}
    while True:
        retained = {(a, b) for a, b in relation
                    if all((follow(a, read), follow(b, read)) in relation for read in (False, True))}
        if retained == relation:
            return frozenset(retained)
        relation = retained


def feasibility_model(horizon, favors_quiet, releases, evidence):
    """Compile a declared publisher transition into a settlement simulation relation."""
    limit = (1 << horizon) - 1
    labels = {
        state: offered_release("ignored", (state,), True, favors_quiet)
        for state in range(limit + 1)
    }
    signatures = {label: evidence.signature(releases[label][2]) for label in set(labels.values())}

    def advance(state, read):
        return ((state << 1) | read) & limit

    def dominates(own, baseline):
        a, b = (signatures[labels[state]] for state in (own, baseline))
        return all(x <= y for x, y in zip(a, b, strict=True))

    return advance, greatest_simulation(range(limit + 1), advance, dominates)


def choose_ordered(planner, model, wallet, baseline, current, reference):
    advance, order = model
    if (current, reference) not in order:
        raise ValueError("The feasible settlement order no longer covers the paired history")
    next_reference = advance(reference, footprint(baseline))
    values = planner.values(wallet)
    admissible = []
    for action in range(ABSTAIN + 1):
        if (advance(current, footprint(action)), next_reference) not in order:
            continue
        pairs = comparable(action, baseline, wallet, 0)
        if current != reference:
            # The outcome through the baseline action in the agent's own catalogue
            # dominates the outcome of that action in the reference catalogue.
            pairs = frozenset((a, b) for a, s in pairs for b in (False, True) if b <= s)
        if planner.guard.credit + planner.guard.floor(pairs) >= 0:
            admissible.append((action, pairs))
    action, pairs = max(admissible, key=lambda row: (values[row[0]], -row[0]))
    planner.guard.book(pairs)
    return action


def evaluate(cases, length=36, seeds=2, wire=None):
    results = defaultdict(Counter)
    for layout in cases:
        releases, evidence, reference, _ = suite(layout, ())
        _, announced = menus(layout, full=False)
        for seed, quiet in product(range(seeds), (False, True)):
            stream = f"dominance-{seed}-{int(quiet)}"
            models = {h: feasibility_model(h, quiet, releases, evidence) for h in HORIZONS}
            agents = {mode: Planner(mode, evidence, announced) for mode in ("same-footprint", "free-lease", "ordered")}
            credit = Counter()
            for turn, epoch, wallet, tag, responsive in release_stream(layout, seed, length):
                horizon = HORIZONS[epoch]
                model = models[horizon]
                advance, _ = model
                if turn % length == 0:
                    histories, ref = dict.fromkeys(agents, 0), 0
                    for mode, planner in agents.items():
                        planner.reset_epoch(epoch, (epoch + 1) * length, horizon if mode == "free-lease" else None)
                baseline = reference.decide("announced", wallet)
                base_terms = releases[offered_release(tag, (ref,), responsive, quiet)][2]
                _, shadow, base_fee, _ = paid_case(wire, layout, evidence, f"{stream}-reference", turn, base_terms,
                                                   announced, wallet, {}, 0, lambda read: (baseline, 0))
                results[f"quiet-{int(quiet)}/reference"].update(rounds=1, settled=shadow, fees=base_fee,
                                                               net=wallet.value * shadow - base_fee)
                for mode, planner in agents.items():
                    current = histories[mode]
                    terms = releases[offered_release(tag, (current,), responsive, quiet)][2]
                    if mode == "ordered":
                        action = choose_ordered(planner, model, wallet, baseline, current, ref)
                    else:
                        action, _ = planner.choose("", turn, baseline, wallet, 0, None)
                    _, settled, fee, _ = paid_case(wire, layout, evidence, f"{stream}-{mode}", turn, terms, announced,
                                                    wallet, {}, 0, lambda read: (action, 0))
                    planner.observe(turn, terms, settled, shadow)
                    credit[mode] += TARGET.denominator * settled - TARGET.numerator * shadow
                    if not 0 <= planner.guard.credit <= credit[mode]:
                        raise ValueError("The settlement simulation overstated prefix coverage")
                    histories[mode] = advance(current, footprint(action))
                    results[f"quiet-{int(quiet)}/{mode}"].update(
                        rounds=1, settled=settled, fees=fee, net=wallet.value * settled - fee,
                        different=footprint(action) != footprint(baseline),
                        different_release=terms != base_terms, prefix_breach=credit[mode] < 0,
                    )
                ref = advance(ref, footprint(baseline))
    return {"layouts": len(cases), "seeds": seeds, "summary": results}


def signed_evaluate(root, dialect, cases):
    public = provision(root)
    with Wire(root, f"release-dominance-{dialect}", dialect, public, response_timeout=60) as wire:
        return evaluate(cases, length=30, seeds=1, wire=wire)


def native():
    cases = (next(layouts()), next(filing_layouts()))
    with TemporaryDirectory(prefix="signed-release-dominance-") as scratch, ThreadPoolExecutor(max_workers=2) as pool:
        trials = [pool.submit(signed_evaluate, Path(scratch) / dialect, dialect, cases) for dialect in DIALECTS]
        first, second = (trial.result() for trial in trials)
    if first != second or first != evaluate(cases, length=30, seeds=1):
        raise ValueError("The signed dominance replay changed the predicted outcome or cost")
    return {**first, "cases": [layout.case.name for layout in cases]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--filings", action="store_true")
    modes.add_argument("--native", action="store_true")
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    if args.native:
        report, dest = native(), NATIVE
    else:
        cases = tuple(filing_layouts()) if args.filings else tuple(layouts())
        report, dest = evaluate(cases), FILINGS if args.filings else OUT
    save_or_check(dest, report, args.record)
    print(encode(report["summary"]))
