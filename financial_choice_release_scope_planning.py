"""Test how a certificate's remaining lifetime changes paid acquisition."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory

from financial_choice_client import Wire
from financial_choice_release_belief import (
    FAMILY, REGIMES, TARGET, Learner, action_relations, replay,
)
from financial_choice_release_frontier import encode, filing_layouts
from financial_choice_release_policy_learning import ABSTAIN
from financial_choice_release_prior_execution import FAMILY as EXPANDED, REGIMES as REVISIONS
from financial_choice_release_reactive import footprint
from financial_choice_release_value import Forecast, ValueLearner, certificate_depth
from financial_choice_route_transfer import save_or_check
from financial_choice_rpc_experiment import ROOT
from financial_choice_supplier import DIALECTS, provision

OUT = ROOT / "financial_choice_release_scope_planning.json"
WIDE = ROOT / "financial_choice_release_scope_planning_expanded.json"
OPPORTUNITY = ROOT / "financial_choice_release_scope_planning_opportunity.json"
NATIVE = ROOT / "financial_choice_release_scope_planning_native.json"
WIDE_NATIVE = ROOT / "financial_choice_release_scope_planning_expanded_native.json"
HORIZONS = (6, 12, 18)
LAYOUTS = (0, 1, 12, 13, 24, 25)


class ScopeLearner(ValueLearner):
    def __init__(self, *args, trace, **kwargs):
        super().__init__(*args, **kwargs)
        self.trace = trace

    def choose_calibration(self, stream, turn, baseline, wallet, audit_fee, read):
        before, credit = self.hypotheses, self.guard.credit
        action, debit = super().choose_calibration(stream, turn, baseline, wallet, audit_fee, read)
        if debit:
            def choices(belief, cost):
                return {candidate for candidate, pairs in action_relations(
                    belief, self.ranking, self.own, self.reference, baseline, wallet, cost,
                ) if credit + self.guard.floor(pairs) >= 0}

            available = choices(before, 0)
            informed = choices(self.hypotheses, 0)
            paid = choices(self.hypotheses, debit)
            self.trace.append({
                "mode": self.mode, "turn": turn, "epoch": self.epoch, "remaining": self.end - turn,
                "cash": wallet.cash, "coverage_credit": credit, "receipt": self.audits, "debit": debit,
                "new_without_debit": sorted(informed - available), "new_after_debit": sorted(paid - available),
                "execution_options_lost": sorted((informed - paid) - {ABSTAIN}),
                "selected": action, "used_new_action": action in paid - available,
                "different_footprint": footprint(action) != footprint(baseline),
            })
        return action, debit


@cache
def fixed_histories(expanded):
    family = "all-lengths" if expanded else "original"
    return tuple(certificate_depth()["summary"][family]["shortest_fixed_probe_sets"][0])


def compare(layouts, *, seed, length, expanded, fee=1, wire=None):
    family, profiles = (EXPANDED, REVISIONS) if expanded else (FAMILY, REGIMES)
    audits = 3 if expanded else 2
    histories = fixed_histories(expanded)
    trace, combined = {}, {}
    for case in layouts:
        for profile in profiles:
            actions = []

            def make_agents(evidence, announced, ranking, releases, reference):
                forecasts = {h: Forecast(evidence, announced, ranking, releases, reference, fee,
                                         horizon=h, histories=histories) for h in HORIZONS}
                return {
                    "known": Learner("known", evidence, announced, ranking),
                    "calibration-decision": Learner("calibration-decision", evidence, announced, ranking),
                    "forecast-passive": ValueLearner("forecast-passive", evidence, announced, ranking, forecasts[6]),
                    **{f"scope-{h}": ScopeLearner(f"scope-{h}", evidence, announced, ranking, forecast,
                                                  probe_limit=audits, trace=actions)
                       for h, forecast in forecasts.items()},
                }

            result = replay((case,), profiles=(profile,), seed=seed, length=length, audit_fee=fee, public_rate=0.0,
                            wire=wire, make_agents=make_agents, family=family, regimes=profiles, by_epoch=True)
            combined[f"{case.case.name}/{profile}"] = result
            trace[f"{case.case.name}/{profile}"] = actions
    return {"rows": combined, "trace": trace, "menu": histories}


def offline(cases, *, expanded, seeds, length):
    paired, trace, totals = {}, {}, defaultdict(Counter)
    for seed in seeds:
        for case in cases:
            review = compare((case,), seed=seed, length=length, expanded=expanded)
            for key, modes in review["rows"].items():
                paired[f"{seed}/{key}"] = modes
                for arm, row in modes.items():
                    totals[arm].update(row)
            trace.update({f"{seed}/{key}": events for key, events in review["trace"].items()})
    return {"length": length, "cases": [case.case.name for case in cases], "seeds": seeds,
            "menu": fixed_histories(expanded), "summary": totals, "paired": paired, "trace": trace}


def opportunity_cases(cases):
    """Find layouts where acquisition helped on a seed excluded from evaluation."""
    def make_agents(evidence, announced, ranking, _releases, _reference):
        return {mode: Learner(mode, evidence, announced, ranking) for mode in ("passive", "calibration-decision")}

    ranked = []
    for case in cases:
        result = replay((case,), profiles=("stable-shape",), seed=0, length=36, public_rate=0.0, make_agents=make_agents)
        gain = result["stable-shape/calibration-decision"]["net"] - result["stable-shape/passive"]["net"]
        ranked.append((gain, case.case.name, case))
    top = sorted(ranked, key=lambda row: (-row[0], row[1]))[:len(LAYOUTS)]
    return tuple(case for _, _, case in top), {name: gain for gain, name, _ in ranked}


def native(cases, *, expanded):
    def signed(root, dialect):
        public = provision(root)
        with Wire(root, f"release-scope-{dialect}", dialect, public, response_timeout=60) as wire:
            return compare(cases, seed=0, length=18, expanded=expanded, wire=wire)

    with TemporaryDirectory(prefix="release-scope-") as scratch, ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(signed, Path(scratch) / dialect, dialect) for dialect in DIALECTS]
        first, second = (job.result() for job in jobs)
    if first != second or first != compare(cases, seed=0, length=18, expanded=expanded):
        raise ValueError("Signed receipts or settlement records disagreed with independent replay")
    return first


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--expanded", action="store_true")
    parser.add_argument("--native", action="store_true")
    parser.add_argument("--opportunity", action="store_true")
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    filings = tuple(filing_layouts())
    cases = tuple(filings[index] for index in LAYOUTS)
    if args.opportunity:
        if args.native or args.expanded or args.smoke:
            parser.error("--opportunity is a separate held-out-seed panel for the original model family")
        selected, diagnostics = opportunity_cases(filings)
        result = offline(selected, expanded=False, seeds=(1, 2), length=36)
        result["selection_seed"] = 0
        result["selection_net_gain"] = diagnostics
        artifact = OPPORTUNITY
        summary = {mode: row for mode, row in result["summary"].items() if "/epoch-" not in mode}
    elif args.native:
        result = native(cases[:1], expanded=args.expanded)
        artifact = WIDE_NATIVE if args.expanded else NATIVE
        summary = result["rows"]
    else:
        result = offline(cases[:1] if args.smoke else cases, expanded=args.expanded,
                         seeds=(0,) if args.smoke else (0, 1), length=36)
        artifact = WIDE if args.expanded else OUT
        summary = {mode: row for mode, row in result["summary"].items() if "/epoch-" not in mode}
    if not args.smoke:
        save_or_check(artifact, result, args.record)
    print(encode(summary))
