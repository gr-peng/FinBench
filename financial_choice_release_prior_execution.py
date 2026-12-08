"""Paired clearing and pricing with forecast-only language-model priors."""

import argparse
from collections import Counter, OrderedDict, defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from math import lcm
from pathlib import Path
from tempfile import TemporaryDirectory

from financial_choice_client import Wire
from financial_choice_release_belief import Learner, Rule, replay, shifted, simulation, truth_table
from financial_choice_release_frontier import encode, filing_layouts
from financial_choice_release_option_native import layouts
from financial_choice_release_priors import (
    CODE, HOLDOUT_OUT as HOLDOUT_NOTES, HOLDOUT_STYLES, OUT as NOTE_REPORT, RULES, STYLES, masses,
)
from financial_choice_release_value import Forecast, ValueLearner, certificate_depth
from financial_choice_route_transfer import billing, save_or_check
from financial_choice_rpc_experiment import ROOT
from financial_choice_supplier import DIALECTS, provision

OUT = ROOT / "financial_choice_release_prior_execution_opaque.json"
NATIVE = ROOT / "financial_choice_release_prior_execution_opaque_native.json"
HOLDOUT = ROOT / "financial_choice_release_prior_execution_holdout.json"
HOLDOUT_NATIVE = ROOT / "financial_choice_release_prior_execution_holdout_native.json"
ABLATION = ROOT / "financial_choice_release_prior_execution_buy_ablation.json"
HOLDOUT_ABLATION = ROOT / "financial_choice_release_prior_execution_holdout_buy_ablation.json"
EFFECT_ABLATION = ROOT / "financial_choice_release_prior_execution_effect_ablation.json"
HOLDOUT_EFFECT = ROOT / "financial_choice_release_prior_execution_holdout_effect_ablation.json"
EFFECT_NATIVE = ROOT / "financial_choice_release_prior_execution_effect_native.json"
HOLDOUT_EFFECT_NATIVE = ROOT / "financial_choice_release_prior_execution_holdout_effect_native.json"
FAMILY = tuple(RULES.values())
REGIMES = {
    "ordinary": (Rule(1, "any", True), Rule(4, "all", True), Rule(2, "any", True)),
    "odd-three": (Rule(2, "any", True), Rule(3, "odd", True), Rule(2, "any", False)),
}
PREDECESSOR = Rule(4, "any", False)
MODES = ("forecast-passive", "uniform", "keyword", "pattern", "flash", "flash-tempered", "flash-stale")
BUY_ABLATION = ("forecast-passive", "uniform", "pattern", "pattern-no-buy", "flash", "flash-no-buy")
EFFECT_MODES = ("uniform", "flash", "flash-effects")


def briefing(profile, styles=STYLES):
    current = REGIMES[profile]
    previous = (PREDECESSOR, *current[:-1])
    return tuple((f"{CODE[truth_table(now)]}/{style}", f"{CODE[truth_table(old)]}/{style}")
                 for now, old, style in zip(current, previous, styles, strict=True))


def prior_weights(cards, mode, current, stale):
    mode = mode.removesuffix("-no-buy")
    if mode in ("uniform", "forecast-passive"):
        return None
    use = stale if mode == "flash-stale" else current
    if mode in ("keyword", "pattern"):
        weighted = cards[use]["masses"][mode]
    elif mode == "flash-tempered":
        weighted = masses(cards[use]["model_scores"], steady=3)
    else:
        weighted = cards[use]["masses"]["flash"]
    if set(weighted) != set(RULES):
        raise ValueError("The prior must supply a mass for every declared response class")
    by_rule = {rule: weighted[label] for label, rule in RULES.items()}
    return collapse_effects(by_rule) if mode == "flash-effects" else by_rule


@cache
def effect_signature(rule):
    closure = simulation(rule, (True, False))
    return tuple((shifted(history, not baseline), shifted(history, baseline)) in closure
                 for history in range(16) for baseline in (False, True))


def collapse_effects(weights):
    """Retain mass over possible action changes and flatten uncertain distinctions within a region."""
    classes = defaultdict(list)
    for rule in weights:
        classes[effect_signature(rule)].append(rule)
    denominator = lcm(*(len(members) for members in classes.values()))
    result = {}
    for members in classes.values():
        mass = sum(weights[rule] for rule in members)
        for rule in members:
            result[rule] = (denominator // len(members)) * mass
    return result


class ScopedValueLearner(ValueLearner):
    def __init__(self, mode, evidence, announced, ranking, economics):
        super().__init__(mode, evidence, announced, ranking, forecast=None, probe_limit=3)
        self.economics = economics

    @property
    def isolated_lookup(self):
        return super().isolated_lookup and not self.mode.endswith("-no-buy")

    def start(self, epoch, end, prior=FAMILY):
        super().start(epoch, end, prior)
        self.forecast = self.economics(epoch, self.mode)


def compare(cases, notes, *, length=18, seed=0, fee=1, wire=None, modes=MODES, styles=STYLES):
    menu = tuple(certificate_depth()["summary"]["all-lengths"]["shortest_fixed_probe_sets"][0])
    combined = {}
    briefings = {profile: briefing(profile, styles) for profile in REGIMES}
    for profile in REGIMES:
        briefed = briefings[profile]

        def make_agents(evidence, announced, ranking, releases, reference):
            bank = OrderedDict()

            def economics(epoch, mode):
                weights = prior_weights(notes, mode, *briefed[epoch])
                key = frozenset((weights or {}).items())
                forecast = bank.get(key)
                if forecast is None:
                    forecast = Forecast(evidence, announced, ranking, releases, reference, fee,
                                        weights=weights, histories=menu)
                    bank[key] = forecast
                bank.move_to_end(key)
                if len(bank) > 8:
                    bank.popitem(last=False)
                return forecast

            return {
                "known": Learner("known", evidence, announced, ranking),
                **{mode: ScopedValueLearner(mode, evidence, announced, ranking, economics) for mode in modes},
            }

        combined.update(replay(cases, profiles=(profile,), seed=seed, length=length, audit_fee=fee, public_rate=0.0,
                               wire=wire, make_agents=make_agents, family=FAMILY, regimes=REGIMES, by_epoch=True))
    return {"histories": menu, "briefings": briefings, "summary": combined}


def panel_cases():
    representatives = {}
    for provider in (layouts, filing_layouts):
        for case in provider():
            representatives.setdefault(case.case.group, case)
    return tuple(representatives.values())


def offline(notes, styles=STYLES, modes=MODES, *, paired=False):
    cases = panel_cases()
    summaries = {}
    paired_rows = {}
    menu, briefings = None, None
    for fee in (1, 2):
        total = defaultdict(Counter)
        for seed in range(2):
            groups = tuple((case.case.name, (case,)) for case in cases) if paired else (("pooled", cases),)
            for group, selected in groups:
                run = compare(selected, notes, seed=seed, fee=fee, modes=modes, styles=styles)
                menu, briefings = run["histories"], run["briefings"]
                for name, row in run["summary"].items():
                    total[name].update(row)
                if paired:
                    paired_rows[f"{fee}/{seed}/{group}"] = {k: row for k, row in run["summary"].items()
                                                              if "/epoch-" not in k}
        summaries[f"fee-{fee}"] = total
    result = {"cases": [case.case.name for case in cases], "seeds": 2, "histories": menu,
              "briefings": briefings, "summary": summaries}
    return {**result, "paired": paired_rows} if paired else result


def native(notes, styles=STYLES, *, effects=False):
    cases = next(layouts()), next(filing_layouts())
    modes = EFFECT_MODES if effects else ("forecast-passive", "uniform", "flash", "flash-stale")

    def signed(root, dialect):
        public = provision(root)
        with Wire(root, f"release-priors-{dialect}", dialect, public, response_timeout=60) as wire:
            return compare(cases, notes, length=12, wire=wire, modes=modes, styles=styles)

    with TemporaryDirectory(prefix="signed-release-priors-") as scratch, ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(signed, Path(scratch) / dialect, dialect) for dialect in DIALECTS]
        a, b = (job.result() for job in jobs)
    if a != b or a != compare(cases, notes, length=12, modes=modes, styles=styles):
        raise ValueError("The prior changed a signed settlement or evidence bill unexpectedly")
    return {"cases": [case.case.name for case in cases], **a}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--native", action="store_true")
    modes.add_argument("--buy-ablation", action="store_true")
    modes.add_argument("--effect-ablation", action="store_true")
    modes.add_argument("--native-effects", action="store_true")
    parser.add_argument("--heldout", action="store_true")
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    reports = billing.load(HOLDOUT_NOTES if args.heldout else NOTE_REPORT)
    styles = (*HOLDOUT_STYLES, HOLDOUT_STYLES[0]) if args.heldout else STYLES
    if args.native_effects:
        result = native(reports["cards"], styles, effects=True)
        path = HOLDOUT_EFFECT_NATIVE if args.heldout else EFFECT_NATIVE
        total = {k: row for k, row in result["summary"].items() if "/epoch-" not in k}
    elif args.native:
        result, path = native(reports["cards"], styles), HOLDOUT_NATIVE if args.heldout else NATIVE
        total = {k: row for k, row in result["summary"].items() if "/epoch-" not in k}
    elif args.buy_ablation:
        result = offline(reports["cards"], styles, BUY_ABLATION, paired=True)
        path = HOLDOUT_ABLATION if args.heldout else ABLATION
        total = {fee: {k: row for k, row in rows.items() if "/epoch-" not in k} for fee, rows in result["summary"].items()}
    elif args.effect_ablation:
        result = offline(reports["cards"], styles, EFFECT_MODES, paired=True)
        path = HOLDOUT_EFFECT if args.heldout else EFFECT_ABLATION
        total = {fee: {k: row for k, row in rows.items() if "/epoch-" not in k} for fee, rows in result["summary"].items()}
    else:
        result, path = offline(reports["cards"], styles), HOLDOUT if args.heldout else OUT
        total = {fee: {k: row for k, row in rows.items() if "/epoch-" not in k} for fee, rows in result["summary"].items()}
    save_or_check(path, result, args.record)
    print(encode(total))
