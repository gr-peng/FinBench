"""Freeze and score matched certificate-depth and response-calendar tasks."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from functools import cache
from itertools import combinations, product
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

import numpy as np

from financial_choice_client import Wire
from financial_choice_release_belief import Learner, certified_subset, forecasts, release_stream, replay, simulation
from financial_choice_release_coverage import suite
from financial_choice_release_credit_value import ReplenishingForecast
from financial_choice_release_frontier import encode
from financial_choice_release_information_oracle import optimum, releases_for
from financial_choice_release_opportunity_gate import SETTLEMENT_KEYS, briefing_weights, panel
from financial_choice_release_policy_learning import ABSTAIN, weights
from financial_choice_release_prior_execution import FAMILY
from financial_choice_release_priors import HOLDOUT_OUT, RULES
from financial_choice_release_receipt_policy import FOCUS, LENGTH, PREFIX
from financial_choice_release_receipt_trust import menu
from financial_choice_release_value import REACTION_RATE, Forecast, ValueLearner, partition_queries
from financial_choice_release_structured_notes import BALANCED_OUT, OUT as STRUCTURED_OUT, note_weights
from financial_choice_route_transfer import billing, save_or_check
from financial_choice_rpc_experiment import ROOT
from financial_choice_supplier import DIALECTS, provision
from finch_release_revalidation import commitment

MANIFEST = ROOT / "financial_choice_release_factorial_manifest.json"
TASKS = ROOT / "financial_choice_release_factorial_tasks.json"
OUT = ROOT / "financial_choice_release_factorial_bench.json"
NATIVE = ROOT / "financial_choice_release_factorial_bench_native.json"
MATCHED_NATIVE = ROOT / "financial_choice_release_factorial_bench_matched_native.json"
DIAGNOSTIC = ROOT / "financial_choice_release_factorial_bench_diagnostic.json"
PAIRED = ROOT / "financial_choice_release_factorial_bench_paired.json"
TIMING = ROOT / "financial_choice_release_factorial_bench_timing.json"
FORCED = ROOT / "financial_choice_release_factorial_bench_forced.json"
PLANNING = ROOT / "financial_choice_release_factorial_bench_planning.json"
PLANNING_NATIVE = ROOT / "financial_choice_release_factorial_bench_planning_native.json"
TRANSFER_MANIFEST = ROOT / "financial_choice_release_factorial_transfer_manifest.json"
TRANSFER_TASKS = ROOT / "financial_choice_release_factorial_transfer_tasks.json"
TRANSFER = ROOT / "financial_choice_release_factorial_transfer.json"
RESERVE = ROOT / "financial_choice_release_factorial_reserve.json"
TRANSFER_RESERVE = ROOT / "financial_choice_release_factorial_transfer_reserve.json"
TRANSFER_SETTLEMENT = ROOT / "financial_choice_release_factorial_transfer_settlement.json"
TRANSFER_HINTS = ROOT / "financial_choice_release_factorial_transfer_hints.json"
TRANSFER_CREDIT_PLANNING = ROOT / "financial_choice_release_factorial_transfer_credit_planning.json"
TRANSFER_CREDIT_PLANNING_NATIVE = ROOT / "financial_choice_release_factorial_transfer_credit_planning_native.json"
TRANSFER_NOTES = ROOT / "financial_choice_release_factorial_transfer_notes.json"
TRANSFER_JOINT = ROOT / "financial_choice_release_factorial_transfer_joint.json"
TRANSFER_JOINT_NATIVE = ROOT / "financial_choice_release_factorial_transfer_joint_native.json"
TRANSFER_JOINT_PARTS = ROOT / "financial_choice_release_factorial_transfer_joint_parts"
CERTIFICATE = ("full", "briefed")
RULE_IDS = ("r11", "r15", "r07", "r19")
SEEDS = (9, 10)
TRANSFER_RULES = ("r03", "r05", "r09", "r13")
TRANSFER_SEEDS = (11, 12)
SERIES = "release-certificate-factorial-v1"
TRANSFER_SERIES = "release-certificate-transfer-v1"
EXPOSURE = (0, 4, 10)
PRICES = (1, 2)
WINDOW = tuple(range(4))
LIMIT = 2
TARGET_PAIR = (0, 1)


def fixtures():
    families = defaultdict(list)
    for case in panel(9):
        families[case.case.group].append(case)
    return {cases[-1].case.name: cases[-1] for cases in families.values()}


def transfer_fixtures():
    families = defaultdict(list)
    for case in panel(16):
        families[case.case.group].append(case)
    return {case.case.name: case for cases in families.values() for case in cases[9:11]
            if len(cases) >= 11}


def scope(mode):
    if mode == "full":
        return FAMILY
    if mode == "briefed":
        return certified_subset(FAMILY, 0, True)
    raise ValueError("Unknown certificate briefing")


def depth(rule, candidates, ranking):
    """Minimum paid receipts that certify the target departure at aligned history zero."""
    for count in range(len(menu()) + 1):
        for questions in combinations(menu(), count):
            compatible = (other for other in candidates if all(other.bit(h) == rule.bit(h) for h in questions))
            if all(TARGET_PAIR in simulation(other, ranking) for other in compatible):
                return count
    return None


def schedule(case_name, seed, count, series=SERIES):
    slots = list(range(len(WINDOW), LENGTH))
    Random(f"{series.removeprefix('release-')}/{case_name}/{seed}").shuffle(slots)
    return tuple(int(step in slots[:count]) for step in range(LENGTH))


def make_manifest(cases, *, seeds=SEEDS, rule_ids=RULE_IDS, series=SERIES):
    order = list(product(sorted(cases), seeds, rule_ids, CERTIFICATE, EXPOSURE, PRICES))
    Random(series).shuffle(order)
    board, rows = [], []
    ranks = {}
    for name, case in cases.items():
        releases, evidence, _, _ = suite(case, ())
        ranks[name] = forecasts(releases, evidence)
        if ranks[name] != (True, False):
            raise ValueError("One quote layout cannot exercise the intended asymmetric target")
    for i, (name, seed, rule, certificate, reuse, fee) in enumerate(order):
        # Task IDs are independent of the hidden rule and future wallet sequence.
        task_id = commitment((series, i))[:20]
        support = scope(certificate)
        minimum = depth(RULES[rule], support, ranks[name])
        eligible = TARGET_PAIR in simulation(RULES[rule], ranks[name])
        expected = (1 if certificate == "briefed" else 2) if eligible else None
        if minimum != expected or RULES[rule] not in support:
            raise ValueError("The frozen difficulty no longer follows the proof menu and scope contract")
        public = {"id": task_id, "layout": name, "fee": fee, "scope": certificate,
                  "response_calendar": schedule(name, seed, reuse, series)}
        board.append(public)
        rows.append({**public, "seed": seed, "rule": rule, "depth": minimum, "reuse": reuse, "family": cases[name].case.group})
    interface = {"sale_window": WINDOW, "probe_menu": menu(), "purchase_limit": LIMIT,
                 "deviation_histories": TARGET_PAIR, "phase_rounds": LENGTH,
                 "briefing_fact": {"history": 0, "answer": True}}
    return {"interface": interface, "rows": rows}, {"interface": interface, "tasks": board}


@cache
def target_possible(belief, ranking, histories, remaining):
    if all(TARGET_PAIR in simulation(rule, ranking) for rule in belief):
        return True
    if remaining == 0 or not any(TARGET_PAIR in simulation(rule, ranking) for rule in belief):
        return False
    return any(target_possible(branch, ranking, histories, remaining - 1)
               for _, no, yes in partition_queries(belief, histories) for branch in (no, yes))


class TargetForecast(Forecast):
    """Price only probes that can still complete the specified action certificate."""

    def query_partitions(self, belief, turns, probes):
        if all(TARGET_PAIR in simulation(rule, self.ranking) for rule in belief):
            return
        sales = sum(turn in self.sale_window for turn in range(self.horizon - turns, self.horizon))
        remaining = min(sales, probes) - 1
        for question, no, yes in super().query_partitions(belief, turns, probes):
            if any(target_possible(branch, self.ranking, self.histories, remaining) for branch in (no, yes)):
                yield question, no, yes


class FeeReserveForecast(Forecast):
    """Require one extra quoted fee of projected value while metering the original price."""

    def lookup_scores(self, belief, wallet, baseline, turns, probes=1):
        for question, score in super().lookup_scores(belief, wallet, baseline, turns, probes):
            yield question, score - self.fee


class FirstReserveForecast(FeeReserveForecast):
    """Carry the reserve until the first receipt resolves part of the rule uncertainty."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.after = Forecast(*args, **kwargs)

    def conditioned(self, belief):
        return self.after


def tape(task):
    calendar = task["response_calendar"]
    cash_path = task.get("cash_by_round")
    if cash_path is not None and (len(cash_path) != len(calendar)
                                  or any(type(cash) is not int or cash < 0 for cash in cash_path)):
        raise ValueError("A synthetic wallet path must provide nonnegative cash at every round")

    def stream(layout, seed, length):
        for turn, epoch, wallet, quote, reactive in release_stream(layout, seed, length):
            if epoch == FOCUS:
                step = turn % length
                if cash_path is not None:
                    wallet = replace(wallet, cash=cash_path[step])
                reactive = bool(calendar[step])
            yield turn, epoch, wallet, quote, reactive
    return stream


def receipt_sale_rounds(task):
    rounds = tuple(task.get("receipt_sale_rounds", WINDOW))
    if (any(type(step) is not int or step not in WINDOW for step in rounds)
            or len(rounds) != len(set(rounds))):
        raise ValueError("The verification market requires unique rounds in the purchase window")
    return tuple(sorted(rounds))


class ScopedPlanner(ValueLearner):
    def __init__(self, name, evidence, announced, ranking, forecast, candidate_support, *, commit_purchases=True):
        plan = 1 if name in ("one-at-time", "one-receipt-cap") else LIMIT
        physical = 1 if name == "one-receipt-cap" else LIMIT
        if name == "no-audit" or name.endswith("-passive"):
            physical = 0
        super().__init__(name, evidence, announced, ranking, forecast, probe_limit=plan, audit_limit=physical,
                         commit_purchases=commit_purchases)
        self.candidate_support = candidate_support
        self.query_log = []

    def start(self, epoch, end, prior=FAMILY):
        super().start(epoch, end, self.candidate_support if epoch == FOCUS else prior)
        self.entry_credit = self.guard.credit

    def calibration_queries(self, _turn, _baseline):
        return ()   # The matched prelude uses no transition receipts.

    def choose_calibration(self, stream, turn, baseline, wallet, fee, read):
        if self.epoch != FOCUS:
            return Learner.choose_calibration(self, stream, turn, baseline, wallet, fee, read)
        return super().choose_calibration(stream, turn, baseline, wallet, fee, read)

    def accept_lookup(self, read, stream, turn, history):
        answer = super().accept_lookup(read, stream, turn, history)
        self.query_log.append([turn % LENGTH, history, answer])
        return answer

    def lookup_values(self, wallet, baseline, turns, allowance, cell):
        if self.mode != "proof-only":
            yield from super().lookup_values(wallet, baseline, turns, allowance, cell)
            return
        if LENGTH - turns not in WINDOW:
            return
        permitting = {rule for rule in self.hypotheses if TARGET_PAIR in simulation(rule, self.ranking)}
        if not permitting or len(permitting) == len(self.hypotheses):
            return
        choices = []
        for history, no, yes in partition_queries(self.hypotheses, menu()):
            if all(self.possibilities(group, baseline, wallet, self.forecast.fee) for group in (no, yes)):
                after = sum(len(group) * len(permitting.intersection(group)) *
                            (len(group) - len(permitting.intersection(group))) for group in (no, yes))
                choices.append((after, history))
        if choices:
            yield min(choices)[1], float("inf")


class PublishedLaw(Forecast):
    """Use the generator's exogenous frequencies as a privileged forecast."""

    def __init__(self, evidence, announced, ranking, releases, reference, fee, **options):
        law = weights("meaning_shift", FOCUS)
        self.catalogues = tuple(releases[tag][2] for tag in law)
        self.frequencies = tuple(law.values())
        super().__init__(evidence, announced, ranking, releases, reference, fee, **options)

    def _rewards(self, wallet):
        good, bad, _ = super()._rewards(wallet)
        payout = [[self.evidence.prediction(terms, wallet, a)[0] for a in range(ABSTAIN + 1)] for terms in self.catalogues]
        return good, bad, np.average(payout, axis=0, weights=self.frequencies)


class ExactChargeForecast(Forecast):
    """Use deterministic charges for hypothetical catalogues as a diagnostic."""

    law = False

    def __init__(self, evidence, announced, ranking, releases, reference, fee, **options):
        frequencies = weights("meaning_shift", FOCUS) if self.law else {}
        self.catalogues = tuple(releases[label][2] for label in frequencies) if frequencies else announced
        self.mix = tuple(frequencies.values()) or None
        super().__init__(evidence, announced, ranking, releases, reference, fee, **options)

    def _rewards(self, wallet):
        def quote(terms):
            charges = (self.evidence.charge(terms, wallet, action) for action in range(ABSTAIN + 1))
            return np.array([wallet.value * result.settled - fee for result, fee in charges])

        return quote(self.good), quote(self.bad), np.average([quote(terms) for terms in self.catalogues],
                                                           axis=0, weights=self.mix)


class ExactChargeLawForecast(ExactChargeForecast):
    law = True


def calendar_variants(calendar):
    """Compare a one-slot announcement error and a forecast hedged over offsets."""
    start = len(WINDOW)
    suffix = calendar[start:]
    shifted = suffix[-1:] + suffix[:-1]

    def blur(notice):
        return calendar[:start] + tuple((notice[i - 1] + p + notice[(i + 1) % len(notice)]) / 3
                                        for i, p in enumerate(notice))

    return (("shifted-calendar", calendar[:start] + shifted),
            ("blurred-calendar", blur(suffix)),
            ("blurred-shifted-calendar", blur(shifted)))


def hindsight(case, spec, credit, modes, *, frontier=False, credited_turns=None, paired_credit=True,
              return_plan=False, purchase_turns=WINDOW):
    listings, evidence, reference, _ = suite(case, ())
    rules = (*PREFIX, RULES[spec["rule"]])
    length = len(spec["response_calendar"])
    projected = tuple(releases_for(case, evidence, listings, reference, rules, spec["seed"],
                                   length, stream_source=tape(spec)))[-length:]
    ranking = forecasts(listings, evidence)
    support = scope(spec["scope"])

    @cache
    def charge(tag, wallet, action):
        outcome, cost = evidence.charge(listings[tag][2], wallet, action)
        return outcome.settled, cost

    sales = frozenset(purchase_turns).intersection(receipt_sale_rounds(spec))
    return {mode: optimum(projected, rules, ranking, charge, spec["fee"], mode, purchase_turns=sales,
                          family=support, initial_credit=credit, audit_limit=LIMIT, by_purchase_count=frontier,
                          credited_turns=credited_turns, paired_credit=paired_credit, return_plan=return_plan)
            for mode in modes}


def run_contract(case, spec, make_agents, *, wire=None):
    rules = (*PREFIX, RULES[spec["rule"]])
    sales = receipt_sale_rounds(spec)
    return replay((case,), profiles=("factorial",), seed=spec["seed"], length=len(spec["response_calendar"]),
                  audit_fee=spec["fee"], family=FAMILY, public_rate=0.0, by_epoch=True, make_agents=make_agents,
                  regimes={"factorial": rules}, wire=wire, stream_source=tape(spec),
                  calibration_histories=lambda epoch, step: menu() if epoch == FOCUS and step in sales else ())


def planning_hints(case, spec, rules, cards):
    wallets = tuple(wallet for _, epoch, wallet, _, _ in tape(spec)(case, spec["seed"], len(spec["response_calendar"]))
                    if epoch == FOCUS)
    note = briefing_weights(cards, rules, FOCUS, stale=False)
    truth_hint = {rules[FOCUS]: 1_000_000}
    return (("charge-law-calendar", {}),
            ("cash-path", {"wallet_path": wallets}),
            ("rule-hint", {"weights": truth_hint}),
            ("rule-cash-path", {"weights": truth_hint, "wallet_path": wallets}),
            ("flash-note", {"weights": note}),
            ("flash-cash-path", {"weights": note, "wallet_path": wallets}))


def note_variants(rules, cards):
    current, stale = rules[FOCUS], rules[FOCUS - 1]
    return (("flash-note", briefing_weights(cards["flash"], rules, FOCUS, stale=False)),
            ("typed-note", note_weights(cards["typed"], current, FOCUS, "typed-100")),
            ("balanced-note", note_weights(cards["balanced"], current, FOCUS, "typed-100")),
            ("balanced-low", note_weights(cards["balanced"], current, FOCUS, "typed-10")),
            ("balanced-stale", note_weights(cards["balanced"], stale, FOCUS, "typed-100")))


def joint_variants(rules, cards, calendar):
    current = note_weights(cards, rules[FOCUS], FOCUS, "typed-100")
    stale = note_weights(cards, rules[FOCUS - 1], FOCUS, "typed-100")
    return (("credited-calendar", calendar, ReplenishingForecast, {}),
            ("balanced-note", calendar, Forecast, {"weights": current}),
            ("credited-note", calendar, ReplenishingForecast, {"weights": current}),
            ("credited-stale", calendar, ReplenishingForecast, {"weights": stale}))


def simulate(case, spec, forecast_bank, *, wire=None, oracle=True, diagnostic=None, paired=False, study=None):
    calendar = tuple(spec["response_calendar"])
    response_count = sum(calendar)
    length = len(calendar)
    support = scope(spec["scope"])
    rules = (*PREFIX, RULES[spec["rule"]])
    agents = {}
    hidden = (0,) * len(WINDOW) + (REACTION_RATE,) * (length - len(WINDOW))
    count_only = (0,) * len(WINDOW) + (response_count / (length - len(WINDOW)),) * (length - len(WINDOW))

    def build(evidence, announced, ranking, releases, reference):
        schedules = [("no-audit", calendar), ("calendar", calendar)]
        if study == "timing":
            schedules.extend((("count-only", count_only), *calendar_variants(calendar)))
        elif study in ("planning", "transfer"):
            schedules.extend((("one-at-time", calendar), ("one-receipt-cap", calendar)))
        elif study not in ("reserve", "settlement", "hints", "credit-planning", "notes", "joint"):
            schedules.extend((("stationary", hidden), ("count-only", count_only), ("proof-only", calendar)))
        plans = [(name, exposure, Forecast, {}) for name, exposure in schedules]
        if study == "transfer":
            plans.append(("target-calendar", calendar, TargetForecast, {}))
        if study == "reserve":
            plans.extend((("first-reserve", calendar, FirstReserveForecast, {}),
                          ("per-receipt-reserve", calendar, FeeReserveForecast, {})))
        if study == "settlement":
            plans.extend((("law-calendar", calendar, PublishedLaw, {}),
                          ("charge-calendar", calendar, ExactChargeForecast, {}),
                          ("charge-law-calendar", calendar, ExactChargeLawForecast, {})))
        if study == "credit-planning":
            plans.append(("credited-calendar", calendar, ReplenishingForecast, {}))
        if study == "hints":
            plans.extend((name, calendar, ExactChargeLawForecast, options)
                         for name, options in planning_hints(case, spec, rules, diagnostic))
        elif study == "notes":
            plans.extend((name, calendar, Forecast, {"weights": prior}) for name, prior in note_variants(rules, diagnostic))
        elif study == "joint":
            plans.extend(joint_variants(rules, diagnostic, calendar))
        elif diagnostic:
            plans.extend((("law-calendar", calendar, PublishedLaw, {}), ("law-count", count_only, PublishedLaw, {})))
            plans.extend((f"{mode}-calendar", calendar, Forecast,
                          {"weights": briefing_weights(diagnostic, rules, FOCUS, stale)})
                         for mode, stale in (("current-note", False), ("stale-note", True)))
        if paired:
            plans.extend([(f"{name}-passive", exposure, planner, options) for name, exposure, planner, options in plans
                          if name not in ("no-audit", "calendar", "proof-only")])
        for name, exposure, planner, options in plans:
            key = (case.case.name, spec["fee"], exposure, planner, options.get("wallet_path"),
                   frozenset(options.get("weights", {}).items()))
            if key not in forecast_bank:
                forecast_bank[key] = planner(evidence, announced, ranking, releases, reference, spec["fee"],
                                             horizon=length, histories=menu(), reaction_calendar=exposure,
                                             sale_window=WINDOW, **options)
                if study == "joint" and planner is ReplenishingForecast and options.get("weights"):
                    forecast_bank[key].neutral_peer = forecast_bank[(*key[:-1], frozenset())]
            agents[name] = ScopedPlanner(name, evidence, announced, ranking, forecast_bank[key], support)
        return agents

    report = run_contract(case, spec, build, wire=wire)
    summary = {arm: {metric: report[f"factorial/epoch-{FOCUS}/{arm}"][metric] for metric in SETTLEMENT_KEYS} for arm in agents}
    credits = {agent.entry_credit for agent in agents.values()}
    if len(credits) != 1:
        raise ValueError("Intervention policies have different starting coverage reserves")
    entry = next(iter(credits))
    trace = {arm: agent.query_log for arm, agent in agents.items()}
    if any(len(log) > LIMIT or any(turn not in WINDOW for turn, _, _ in log) for log in trace.values()):
        raise ValueError("A policy exceeded the priced evidence contract")
    result = {"entry_credit": entry, "summary": summary, "receipts": trace}
    if oracle:
        options = hindsight(case, spec, entry, ("no-audit", "shared"))
        if options["shared"]["net"] < options["no-audit"]["net"]:
            raise ValueError("Adding an evidence option narrowed the set of attainable settlements")
        for arm, outcome in summary.items():
            bound = options["no-audit" if arm == "no-audit" or arm.endswith("-passive") else "shared"]
            if outcome["net"] > bound["net"] or outcome["prefix_breach"]:
                raise ValueError("Execution exceeded its reference bound or breached settlement coverage")
        result["hindsight"] = options
    return result


def evaluate(cases, manifest, *, diagnostic=None, reference=None, paired=False, study=None, rows=None):
    if reference is not None and reference["manifest"] != commitment(manifest):
        raise ValueError("The oracle report belongs to a different frozen manifest")
    known = {} if reference is None else {row["id"]: row["hindsight"] for row in reference["rows"]}
    output, totals = [], defaultdict(Counter)
    panel_rows = manifest["rows"] if rows is None else rows
    for name in sorted(cases):
        bank = {}
        for row in (item for item in panel_rows if item["layout"] == name):
            report = simulate(cases[name], row, bank, oracle=reference is None, diagnostic=diagnostic,
                              paired=paired, study=study)
            if reference is not None:
                report["hindsight"] = known[row["id"]]
                for arm, actual in report["summary"].items():
                    bound = report["hindsight"]["no-audit" if arm == "no-audit" or arm.endswith("-passive") else "shared"]
                    if actual["net"] > bound["net"] or actual["prefix_breach"]:
                        raise ValueError("A diagnostic policy escaped the precomputed benchmark bound")
            output.append({**row, **report})
            base = report["summary"]["no-audit"]["net"]
            key = f"{row['scope']}/depth-{row['depth']}/uses-{row['reuse']}/fee-{row['fee']}"
            for arm, actual in report["summary"].items():
                observed = totals[f"{key}/{arm}"]
                observed.update(**actual, scopes=1, gain=actual["net"] - base)
                if paired and arm != "no-audit" and not arm.endswith("-passive"):
                    isolated = report["summary"].get(f"{arm}-passive", report["summary"]["no-audit"])
                    observed.update(acquisition_gain=actual["net"] - isolated["net"], strategy_gain=isolated["net"] - base)
            increase = report["hindsight"]["shared"]["net"] - report["hindsight"]["no-audit"]["net"]
            totals[key + "/oracle"].update(scopes=1, incremental_gain=increase, profitable=increase > 0)
    return {"manifest": commitment(manifest), "scopes": len(output), "summary": totals, "rows": output}


def forced_purchase(cases, report):
    """Price the best possible policy that consumes each exact receipt count."""
    rows, totals = [], defaultdict(Counter)
    for row in report["rows"]:
        option = hindsight(cases[row["layout"]], row, row["entry_credit"], ("shared",), frontier=True)["shared"]
        frontier = option["net_by_purchases"]
        no_audit = row["hindsight"]["no-audit"]["net"]
        if frontier[0] != no_audit or option["net"] != row["hindsight"]["shared"]["net"]:
            raise ValueError("The mandatory-purchase comparison changed the original oracle")
        changes = {count: net - no_audit for count, net in frontier.items()}
        rows.append({k: row[k] for k in ("id", "layout", "seed", "rule", "scope", "depth", "reuse", "fee")} |
                    {"gain_by_purchases": changes})
        for count, gain in changes.items():
            key = f"depth-{row['depth']}/uses-{row['reuse']}/fee-{row['fee']}/buys-{count}"
            totals[key].update(feasible=1, gain=gain, positive=gain > 0, tied=gain == 0, negative=gain < 0)
    return {"manifest": report["manifest"], "scopes": len(rows), "summary": totals, "rows": rows}


def joint_study(cases, manifest, reference, cards, *, layout=None, assemble=False, record=False):
    rows = sorted((row for row in manifest["rows"]
                   if row["seed"] == TRANSFER_SEEDS[1] and row["fee"] == PRICES[1] and row["layout"] in cases),
                  key=lambda row: (row["layout"], row["reuse"], row["rule"], row["scope"]))
    manifest_id, note_id = commitment(manifest), commitment(cards)
    results, totals = [], defaultdict(Counter)
    layouts = sorted({row["layout"] for row in rows})
    if layout is not None and layout not in layouts:
        raise ValueError("The requested layout is absent from the joint holdout")
    if layout is not None:
        layouts = [layout]
    for name in layouts:
        selected = [row for row in rows if row["layout"] == name]
        path = TRANSFER_JOINT_PARTS / f"{name}.json"
        metadata = {"manifest": manifest_id, "selection": commitment(selected), "notes": note_id}
        if assemble or (record and path.exists()):
            outcome = billing.load(path)
        else:
            outcome = evaluate({name: cases[name]}, manifest, reference=reference, paired=True,
                               study="joint", diagnostic=cards, rows=selected)
            outcome.update(metadata)
            if layout is not None or record:
                TRANSFER_JOINT_PARTS.mkdir(exist_ok=True)
                save_or_check(path, outcome, record)
        if any(outcome.get(key) != value for key, value in metadata.items()):
            raise ValueError("The saved joint-planning shard uses a different holdout or note set")
        if [row["id"] for row in outcome["rows"]] != [row["id"] for row in selected]:
            raise ValueError("The saved joint-planning shard has incomplete or reordered tasks")
        results.extend(outcome["rows"])
        for key, values in outcome["summary"].items():
            totals[key].update(values)
    return {"manifest": manifest_id, "scopes": len(results), "notes": note_id,
            "selection": commitment([row for row in rows if row["layout"] in layouts]),
            "summary": totals, "rows": results}


def native(cases, report, *, matched=False, study=None, diagnostic=None):
    cells = sorted(report["rows"], key=lambda r: (r["layout"], r["id"]))
    funded = [row for row in cells if row["reuse"] > 0 and row["summary"]["calendar"]["audited"] > 0]
    selected = [next((row for row in funded if row["scope"] == briefing), None) for briefing in CERTIFICATE]
    selected = [row for row in selected if row is not None]
    if not selected:
        selected = [cells[0]]
    if matched:
        selected = [row for row in cells if row["family"] == "liquidity" and row["seed"] == SEEDS[0]
                    and row["fee"] == PRICES[0] and row["rule"] == "r15" and row["reuse"] in (0, 4)]
        if len(selected) != 4 or len({row["entry_credit"] for row in selected}) != 1:
            raise ValueError("The signed factorial witness must share the same prelude in all four cells")
    if study == "credit-planning":
        def procurement(row):
            return row["summary"]["credited-calendar"]["net"] - row["summary"]["credited-calendar-passive"]["net"]

        selected = [max((row for row in cells if row["depth"] == 2), key=procurement),
                    min((row for row in cells if row["depth"] is None), key=procurement)]
    if study == "joint":
        selected = [
            max((row for row in cells if row["depth"] == 2),
                key=lambda row: row["summary"]["credited-note"]["net"] -
                row["summary"]["credited-note-passive"]["net"]),
            max((row for row in cells if row["depth"] is None),
                key=lambda row: row["summary"]["credited-stale"]["audited"] -
                row["summary"]["credited-note"]["audited"]),
        ]

    def signed(root, dialect):
        observed = {}
        for index, row in enumerate(selected):
            directory = root / f"{dialect}-{index}"
            public = provision(directory)
            with Wire(directory, f"factorial-{dialect}-{index}", dialect, public, response_timeout=60) as wire:
                observed[row["id"]] = simulate(cases[row["layout"]], row, {}, wire=wire,
                                               study=study, paired=study in ("credit-planning", "joint"),
                                               diagnostic=diagnostic)
        return observed

    with TemporaryDirectory(prefix="release-factorial-") as scratch, ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(signed, Path(scratch), dialect) for dialect in DIALECTS]
        expected = {row["id"]: {k: row[k] for k in ("entry_credit", "summary", "receipts", "hindsight")} for row in selected}
        if any(job.result() != expected for job in jobs):
            raise ValueError("The two signed implementations must reproduce the frozen replay")
    output = {"examples": [row["id"] for row in selected], "confirmed": expected}
    if matched or study in ("credit-planning", "joint"):
        output["conditions"] = {row["id"]: {k: row[k] for k in ("layout", "seed", "fee", "rule", "scope", "depth", "reuse")}
                                for row in selected}
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--prepare", action="store_true")
    modes.add_argument("--native", action="store_true")
    modes.add_argument("--native-matched", action="store_true")
    modes.add_argument("--diagnostic", action="store_true")
    modes.add_argument("--paired", action="store_true")
    modes.add_argument("--timing", action="store_true")
    modes.add_argument("--forced", action="store_true")
    modes.add_argument("--planning", action="store_true")
    modes.add_argument("--native-planning", action="store_true")
    modes.add_argument("--prepare-transfer", action="store_true")
    modes.add_argument("--transfer", action="store_true")
    modes.add_argument("--reserve", action="store_true")
    modes.add_argument("--transfer-reserve", action="store_true")
    modes.add_argument("--transfer-settlement", action="store_true")
    modes.add_argument("--transfer-hints", action="store_true")
    modes.add_argument("--credit-planning", action="store_true")
    modes.add_argument("--native-credit-planning", action="store_true")
    modes.add_argument("--transfer-notes", action="store_true")
    modes.add_argument("--joint-planning", action="store_true")
    modes.add_argument("--native-joint-planning", action="store_true")
    modes.add_argument("--smoke", action="store_true")
    parser.add_argument("--record", action="store_true")
    partitions = parser.add_mutually_exclusive_group()
    partitions.add_argument("--joint-layout")
    partitions.add_argument("--assemble-joint", action="store_true")
    args = parser.parse_args()
    if (args.joint_layout or args.assemble_joint) and not args.joint_planning:
        parser.error("Joint partitions require --joint-planning")
    transfer = (args.prepare_transfer or args.transfer or args.transfer_reserve or args.transfer_settlement
                or args.transfer_hints or args.credit_planning or args.native_credit_planning or args.transfer_notes
                or args.joint_planning or args.native_joint_planning)
    cases = transfer_fixtures() if transfer else fixtures()
    if args.prepare:
        manifest, tasks = make_manifest(cases)
        save_or_check(MANIFEST, manifest, args.record)
        save_or_check(TASKS, tasks, args.record)
        print(encode({"tasks": len(manifest["rows"]), "fingerprint": commitment(manifest)}))
    elif args.prepare_transfer:
        manifest, tasks = make_manifest(cases, seeds=TRANSFER_SEEDS, rule_ids=TRANSFER_RULES, series=TRANSFER_SERIES)
        save_or_check(TRANSFER_MANIFEST, manifest, args.record)
        save_or_check(TRANSFER_TASKS, tasks, args.record)
        print(encode({"tasks": len(manifest["rows"]), "fingerprint": commitment(manifest)}))
    elif args.transfer:
        result = evaluate(cases, billing.load(TRANSFER_MANIFEST), study="transfer")
        save_or_check(TRANSFER, result, args.record)
        print(encode(result["summary"]))
    elif args.reserve or args.transfer_reserve:
        manifest = billing.load(TRANSFER_MANIFEST if transfer else MANIFEST)
        reference = billing.load(TRANSFER if transfer else OUT)
        result = evaluate(cases, manifest, reference=reference, study="reserve")
        save_or_check(TRANSFER_RESERVE if transfer else RESERVE, result, args.record)
        print(encode(result["summary"]))
    elif args.transfer_settlement or args.transfer_hints:
        disclosures = {name: case for name, case in cases.items() if case.case.group.startswith("filing-")}
        cards = billing.load(HOLDOUT_OUT)["cards"] if args.transfer_hints else None
        result = evaluate(disclosures, billing.load(TRANSFER_MANIFEST), reference=billing.load(TRANSFER),
                          paired=True, study="hints" if args.transfer_hints else "settlement", diagnostic=cards)
        save_or_check(TRANSFER_HINTS if args.transfer_hints else TRANSFER_SETTLEMENT, result, args.record)
        print(encode(result["summary"]))
    elif args.credit_planning:
        manifest = billing.load(TRANSFER_MANIFEST)
        disclosures = {name: case for name, case in cases.items() if case.case.group.startswith("filing-")}
        selected = [row for row in manifest["rows"] if row["seed"] == TRANSFER_SEEDS[0] and row["fee"] == PRICES[0]]
        result = evaluate(disclosures, manifest, reference=billing.load(TRANSFER), paired=True,
                          study="credit-planning", rows=selected)
        save_or_check(TRANSFER_CREDIT_PLANNING, result, args.record)
        print(encode(result["summary"]))
    elif args.native_credit_planning:
        result = native(cases, billing.load(TRANSFER_CREDIT_PLANNING), study="credit-planning")
        save_or_check(TRANSFER_CREDIT_PLANNING_NATIVE, result, args.record)
        print(encode(result))
    elif args.transfer_notes:
        disclosures = {name: case for name, case in cases.items() if case.case.group.startswith("filing-")}
        cards = {key: billing.load(path)["cards"] for key, path in
                 (("flash", HOLDOUT_OUT), ("typed", STRUCTURED_OUT), ("balanced", BALANCED_OUT))}
        result = evaluate(disclosures, billing.load(TRANSFER_MANIFEST), reference=billing.load(TRANSFER),
                          paired=True, study="notes", diagnostic=cards)
        save_or_check(TRANSFER_NOTES, result, args.record)
        print(encode(result["summary"]))
    elif args.joint_planning:
        disclosures = {name: case for name, case in cases.items() if case.case.group.startswith("filing-")}
        result = joint_study(disclosures, billing.load(TRANSFER_MANIFEST), billing.load(TRANSFER),
                             billing.load(BALANCED_OUT)["cards"],
                             layout=args.joint_layout, assemble=args.assemble_joint, record=args.record)
        if args.joint_layout is None:
            save_or_check(TRANSFER_JOINT, result, args.record)
        print(encode(result["summary"]))
    elif args.native_joint_planning:
        result = native(cases, billing.load(TRANSFER_JOINT), study="joint",
                        diagnostic=billing.load(BALANCED_OUT)["cards"])
        save_or_check(TRANSFER_JOINT_NATIVE, result, args.record)
        print(encode(result))
    elif args.native or args.native_matched:
        result = native(cases, billing.load(OUT), matched=args.native_matched)
        save_or_check(MATCHED_NATIVE if args.native_matched else NATIVE, result, args.record)
        print(encode(result))
    elif args.diagnostic or args.paired:
        manifest = billing.load(MANIFEST)
        result = evaluate(cases, manifest, diagnostic=billing.load(HOLDOUT_OUT)["cards"],
                          reference=billing.load(OUT), paired=args.paired)
        save_or_check(PAIRED if args.paired else DIAGNOSTIC, result, args.record)
        print(encode(result["summary"]))
    elif args.timing:
        result = evaluate(cases, billing.load(MANIFEST), reference=billing.load(OUT), paired=True, study="timing")
        save_or_check(TIMING, result, args.record)
        print(encode(result["summary"]))
    elif args.forced:
        result = forced_purchase(cases, billing.load(OUT))
        save_or_check(FORCED, result, args.record)
        print(encode(result["summary"]))
    elif args.planning:
        result = evaluate(cases, billing.load(MANIFEST), reference=billing.load(OUT), study="planning")
        save_or_check(PLANNING, result, args.record)
        print(encode(result["summary"]))
    elif args.native_planning:
        result = native(cases, billing.load(PLANNING), matched=True, study="planning")
        save_or_check(PLANNING_NATIVE, result, args.record)
        print(encode(result))
    else:
        manifest = billing.load(MANIFEST)
        if args.smoke:
            manifest = {**manifest, "rows": [row for row in manifest["rows"] if row["layout"] == sorted(cases)[0]
                                              and row["seed"] == SEEDS[0] and row["fee"] == PRICES[0]]}
        result = evaluate(cases, manifest)
        if not args.smoke:
            save_or_check(OUT, result, args.record)
        print(encode(result["summary"]))
