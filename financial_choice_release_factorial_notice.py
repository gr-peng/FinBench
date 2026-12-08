"""Replay the same contracts with different arrival times for the current rule note."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from financial_choice_client import Wire
from financial_choice_release_belief import action_relations
from financial_choice_release_credit_value import ReplenishingForecast
from financial_choice_release_factorial_bench import (
    BALANCED_OUT, FOCUS, LIMIT, PREFIX, PRICES, ROOT, RULES, SETTLEMENT_KEYS, TRANSFER, TRANSFER_JOINT,
    TRANSFER_MANIFEST, TRANSFER_SEEDS, TRANSFER_TASKS, WINDOW,
    ScopedPlanner, billing, commitment, encode, hindsight, menu, note_weights, run_contract, save_or_check,
    scope, transfer_fixtures,
)
from financial_choice_release_factorial_serve import normalize_arrival_weights, play_plan
from financial_choice_release_information_oracle import margin
from financial_choice_release_policy_learning import Wallet
from financial_choice_release_value import partition_queries, planned_action_scores, preferred_lookup
from financial_choice_supplier import DIALECTS, provision

OUT = ROOT / "financial_choice_release_factorial_transfer_notice.json"
PARTS = ROOT / "financial_choice_release_factorial_transfer_notice_parts"
NATIVE = ROOT / "financial_choice_release_factorial_transfer_notice_native.json"
CROSS_FAMILY = ROOT / "financial_choice_release_factorial_transfer_notice_cross_family.json"
CROSS_FAMILY_PARTS = ROOT / "financial_choice_release_factorial_transfer_notice_cross_family_parts"
CROSS_FAMILY_NATIVE = ROOT / "financial_choice_release_factorial_transfer_notice_cross_family_native.json"
ARRIVALS = (1, WINDOW[-1], len(WINDOW))
STRATEGIES = ("stale", "neutral", "wait")
EARLY = "notice-0"
NEVER = "stale-only"


def strategies():
    yield EARLY, 0, "neutral"
    yield NEVER, None, "stale"
    for at in ARRIVALS:
        for policy in STRATEGIES:
            yield f"notice-{at}-{policy}", at, policy


@dataclass(frozen=True)
class PurchaseState:
    round: int
    wallet: Wallet
    baseline: int
    credit: int
    own: int
    reference: int
    belief: tuple


@dataclass(frozen=True)
class ArrivalPolicy:
    weights: tuple
    earliest: int
    latest: int
    allow_early: bool = True
    replan_on_miss: bool = True
    update_sale_only: bool = False
    update_procurement_only: bool = False
    score_booked_action: bool = False
    score_booked_future: bool = False
    announced_weights: tuple | None = None
    point_on_miss: bool = False
    condition_on_survival: bool = True
    ignore_later_early_purchase: bool = False

    def public_prior(self):
        announced = (tuple((step, 1) for step in sorted({self.earliest, self.latest}))
                     if self.announced_weights is None else normalize_arrival_weights(self.announced_weights))
        if (self.earliest, self.latest) != (announced[0][0], announced[-1][0]):
            raise ValueError("Announced support does not match the delivery endpoints")
        if not {step for step, _ in self.weights} <= {step for step, _ in announced}:
            raise ValueError("A forecast gives mass to an unannounced delivery round")
        return announced


def pending_weights(announced, step, *, point=False):
    remaining = tuple((date, weight) for date, weight in announced if date > step)
    return (max(remaining, key=lambda row: (row[1], -row[0])),) if remaining and point else remaining


def eligible_probes(state, ranking, fee):
    """Require a cash-feasible, coverage-safe action for either authenticated answer."""
    if state.round not in WINDOW or state.wallet.cash < fee:
        return ()
    return tuple(
        (history, no, yes) for history, no, yes in partition_queries(state.belief, menu())
        if all(any(state.credit + margin(pairs) >= 0 for _, pairs in action_relations(
            branch, ranking, state.own, state.reference, state.baseline, state.wallet, fee)) for branch in (no, yes))
    )


class NoticePlanner(ScopedPlanner):
    def __init__(self, *args, notice_at, load_current, commit_purchases=True, choose_initial=None,
                 choose_first_receipt=None, pre_release_limit=None, on_missing_notice=None,
                 update_procurement_only=False, score_booked_action=False, choose_scored_receipt=None,
                 ignore_later_early_purchase=False, wallet_signal_forecast=None):
        super().__init__(*args, commit_purchases=commit_purchases)
        self.notice_at = notice_at
        self.load_current = load_current
        self.choose_initial = choose_initial
        self.choose_first_receipt = choose_first_receipt
        self.pre_release_limit = pre_release_limit
        self.on_missing_notice = on_missing_notice
        self.update_procurement_only = update_procurement_only
        self.score_booked_action = score_booked_action
        self.choose_scored_receipt = choose_scored_receipt
        self.ignore_later_early_purchase = ignore_later_early_purchase
        self.wallet_signal_forecast = wallet_signal_forecast
        self.procurement_forecast = None
        self.decisions = []

    def choose_calibration(self, stream, turn, baseline, wallet, fee, read):
        if self.epoch != FOCUS:
            return super().choose_calibration(stream, turn, baseline, wallet, fee, read)
        step = turn - (self.end - self.forecast.horizon)
        if step == 0 and self.choose_initial is not None:
            self.forecast = self.choose_initial(wallet, self.guard.credit)
        if step == self.notice_at:
            self.forecast = self.load_current().conditioned(self.hypotheses)
            self.procurement_forecast = None
        elif self.on_missing_notice is not None and step < self.notice_at:
            updated = self.on_missing_notice(step, self.audits)
            if updated is not None:
                updated = updated.conditioned(self.hypotheses)
                if self.update_procurement_only:
                    self.procurement_forecast = updated
                else:
                    self.forecast = updated
        credit, candidates = self.guard.credit, len(self.hypotheses)
        action, price = super().choose_calibration(stream, turn, baseline, wallet, fee, read)
        self.decisions.append([action, price, credit, candidates])
        return action, price

    def select_lookup(self, wallet, baseline, turns, allowance, cell, best):
        step = self.forecast.horizon - turns
        if self.notice_at is None or step >= self.notice_at:
            return super().select_lookup(wallet, baseline, turns, allowance, cell, best)
        if self.pre_release_limit is not None and self.audits >= self.pre_release_limit:
            return None
        forecast = self.procurement_forecast
        if self.wallet_signal_forecast is not None:
            forecast = self.wallet_signal_forecast(step, wallet) or forecast
        if forecast is not None:
            if isinstance(forecast, BookedArrivalForecast):
                no_buy = forecast.action_max(self.hypotheses, wallet, baseline, 0, turns - 1, allowance)[cell]
                values = forecast.lookup_scores(self.hypotheses, wallet, baseline, turns, allowance)
                return preferred_lookup(((history, score[cell]) for history, score in values), no_buy)
            if self.score_booked_action:
                return self.select_lookup_for_booking(wallet, baseline, turns, allowance, cell)
            # Compare purchasing and waiting under the same updated forecast.
            no_buy = planned_action_scores(forecast, self.hypotheses, wallet, baseline, turns, allowance)
            valid = self.possibilities(self.hypotheses, baseline, wallet, 0)
            best = max(no_buy[(action, *cell)] for action in valid)
            values = forecast.lookup_scores(self.hypotheses, wallet, baseline, turns, allowance)
            return preferred_lookup(((history, score[cell]) for history, score in values), best)
        if self.ignore_later_early_purchase:
            # Price waiting with post-publication purchases but without any further early purchase.
            deferred = self.forecast.after_purchase
            no_buy = planned_action_scores(deferred, self.hypotheses, wallet, baseline, turns, allowance)
            valid = self.possibilities(self.hypotheses, baseline, wallet, 0)
            best = max(no_buy[(action, *cell)] for action in valid)
            values = self.forecast.lookup_scores(self.hypotheses, wallet, baseline, turns, allowance)
            return preferred_lookup(((history, score[cell]) for history, score in values), best)
        if self.choose_first_receipt is None:
            return super().select_lookup(wallet, baseline, turns, allowance, cell, best)
        if self.audits:
            return None
        state = PurchaseState(step, wallet, baseline, self.guard.credit, self.own, self.reference, self.hypotheses)
        legal = eligible_probes(state, self.ranking, self.forecast.fee)
        selected = self.choose_first_receipt(state, legal)
        if selected is not None and not any(history == selected for history, _, _ in legal):
            raise ValueError("A first-receipt policy selected a probe outside the safe menu")
        return selected

    def select_lookup_for_booking(self, wallet, baseline, turns, allowance, cell):
        valuation = self.procurement_forecast
        if self.forecast.horizon - turns not in WINDOW or wallet.cash < valuation.fee:
            return None

        def value(booking, updated, support, probes, debit):
            legal = self.possibilities(support, baseline, wallet, debit)
            if not legal:
                return None
            current = planned_action_scores(booking, support, wallet, baseline, turns, probes, debit)
            action = max(legal, key=lambda option: (current[(option, *cell)], -option))
            evaluated = planned_action_scores(updated, support, wallet, baseline, turns, probes, debit)
            return evaluated[(action, *cell)]

        def purchases():
            for history, no, yes in valuation.query_partitions(self.hypotheses, turns, allowance):
                branches = [value(self.forecast.after_lookup(branch, turns), valuation.after_lookup(branch, turns),
                                  branch, allowance - 1, valuation.fee) for branch in (no, yes)]
                if all(branch is not None for branch in branches):
                    yield history, (valuation.mass(no) * branches[0] + valuation.mass(yes) * branches[1]) / mass

        mass = valuation.mass(self.hypotheses)
        best = value(self.forecast, valuation, self.hypotheses, allowance, 0)
        if self.choose_scored_receipt is None:
            return preferred_lookup(purchases(), best)
        state = PurchaseState(self.forecast.horizon - turns, wallet, baseline, self.guard.credit,
                              self.own, self.reference, self.hypotheses)
        legal = eligible_probes(state, self.ranking, valuation.fee)
        margins = {history: float(score - best) for history, score in purchases()}
        if margins.keys() != {history for history, *_ in legal} or not all(np.isfinite(score) for score in margins.values()):
            raise ValueError("The structured receipt scores differ from the certified menu")
        selected = self.choose_scored_receipt(state, legal, margins)
        if selected is not None and selected not in margins:
            raise ValueError("A score adjustment selected a receipt outside the certified menu")
        return selected


class DisclosureForecast(ReplenishingForecast):
    """At the release round, average the continuation values of possible future notes."""

    def __init__(self, *args, notice_at, by_rule, **kwargs):
        super().__init__(*args, **kwargs)
        self.notice_at, self.by_rule = notice_at, by_rule

    def notice_probability(self, step):
        return float(step == self.notice_at)

    def _value(self, belief, turns, probes):
        probability = self.notice_probability(self.horizon - turns)
        if not probability:
            return super()._value(belief, turns, probes)
        continuations = Counter(self.by_rule(rule).conditioned(belief) for rule in belief)
        values = [count * planner.value(belief, turns, probes) for planner, count in continuations.items()]
        arrived = np.add.reduce(values, axis=0) / len(belief)
        if probability == 1:
            return arrived
        pending = super()._value(belief, turns, probes)
        return probability * arrived + (1 - probability) * pending


class SingleReceiptForecast(DisclosureForecast):
    def __init__(self, *args, after_first_receipt, **kwargs):
        super().__init__(*args, **kwargs)
        self.after_first_receipt = after_first_receipt

    def after_lookup(self, belief, turns):
        if self.horizon - turns < self.notice_at:
            return self.after_first_receipt.conditioned(belief)
        return super().after_lookup(belief, turns)


class ArrivalForecast(DisclosureForecast):
    """Price next-turn notice arrivals conditional on still waiting for publication."""

    def __init__(self, *args, arrival_weights, after_purchase=None, condition_on_survival=True, **kwargs):
        arrival_weights = normalize_arrival_weights(arrival_weights)
        super().__init__(*args, notice_at=arrival_weights[-1][0], **kwargs)
        remaining = sum(weight for _, weight in arrival_weights)
        self.hazards = {}
        for step, weight in arrival_weights:
            self.hazards[step] = weight / remaining
            if condition_on_survival:
                remaining -= weight
        self.after_purchase = after_purchase

    def notice_probability(self, step):
        return self.hazards.get(step, 0.0)

    def lookup_scores(self, belief, wallet, baseline, turns, probes=1):
        # Keep the sale window in the value table: arrival can still enable a purchase.
        if self.after_purchase is not None:
            yield from super().lookup_scores(belief, wallet, baseline, turns, probes)

    def after_lookup(self, belief, turns):
        if self.after_purchase is not None:
            return self.after_purchase.conditioned(belief)
        return super().after_lookup(belief, turns)


class BookedArrivalForecast(ArrivalForecast):
    """Evaluate future evidence purchases under the deployed pending trade policy."""

    def __init__(self, *args, booking, **kwargs):
        super().__init__(*args, **kwargs)
        self.booking = booking

    def _action_max(self, belief, wallet, baseline, debit, turns, probes):
        booking = self.booking.scores(belief, wallet, baseline, debit, self.booking.value(belief, turns, probes),
                                      rate=self.booking.rate(turns))
        expected = self.scores(belief, wallet, baseline, debit, self.value(belief, turns, probes), rate=self.rate(turns))
        chosen = booking.argmax(axis=0, keepdims=True)
        booked = np.take_along_axis(booking, chosen, axis=0)[0]
        valued = np.take_along_axis(expected, chosen, axis=0)[0]
        return np.where(np.isfinite(booked), valued, -np.inf)


def simulate(case, task, joint, cards, forecast_bank, *, wire=None, selected=None, interventions=None,
             block_purchases=False, release_selector=None, first_receipt_selectors=None, paired=True,
             arrival_models=None, scored_receipt_selectors=None, purchase_wallet_signals=None):
    calendar = tuple(task["response_calendar"])
    support = scope(task["scope"])
    final_rule = RULES[task["rule"]]
    agents = {}

    def build(evidence, announced, ranking, releases, reference):
        def forecast(window, weights=None, cash_overrides=()):
            key = (case.case.name, task["fee"], calendar, window, frozenset((weights or {}).items()), cash_overrides)
            if key not in forecast_bank:
                forecast_bank[key] = ReplenishingForecast(
                    evidence, announced, ranking, releases, reference, task["fee"], horizon=len(calendar),
                    histories=menu(), reaction_calendar=calendar, sale_window=window, weights=weights,
                    cash_overrides=cash_overrides,
                )
            return forecast_bank[key]

        neutral = forecast(WINDOW)
        stale = forecast(WINDOW, note_weights(cards, PREFIX[-1], FOCUS, "typed-100"))
        stale.neutral_peer = neutral

        def forecast_from_note(rule, cash_overrides=()):
            current = forecast(WINDOW, note_weights(cards, rule, FOCUS, "typed-100"), cash_overrides)
            current.neutral_peer = forecast(WINDOW, cash_overrides=cash_overrides)
            return current

        def disclosure(at, window):
            key = (case.case.name, task["fee"], calendar, "disclosure", at, window)
            if key not in forecast_bank:
                forecast_bank[key] = DisclosureForecast(
                    evidence, announced, ranking, releases, reference, task["fee"], horizon=len(calendar),
                    histories=menu(), reaction_calendar=calendar, sale_window=window,
                    notice_at=at, by_rule=forecast_from_note,
                )
            return forecast_bank[key]

        def arrival_forecast(weights, can_buy, booking=None, condition_on_survival=True, cash_overrides=()):
            key = (case.case.name, task["fee"], calendar, "arrival-distribution", weights, can_buy, booking,
                   condition_on_survival, cash_overrides)
            if key not in forecast_bank:
                spent_booking = booking.after_purchase if booking is not None else None
                spent = arrival_forecast(weights, False, spent_booking, condition_on_survival, cash_overrides) if can_buy else None
                constructor = ArrivalForecast if booking is None else BookedArrivalForecast
                options = {} if booking is None else {"booking": booking}
                forecast_bank[key] = constructor(
                    evidence, announced, ranking, releases, reference, task["fee"], horizon=len(calendar),
                    histories=menu(), reaction_calendar=calendar, sale_window=WINDOW,
                    arrival_weights=weights, by_rule=lambda rule: forecast_from_note(rule, cash_overrides),
                    after_purchase=spent, cash_overrides=cash_overrides,
                    condition_on_survival=condition_on_survival, **options,
                )
            return forecast_bank[key]

        def wallet_update(signal, announced):
            def update(step, wallet):
                cash = signal(step, wallet)
                if not cash:
                    return None
                if any(future <= step for future, _ in cash):
                    raise ValueError("The procurement forecast must use the current wallet for the current round")
                return arrival_forecast(pending_weights(announced, step), True, cash_overrides=cash)

            return update

        def pending_update(policy, initial, announced):
            deadlines = {date for date, _ in announced[:-1]}

            def update(step, bought):
                if step not in deadlines:
                    return None
                survivors = pending_weights(announced, step)
                if policy.update_sale_only and not any(date <= WINDOW[-1] for date, _ in survivors):
                    return None
                weights = pending_weights(survivors, step, point=True) if policy.point_on_miss else survivors
                booking = (initial.after_purchase if bought else initial) if policy.score_booked_future else None
                return arrival_forecast(weights, policy.allow_early and not bought, booking, policy.condition_on_survival)

            return update

        def before_release(policy, at):
            if policy == "stale":
                return stale
            if policy == "wait":
                return forecast(tuple(step for step in WINDOW if step >= at))
            if policy in ("anticipate", "one-cap"):
                return disclosure(at, WINDOW)
            if policy in ("one-planned", "one-blocked", "anticipate-wait"):
                future = disclosure(at, tuple(step for step in WINDOW if step >= at))
                if policy == "anticipate-wait":
                    return future
                key = (case.case.name, task["fee"], calendar, "single-disclosure", at)
                if key not in forecast_bank:
                    forecast_bank[key] = SingleReceiptForecast(
                        evidence, announced, ranking, releases, reference, task["fee"], horizon=len(calendar),
                        histories=menu(), reaction_calendar=calendar, sale_window=WINDOW,
                        notice_at=at, by_rule=forecast_from_note, after_first_receipt=future,
                    )
                return forecast_bank[key]
            return neutral

        def select_initial(at):
            if release_selector is None:
                raise ValueError("A selected policy needs an opening decision rule")
            forecasts = {policy: before_release(policy, at) for policy in ("wait", "neutral", "anticipate")}

            def choose(wallet, credit):
                policy = release_selector(evidence, announced, ranking, releases, reference, wallet, credit)
                return forecasts[policy]

            return choose

        plans = strategies() if interventions is None else interventions
        for name, at, policy in plans:
            if selected is not None and name not in selected:
                continue
            initial = before_release(policy, at)
            initial_choice = select_initial(at) if policy == "select" else None
            on_missing_notice = None
            wallet_forecast = None
            labels = (name, f"{name}-passive") if paired and not block_purchases else (name,)
            choose_first_receipt = (first_receipt_selectors or {}).get(name)
            pre_release = {"one-cap": 1, "one-planned": 1, "one-blocked": 0}.get(policy)
            arrival_model = (arrival_models or {}).get(name)
            if arrival_model is not None:
                public_weights = arrival_model.public_prior()
                if at not in {date for date, _ in public_weights}:
                    raise ValueError("The required arrival lies outside the announced rounds")
                initial = arrival_forecast(arrival_model.weights, arrival_model.allow_early,
                                           condition_on_survival=arrival_model.condition_on_survival)
                pre_release = int(arrival_model.allow_early)
                if arrival_model.replan_on_miss:
                    on_missing_notice = pending_update(arrival_model, initial, public_weights)
                signal = (purchase_wallet_signals or {}).get(name)
                if signal is not None and arrival_model.allow_early:
                    wallet_forecast = wallet_update(signal, public_weights)
            for label in labels:
                agents[label] = NoticePlanner(label, evidence, announced, ranking, initial, support,
                                              notice_at=at, load_current=lambda: forecast_from_note(final_rule),
                                              commit_purchases=not block_purchases, choose_initial=initial_choice,
                                              choose_first_receipt=choose_first_receipt,
                                              pre_release_limit=pre_release, on_missing_notice=on_missing_notice,
                                              update_procurement_only=bool(arrival_model and arrival_model.update_procurement_only),
                                              score_booked_action=bool(arrival_model and arrival_model.score_booked_action),
                                              ignore_later_early_purchase=bool(arrival_model and arrival_model.ignore_later_early_purchase),
                                              wallet_signal_forecast=wallet_forecast,
                                              choose_scored_receipt=(scored_receipt_selectors or {}).get(label))
        return agents

    report = run_contract(case, task, build, wire=wire)
    summary = {name: {metric: report[f"factorial/epoch-{FOCUS}/{name}"][metric] for metric in SETTLEMENT_KEYS}
               for name in agents}
    receipts = {name: agent.query_log for name, agent in agents.items()}
    decisions = {name: agent.decisions for name, agent in agents.items()}
    if {agent.entry_credit for agent in agents.values()} != {joint["entry_credit"]}:
        raise ValueError("Notice timing changed the matched prelude")
    for arm, payment in receipts.items():
        actual = summary[arm]
        bound = "no-audit" if block_purchases or arm.endswith("-passive") else "shared"
        rounds = [turn for turn, _, _ in payment]
        if (len(rounds) != len(set(rounds)) or len(rounds) > LIMIT or any(turn not in WINDOW for turn in rounds)
                or actual["audited"] != len(rounds) or actual["audit_fees"] != len(rounds) * task["fee"]
                or (block_purchases and rounds) or actual["prefix_breach"] or actual["net"] > joint["hindsight"][bound]["net"]):
            raise ValueError("Notice replay exceeded its receipt budget or settlement bound")

    for endpoint, reference in ((EARLY, "credited-note"), (NEVER, "credited-stale")):
        for suffix in ("", "-passive"):
            left, right = endpoint + suffix, reference + suffix
            if (not block_purchases and left in summary and right in joint["summary"]
                    and (summary[left] != joint["summary"][right] or receipts[left] != joint["receipts"][right])):
                raise ValueError("A timing endpoint differs from the frozen planning run")
    for policy in ("neutral", "stale"):
        for suffix in ("", "-passive"):
            arms = [(f"notice-{at}-{policy}{suffix}", at) for at in ARRIVALS]
            if policy == "stale":
                arms.append((NEVER + suffix, len(calendar)))
            for (left, a), (right, b) in combinations(arms, 2):
                if left in decisions and right in decisions and decisions[left][:min(a, b)] != decisions[right][:min(a, b)]:
                    raise ValueError("A future note changed a decision before its arrival")

    return {"entry_credit": joint["entry_credit"], "summary": summary, "receipts": receipts, "decisions": decisions}


def timing_bounds(case, task, replay, joint):
    full = joint["hindsight"]["shared"]["net"]
    zero = joint["hindsight"]["no-audit"]["net"]
    bounds = {"0": full}
    for at in ARRIVALS:
        window = tuple(step for step in WINDOW if step >= at)
        last = hindsight(case, task, replay["entry_credit"], ("shared",), purchase_turns=window)["shared"]["net"]
        arm = f"notice-{at}-wait"
        if (not zero <= last <= min(bounds.values()) or replay["summary"][arm]["net"] > last
                or any(turn < at for turn, _, _ in replay["receipts"][arm])):
            raise ValueError("A waiting policy violated the timing restriction")
        bounds[str(at)] = last
    if bounds[str(ARRIVALS[-1])] != zero:
        raise ValueError("Waiting until the market closes must remove the full purchase option")
    return bounds


def acquisition(row, arm):
    return row["summary"][arm]["net"] - row["summary"][f"{arm}-passive"]["net"]


def summarize(rows):
    cohorts = defaultdict(Counter)
    for row in rows:
        for key in ("all", f"depth-{row['depth']}"):
            early = row["summary"][EARLY]["net"]
            wallet = cohorts[f"{key}/window"]
            for at in ARRIVALS:
                loss = row["wait_bounds"]["0"] - row["wait_bounds"][str(at)]
                wallet.update({f"loss-{at}": loss, f"affected-{at}": loss > 0})
            for arm, at, _ in strategies():
                observed = row["summary"][arm]
                bought = observed["audited"]
                contribution = acquisition(row, arm)
                before = sum(at is None or step < at for step, _, _ in row["receipts"][arm])
                cohorts[f"{key}/{arm}"].update(tasks=1, net=observed["net"], delta_to_early=observed["net"] - early,
                                               audited=bought, pairs=bought == LIMIT, early_receipts=before,
                                               early_fees=before * row["fee"], acquisition=contribution,
                                               positive=contribution > 0, negative=contribution < 0)
    return cohorts


def panel(layouts, joint, cards, *, layout=None, assemble=False, record=False, cross_family=False):
    names = sorted({row["layout"] for row in joint["rows"]})
    if layout:
        if layout not in names:
            raise ValueError("Layout is absent from the frozen notice study")
        names = [layout]
    source_id = commitment(joint)
    if commitment(cards) != joint["notes"]:
        raise ValueError("The notice study requires the original frozen extraction")
    rows = []
    for name in names:
        frozen = [row for row in joint["rows"] if row["layout"] == name]
        ids = [row["id"] for row in frozen]
        metadata = {"joint": source_id, "selection": commitment(ids), "arrivals": list(ARRIVALS)}
        directory = CROSS_FAMILY_PARTS if cross_family else PARTS
        path = directory / f"{name}.json"
        if assemble or (record and path.exists()):
            shard = billing.load(path)
        else:
            bank = {}
            shard = {**metadata, "rows": []}
            for task in frozen:
                observed = simulate(layouts[name], task, task, cards, bank)
                bounds = timing_bounds(layouts[name], task, observed, task)
                descriptors = {k: task[k] for k in ("id", "layout", "scope", "seed", "fee", "rule", "depth", "reuse")}
                shard["rows"].append({**descriptors, **observed, "wait_bounds": bounds})
            if record:
                directory.mkdir(exist_ok=True)
            save_or_check(path, shard, record)
        if any(shard.get(key) != item for key, item in metadata.items()) or [r["id"] for r in shard["rows"]] != ids:
            raise ValueError("The checkpoint belongs to a different or incomplete set of tasks")
        rows.extend(shard["rows"])
    return {"joint": source_id, "selection": commitment([row["id"] for row in rows]),
            "arrivals": list(ARRIVALS), "scopes": len(rows), "summary": summarize(rows), "rows": rows}


def cross_family_reference(layouts):
    reference = billing.load(TRANSFER)
    return {"manifest": reference["manifest"], "notes": billing.load(TRANSFER_JOINT)["notes"],
            "rows": [row for row in reference["rows"] if row["seed"] == TRANSFER_SEEDS[-1] and row["fee"] == PRICES[-1]
                     and not layouts[row["layout"]].case.group.startswith("filing-")]}


def native(layouts, joint, report, cards):
    if commitment(joint) != report["joint"] or commitment(cards) != joint["notes"]:
        raise ValueError("Signed replays require the original tasks and versioned notes")
    cases = report["rows"]
    positive = max((row for row in cases if row["depth"] == 2),
                   key=lambda row: acquisition(row, EARLY) - acquisition(row, "notice-4-wait"))
    negative = max((row for row in cases if row["depth"] is None),
                   key=lambda row: acquisition(row, EARLY) - acquisition(row, "notice-4-stale"))
    checks = [(positive, (EARLY, "notice-1-wait", "notice-3-wait")),
              (negative, (EARLY, "notice-1-stale", "notice-4-stale", "notice-4-wait"))]
    sources = {row["id"]: row for row in joint["rows"]}
    public = billing.load(TRANSFER_TASKS)
    tasks = {task["id"]: task for task in public["tasks"]}

    def signed(root, dialect):
        for index, (expected, names) in enumerate(checks):
            source = sources[expected["id"]]
            case = layouts[source["layout"]]
            directory = root / f"{dialect}-{index}"
            labels = (*names, *(name + "-passive" for name in names))
            with Wire(directory, f"notice-{dialect}-{index}", dialect, provision(directory), response_timeout=60) as wire:
                observed = simulate(case, source, source, cards, {}, wire=wire, selected=names)
            match = {key: {label: expected[key][label] for label in labels} for key in ("summary", "receipts", "decisions")}
            if observed != {"entry_credit": expected["entry_credit"], **match}:
                raise ValueError("A signed execution did not reproduce the notice study")

            arm = EARLY if index == 0 else "notice-4-stale"
            at = 0 if index == 0 else ARRIVALS[-1]
            probes = {turn: history for turn, history, _ in expected["receipts"][arm]}
            plan = [(step[0], probes.get(turn, -1)) for turn, step in enumerate(expected["decisions"][arm])]
            directory = root / f"{dialect}-public-{index}"
            with Wire(directory, f"notice-public-{dialect}-{index}", dialect,
                      provision(directory), response_timeout=60) as wire:
                score, events = play_plan(case, source, tasks[source["id"]], public["interface"],
                                          plan, notice_at=at, wire=wire)
            receipts = [[e["round"], *e["receipt"][-2:]] for e in events if e["type"] == "receipt"]
            versions = [(e["round"], e["version"]) for e in events if e["type"] == "notice"]
            if ({k: score[k] for k in SETTLEMENT_KEYS} != expected["summary"][arm]
                    or receipts != expected["receipts"][arm] or versions != [(0, "archived"), (at, "current")]):
                raise ValueError("The signed public protocol differs from the frozen notice trace")

    with TemporaryDirectory(prefix="release-notice-") as scratch, ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(signed, Path(scratch), dialect) for dialect in DIALECTS]
        for job in jobs:
            job.result()
    return {"joint": report["joint"], "selection": report["selection"], "dialects": list(DIALECTS),
            "confirmed": [{"id": row["id"], "arms": list(names)} for row, names in checks],
            "public_protocol": [{"id": positive["id"], "arm": EARLY}, {"id": negative["id"], "arm": "notice-4-stale"}]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--layout")
    modes.add_argument("--assemble", action="store_true")
    modes.add_argument("--native", action="store_true")
    parser.add_argument("--cross-family", action="store_true")
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    layouts = transfer_fixtures()
    joint = cross_family_reference(layouts) if args.cross_family else billing.load(TRANSFER_JOINT)
    if joint["manifest"] != commitment(billing.load(TRANSFER_MANIFEST)):
        raise ValueError("The joint study does not refer to the public benchmark version")
    cards = billing.load(BALANCED_OUT)["cards"]
    output = CROSS_FAMILY if args.cross_family else OUT
    if args.native:
        result = native(layouts, joint, billing.load(output), cards)
        save_or_check(CROSS_FAMILY_NATIVE if args.cross_family else NATIVE, result, args.record)
        print(encode(result))
    else:
        result = panel(layouts, joint, cards, layout=args.layout, assemble=args.assemble, record=args.record,
                       cross_family=args.cross_family)
        if args.assemble:
            save_or_check(output, result, args.record)
        print(encode({"scopes": result["scopes"], "selection": result["selection"]}))
