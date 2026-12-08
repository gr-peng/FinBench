"""An isolated JSON-RPC quote authority backed by a durable financial worker."""

import argparse
import json
import os
import re
import sqlite3
import sys
from contextlib import closing
from contextvars import ContextVar
from copy import copy, deepcopy
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from financial_async_commit import TOOL, Attempt
from financial_choice_budget import BUDGET_CONTROLLERS, HYBRID_STAGE, VerificationBudget
from financial_choice_budget import initialize as initialize_verification
from financial_choice_delegate import TICKET, ChoiceProofs, canonical_choices
from financial_choice_demand import Search
from financial_choice_exact_bundles import ExactBundles
from financial_choice_market import Market
from financial_choice_proof import (
    UNKNOWN,
    Certificate,
    Quote,
    corner_permission,
    interval_permission,
)
from financial_choice_retry import (
    RETRY_BRANCH_STAGES,
    RETRY_BUDGET_STAGES,
    RETRY_CONTROLLERS,
    RETRY_FUNDED,
    RETRY_LOCAL,
    RETRY_MENU_AGGREGATE_STAGES,
    RETRY_MENU_BUNDLE_SEARCH_STAGES,
    RETRY_MENU_BUNDLE_MINIMUM,
    RETRY_MENU_BUNDLE_TAIL,
    RETRY_MENU_STAGES,
    RETRY_TERMINAL_PLAN,
    RetryPlan,
)
from financial_choice_menu_plan import CoverageMenu
from financial_choice_schedule import SCHEDULES, ProtectedSchedule
from financial_choice_semantic_proof_vault import RETENTION_POLICIES, ProofVault
from financial_threshold_guard import GuardProvider
from finch_release_revalidation import encoding, sign, verify
from finch_symbolic_exposure import DiagramCapacity

MODES = ("joint", "joint_early", "joint_all", "interval", "corners", "complete_scope")
DEMAND_MODES = ("demand", "demand_fixed", "demand_fresh", "demand_agreement", "demand_fixed_fresh",
                "demand_fixed_agreement", "demand_fresh_agreement", "demand_fixed_fresh_agreement", "demand_prune")
STATES = ("queued", "committed", "action_changed", "evidence_incomplete", "superseded")
ACTIONS = ("coverage", "prepare", "submit", "poll", "execute")
DIALECTS = {
    "invoice": {action: action for action in ACTIONS},
    "allocation": dict(zip(ACTIONS, ("capacity", "stage", "add", "status", "settle"), strict=True)),
}


def freeze(value):
    """Recover the internal tuple envelope after a JSON array round trip."""
    return tuple(freeze(entry) for entry in value) if isinstance(value, list) else value


def load_private(root):
    return Ed25519PrivateKey.from_private_bytes((root / "authority.seed").read_bytes())


def provision(root):
    root.mkdir()
    key = Ed25519PrivateKey.generate()
    seed = key.private_bytes(serialization.Encoding.Raw, serialization.PrivateFormat.Raw,
                             serialization.NoEncryption())
    with os.fdopen(os.open(root / "authority.seed", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as secret:
        secret.write(seed)
    return key.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)


class Worker(GuardProvider):
    def __init__(self, path, quote, key, paid, *, mode, ordering, node_budget=50000, search_budget=4096,
                 procurement=None, delegation=None, verification_cap=None, retry_plan=None, reference_rates=None,
                 proof_vault=None):
        if mode not in (*MODES, *DEMAND_MODES) or ordering not in ("impact", "cheap", "listed"):
            raise ValueError("Unknown supplier policy")
        if type(node_budget) is not int or not 1 <= node_budget <= 50000:
            raise ValueError("Invalid configured proof memory bound")
        if type(search_budget) is not int or not 1 <= search_budget <= 50000:
            raise ValueError("Invalid configured conditional proof budget")
        super().__init__(path, quote, key, paid, strategy=mode)
        self.actions = quote.actions
        self.ordering = ordering
        self.node_budget = node_budget
        self.search_budget = search_budget
        self.certificate = None
        if mode not in DEMAND_MODES and mode not in ("interval", "corners"):
            try:
                self.certificate = Certificate(quote, max_nodes=node_budget)
            except DiagramCapacity:
                pass
        self.last_fee = 0
        self.last_state = ()
        self.proof_trace = {}
        if procurement is not None and mode not in DEMAND_MODES:
            raise ValueError("Premium evidence requires a conditional proof worker")
        self.market = Market(procurement, self) if procurement is not None else None
        self.market_status = "unused"
        self.purchase_context = ContextVar("purchase_context", default=None)
        self.semantic_prior = ContextVar("semantic_prior", default=None)
        self.semantic_alignment = ContextVar("semantic_alignment", default=None)
        self.semantic_history = ContextVar("semantic_history", default=None)
        self.proof_vault = proof_vault
        self.selection_context = ContextVar("selection_context", default=None)
        self.verification = ContextVar("verification_context", default=None)
        self.verification_cap = verification_cap
        self.mandate = None
        self.selection_stage = None
        if delegation is not None:
            permitted, stage = tuple(delegation["actions"]), delegation["stage"]
            if (mode not in DEMAND_MODES or not permitted or len(set(permitted)) != len(permitted)
                    or set(permitted) - set(self.actions)
                    or stage not in ("atomic", "free_only", "resume", *SCHEDULES, *BUDGET_CONTROLLERS, *RETRY_CONTROLLERS)):
                raise ValueError("Invalid application action mandate")
            self.mandate, self.selection_stage = permitted, stage
        if self.market is not None and self.market.catalogue_history is not None and self.selection_stage != RETRY_MENU_BUNDLE_MINIMUM:
            raise ValueError("Historical catalogue commitments require the certified terminal planner")
        budget_stages = (*BUDGET_CONTROLLERS, *RETRY_CONTROLLERS)
        if verification_cap is not None:
            if (type(verification_cap) is not int or verification_cap < 0 or self.market is None or self.mandate is None
                    or self.selection_stage not in budget_stages):
                raise ValueError("Invalid shared verification budget or controller")
        elif self.mandate is not None and self.selection_stage in budget_stages:
            raise ValueError("A budget-aware controller needs a declared total ceiling")
        retry_stage = self.mandate is not None and self.selection_stage in RETRY_CONTROLLERS
        if retry_stage != (retry_plan is not None):
            raise ValueError("Retry controllers require an application retry plan")
        self.retry_plan = RetryPlan.parse(retry_plan, verification_cap) if retry_stage else None
        self.reference_rates = self.validate_rates(reference_rates if reference_rates is not None else paid)
        self.menu = ContextVar("coverage_menu", default=None)

    def authorize(self, db, scope):
        state = tuple(int(self.read_matches(db, role)) for role in self.offer.required)
        actual = self.offer.prices(state)
        requested = self.selection_context.get()
        if requested is not None:
            if self.mandate is None or not requested or set(requested) - set(self.mandate):
                raise ValueError("Action request exceeds the application's registered mandate")
            preferred = min(requested, key=actual.__getitem__)
            accepted = canonical_choices(requested, preferred)
            body = (TICKET, *scope.fields(), preferred, accepted)
            return body, sign(self.key, body)
        best = min(actual, key=actual.__getitem__)
        body = ("tool-action/v1", *scope.fields(), best)
        if self.mandate is not None and best not in self.mandate:
            raise ValueError("The preferred quote is outside the registered mandate")
        return body, sign(self.key, body)

    def prepare(self, identity, *, choices=None):
        if choices is not None and (not isinstance(choices, tuple) or any(type(name) is not str for name in choices)):
            raise ValueError("Expected a list of authorized action names")
        if self.retry_plan is not None:
            self.retry_plan.index(identity)
        context = self.selection_context.set(choices)
        try:
            return super().prepare(identity)
        finally:
            self.selection_context.reset(context)

    def decode_authorization(self, ticket):
        if ticket[0][0] != TICKET:
            decoded = super().decode_authorization(ticket)
            if self.mandate is not None and decoded[3] not in self.mandate:
                raise ValueError("Fixed action exceeds the application's mandate")
            return decoded
        snapshot, request, quote, action, choices = verify(self.key, ticket, TICKET, TOOL)
        if (self.mandate is None or canonical_choices(choices, action) != choices
                or set(choices) - set(self.mandate)):
            raise ValueError("Signed alternatives exceed the application's mandate")
        return snapshot, request, quote, action, choices

    def store_authorization(self, db, identity, choices):
        if self.mandate is None:
            return super().store_authorization(db, identity, choices)
        db.execute("INSERT INTO job_choices VALUES (?,?)", (identity, encoding(choices)))

    def choices(self, db, identity):
        row = db.execute("SELECT choices FROM job_choices WHERE attempt=?", (identity,)).fetchone()
        if row is None:
            raise ValueError("The job has no stored action mandate")
        return tuple(json.loads(row[0]))

    def ordered_roles(self, rates):
        if self.ordering == "impact":
            influence = {role: sum(tier.weights[i] + int(role in tier.mandatory) * tier.floor
                                   for offer in self.offer.choices for tier in offer.tiers)
                         for i, role in enumerate(self.offer.required)}
            return sorted(rates, key=lambda role: (-Fraction(influence[role], rates[role]), rates[role], role))
        if self.ordering == "cheap":
            return sorted(rates, key=lambda role: (rates[role], role))
        return [role for role in self.offer.required if role in rates]

    def evaluate_action(self, db, identity, action):
        if self.verification_cap is None:
            return self.evaluate_selection(db, identity, action)
        attempt_cap, future = None, 0
        if self.retry_plan is not None:
            self.retry_plan.check_predecessors(db, identity)
            attempt_cap, future = self.retry_plan.limits(identity)
        funded = self.retry_plan is not None and self.selection_stage in RETRY_FUNDED
        reserve = future if funded else 0
        shadow_budget = self.selection_stage in RETRY_BUDGET_STAGES
        tariff_budget = self.selection_stage in RETRY_MENU_STAGES
        reservations = self.market.reservations if self.market is not None else None
        shared_premiums = reservations.paid_cash(db) if reservations is not None else 0
        semantic = self.market.semantic if self.market is not None else None
        budget = VerificationBudget.open(db, identity, self.verification_cap, attempt_cap=attempt_cap, future_reserve=reserve,
                                         reference_budget=shadow_budget, tariff_budget=tariff_budget,
                                         aggregate_budget=self.selection_stage in RETRY_MENU_AGGREGATE_STAGES,
                                         shared_premiums=shared_premiums,
                                         prior_semantic=semantic.cash_spent(db) if semantic is not None else 0)
        if funded and budget.remaining < attempt_cap + future:
            raise ValueError("The durable balance no longer covers the committed attempt limits")
        menu = None
        if tariff_budget:
            signed = self.coverage(db)
            live = self.check_coverage(db, signed)
            menu = CoverageMenu.compare(self.reference_rates, live)
            db.execute("INSERT INTO verification_menus VALUES (?,?,?)", (identity, signed[0][-2], menu.status))
        context = self.verification.set(budget)
        menu_context = self.menu.set(menu)
        try:
            result = self.evaluate_selection(db, identity, action)
            if shadow_budget:
                reads = db.execute("SELECT role,fee FROM verification_reads WHERE attempt=? ORDER BY seq", (identity,)).fetchall()
                self.last_reads = tuple(role for role, _ in reads)
                self.last_fee = sum(fee for _, fee in reads)
            return result
        finally:
            self.menu.reset(menu_context)
            self.verification.reset(context)

    def planning_rates(self, db):
        menu = self.menu.get()
        return menu.reference if menu is not None else self.check_coverage(db, self.coverage(db))

    def billed_read(self, db, role, rates, *, supplemental=False, exploratory=False, terminal=False, lane=None):
        billing = self.verification.get()
        menu = self.menu.get()
        cash_fee = menu.live[role] if menu is not None else None
        if billing is not None and not billing.read(role, rates[role], supplemental=supplemental,
                                                    exploratory=exploratory, terminal=terminal,
                                                    cash_fee=cash_fee, lane=lane):
            return None
        return int(self.read_matches(db, role))

    def bundle_reference_worlds(self, db, identity, action, worlds, *, prefix=None, tail=None):
        """Replay the two incumbent policies in rolled-back, hypothetical worlds."""
        budget = self.verification.get()
        menu = self.menu.get()
        shadow = copy(self)
        shadow.market = copy(self.market)
        shadow.market.worker = shadow
        shadow.verification = ContextVar("simulated_verification")
        shadow.menu = ContextVar("simulated_menu")
        position = {role: i for i, role in enumerate(self.offer.required)}
        masks = []
        incumbents = ((RETRY_TERMINAL_PLAN, None), (RETRY_MENU_BUNDLE_TAIL, menu))
        for stage, coverage in incumbents:
            if tail is not None and stage == RETRY_TERMINAL_PLAN:
                masks.append(0)  # The original continuation has already returned without an effect.
                continue
            shadow.selection_stage = stage
            shadow.menu.set(coverage)
            shadow.planning_rates = lambda db: menu.reference
            mask = 0
            for i, world in enumerate(worlds):
                escrow = copy(budget)
                if coverage is None:
                    escrow.tariff_budget = False
                    escrow.rebates = escrow.terminal_cash = 0
                shadow.verification.set(escrow)
                shadow.read_matches = lambda conn, role: world[position[role]]
                shadow.proof_trace = {}
                db.execute("SAVEPOINT bundle_shadow")
                try:
                    if tail is not None:
                        catalogue, products, choices, visible = tail
                        selected, _, _ = shadow.market.tail_aggregate(
                            db, identity, catalogue, products, choices, list(visible), position, escrow,
                        )
                        permitted = selected is not None
                    elif prefix is None:
                        permitted, _, _ = shadow.evaluate_selection(db, identity, action)
                    else:
                        receipt, choices, visible, supplement = prefix
                        permitted, *_ = shadow.market.buy_choices(
                            db, identity, receipt, choices, visible, supplement=deepcopy(supplement),
                        )
                    if permitted:
                        mask |= 1 << i
                finally:
                    db.execute("ROLLBACK TO bundle_shadow")
                    db.execute("RELEASE bundle_shadow")
            masks.append(mask)
        return tuple(masks)

    def execute_exact_bundle(self, db, identity, action, choices, *, visible=None, supplement=None, closing=False):
        coverage = self.menu.get()
        context = self.purchase_context.get()
        state = (UNKNOWN,) * len(self.offer.required) if visible is None else tuple(visible)
        if (coverage is None or coverage.status != "compatible" or context is None or self.market.allowed != ("aggregate",)
                or self.market.defer_aggregate
                or state.count(UNKNOWN) > 6 or identity != self.retry_plan.attempts[-1][0]):
            return None
        _, receipt = context
        authorized = self.market.authorization(db, identity, receipt)
        if authorized is None:
            return None
        catalogue, products = authorized
        budget = self.verification.get()
        paid_base, = db.execute(
            "SELECT coalesce(sum(fee),0) FROM verification_reads WHERE attempt=? AND kind='base'", (identity,),
        ).fetchone()
        bought = dict(db.execute("SELECT product,fee FROM evidence_spend WHERE attempt=?", (identity,)))
        caps = budget.cash_remaining, budget.attempt_cap - paid_base - sum(bought.values()), self.market.physical_premium(db)
        planner = ExactBundles(self.offer, choices, state, coverage.live, (p.body for p in products if p.name not in bought))
        prefix = None if visible is None or closing else (receipt, choices, state, supplement)
        tail = (catalogue, products, choices, state) if closing else None
        original, current = self.bundle_reference_worlds(db, identity, action, planner.worlds, prefix=prefix, tail=tail)
        required = original | current
        optimum = planner.best(caps, required)
        if optimum is None:
            return None
        performed = []
        positions = {role: i for i, role in enumerate(self.offer.required)}
        paid_facts = {role: state[i] for role, i in positions.items() if state[i] != UNKNOWN}
        before_count = len(paid_facts)
        observable = list(state)

        def observe(kind, name, roles, fee):
            if kind == "read":
                value = self.billed_read(db, name, coverage.live, supplemental=True, terminal=True)
                if value is None:
                    raise ValueError("Exact policy exceeded its signed read balance")
                observable[positions[name]] = paid_facts[name] = value
            else:
                budget.advance(fee)
                fresh = [role for role in roles if role not in paid_facts]
                paid_facts.update((role, int(self.read_matches(db, role))) for role in fresh)
                db.execute("INSERT INTO evidence_spend VALUES (?,?,?,?,?,?,?)",
                           (identity, name, kind, catalogue, fee, len(fresh), "exact"))
            performed.append((kind, name))
            return tuple(paid_facts[role] for role in roles)

        selected = planner.execute(caps, observe, required=required)
        self.last_state = tuple(observable)
        self.market_status = "current"
        self.proof_trace.update(exact_bundle_worlds=len(planner.worlds), exact_bundle_original=original.bit_count(),
                                exact_bundle_latest=current.bit_count(), exact_bundle_protected=required.bit_count(),
                                exact_bundle_moves=performed)
        if visible is not None:
            self.proof_trace["exact_bundle_paid_prefix_roles"] = before_count
        if closing:
            self.proof_trace.update(exact_bundle_checkpoint="before_tail", exact_bundle_reachable=optimum[0].bit_count())
        return ((True if selected is not None else None), (selected if selected is not None else action),
                len(paid_facts) - before_count)

    def evaluate_selection(self, db, identity, action):
        choices = self.choices(db, identity) if self.mandate is not None else (action,)
        if len(choices) == 1:
            return super().evaluate_action(db, identity, action)
        if self.selection_stage in RETRY_MENU_BUNDLE_SEARCH_STAGES:
            exact = self.execute_exact_bundle(db, identity, action, choices)
            if exact is not None:
                return exact
        rates = self.planning_rates(db)
        state = [UNKNOWN] * len(self.offer.required)
        outcome, checked = self.on_demand(db, action, rates, state, self.ordered_roles(rates))
        if outcome is True:
            return True, action, checked
        proof = ChoiceProofs(self.offer, choices, self.search_budget)
        selection = proof.choose(self.last_state)
        if self.selection_stage == "resume" and selection.permitted is None:
            selection, extra = self.resume_reads(db, rates, selection, proof)
            checked += extra
        if selection.permitted is True:
            return True, selection.selected, checked
        if selection.permitted is False:
            return False, action, checked
        supplement = None
        if self.selection_stage in (*SCHEDULES, *BUDGET_CONTROLLERS[1:], RETRY_LOCAL, *RETRY_FUNDED):
            schedule = self.selection_stage if self.selection_stage in SCHEDULES else "isolate_cover"
            schedule = {"budget_partial": "isolate_late", "budget_branch": "isolate_branch",
                        HYBRID_STAGE: "isolate_branch"}.get(self.selection_stage, schedule)
            if self.selection_stage in RETRY_BRANCH_STAGES:
                schedule = "isolate_branch"
            supplement = ProtectedSchedule(self.offer, choices, rates, self.ordered_roles(rates),
                                           schedule, self.search_budget)
            if self.selection_stage == "isolate_front":
                selected = supplement.probe(self.last_state, lambda role: self.read_matches(db, role))
                if selected is not None:
                    return True, selected, checked + self.account_supplement(supplement)
        if self.selection_stage == "free_only":
            paid = (action,)
            if outcome is not None:
                return outcome, action, checked
        else:
            paid = choices
        context = self.purchase_context.get()
        if self.market is None or context is None:
            return selection.permitted, action, checked + self.account_supplement(supplement)
        attempt, receipt = context
        permitted, selected, extra = self.purchase(db, attempt, receipt, paid, supplement=supplement)
        if permitted is True and selected not in choices:
            raise ValueError("Proof selected an action outside the staged alternatives")
        return permitted, selected, checked + extra + self.account_supplement(supplement)

    def account_supplement(self, supplement):
        if supplement is None:
            return 0
        self.last_reads = (*self.last_reads, *supplement.observations)
        self.last_fee += supplement.fee
        self.proof_trace.update(supplement.work)
        if self.verification_cap is not None:
            self.proof_trace["supplement_budget_blocks"] = supplement.budget_blocks
        return len(supplement.observations)

    def resume_reads(self, db, rates, selection, proof):
        positions = {role: i for i, role in enumerate(self.offer.required)}
        state = list(self.last_state)
        remaining = [role for role in self.ordered_roles(rates) if state[positions[role]] == UNKNOWN]
        read = []
        while remaining and selection.permitted is None:
            role = remaining[0]
            pair = selection.proof
            if pair.adverse is not None and pair.acceptable is not None:
                different = pair.adverse ^ pair.acceptable
                useful = [name for name in remaining if different & (1 << positions[name])]
                if useful:
                    role = min(useful, key=rates.__getitem__)
            remaining.remove(role)
            state[positions[role]] = int(self.read_matches(db, role))
            read.append(role)
            selection = proof.choose(state)
        self.last_state = tuple(state)
        self.last_reads = (*self.last_reads, *read)
        self.last_fee += sum(rates[role] for role in read)
        self.proof_trace["resumed_reads"] = len(read)
        self.proof_trace["selection_visits"] = proof.visits
        return selection, len(read)

    def purchase(self, db, attempt, receipt, actions, *, supplement=None):
        outcome, selected, self.last_state, extra, self.market_status, market_work = self.market.buy(
            db, attempt, receipt, actions, self.last_state, supplement=supplement)
        self.proof_trace.update({f"market_{key}": value for key, value in market_work.items()})
        return outcome, selected, extra

    def action_allowed(self, db, action, *, short_circuit):
        rates = self.planning_rates(db)
        state = [UNKNOWN] * len(self.offer.required)
        reads = []
        policy = self.strategy
        if policy == "complete_scope" and len(rates) != len(self.offer.required):
            return None, 0
        order = self.ordered_roles(rates)

        if policy in DEMAND_MODES:
            outcome, checked = self.on_demand(db, action, rates, state, order)
            context = self.purchase_context.get()
            if outcome is not None or self.market is None or context is None:
                return outcome, checked
            attempt, receipt = context
            outcome, _, extra = self.purchase(db, attempt, receipt, (action,))
            return outcome, checked + extra

        projection = None
        exact = self.certificate
        if policy == "joint" and exact is not None:
            try:
                projection = exact.decidable(action, tuple(order))
            except DiagramCapacity:
                exact = None

        def result():
            if policy == "interval" or (exact is None and policy != "corners"):
                return interval_permission(self.offer, action, state)
            if policy == "corners":
                return corner_permission(self.offer, action, state)
            return exact.permission(action, state)

        for role in order:
            if policy not in ("joint_all", "complete_scope") and result() is not None:
                break
            if projection is not None and not exact.feasible(projection, state):
                break
            index = self.offer.required.index(role)
            state[index] = int(self.read_matches(db, role))
            reads.append(role)
        self.last_reads = tuple(reads)
        self.last_fee = sum(rates[role] for role in reads)
        self.last_state = tuple(state)
        return result(), len(reads)

    def on_demand(self, db, action, rates, state, order):
        settings = self.strategy.split("_")
        solver = Search(self.offer, action, budget=self.search_budget, reuse="fresh" not in settings)
        role_index = {role: i for i, role in enumerate(self.offer.required)}
        read, guided, pruned = [], 0, 0
        while True:
            result = interval_permission(self.offer, action, state)
            if result is not None:
                break
            judgement = solver.decide(state, allowance=64 if order else None)
            result = judgement.permitted
            if result is not None or not order:
                break
            chosen = order[0]
            if judgement.adverse is not None and judgement.acceptable is not None:
                difference = judgement.adverse ^ judgement.acceptable
                informative = [role for role in order if difference & (1 << role_index[role])]
                if informative and "fixed" not in settings:
                    chosen = min(informative, key=rates.__getitem__)
                    guided += 1
                elif not informative and "agreement" in settings:
                    break
                elif not informative and "prune" in settings and solver.no_value(state, order, judgement):
                    pruned = 1
                    break
            order.remove(chosen)
            value = self.billed_read(db, chosen, rates)
            if value is None:
                break
            state[role_index[chosen]] = value
            read.append(chosen)
        self.last_reads = tuple(read)
        self.last_fee = sum(rates[role] for role in read)
        self.last_state = tuple(state)
        self.proof_trace = {"visits": solver.visited, "reused": solver.reused, "exhaustions": solver.exhaustions,
                            "guided_reads": guided}
        if "prune" in settings:
            self.proof_trace["proved_no_value"] = pruned
        return result, len(read)

    def after_effect(self, interrupt):
        if interrupt == "before_commit":
            os._exit(73)
        super().after_effect(interrupt)

    def execute(self, identity, *, interrupt=False, market_offer=None, semantic_proof=None, semantic_alignment=None,
                semantic_history=None):
        context = self.purchase_context.set((identity, market_offer))
        previous = self.semantic_prior.set(semantic_proof)
        alignment = self.semantic_alignment.set(semantic_alignment)
        history = self.semantic_history.set(semantic_history)
        self.market_status = "unused"
        try:
            return super().execute(identity, interrupt=interrupt)
        finally:
            self.purchase_context.reset(context)
            self.semantic_prior.reset(previous)
            self.semantic_alignment.reset(alignment)
            self.semantic_history.reset(history)


class Authority:
    def __init__(self, root, supplier, dialect, vault_entries=None, vault_policy="fifo"):
        self.root, self.supplier, self.dialect = root, supplier, dialect
        self.methods = DIALECTS[dialect]
        self.operations = {operation: semantic for semantic, operation in self.methods.items()}
        self.key = load_private(root)
        seed = self.key.private_bytes(serialization.Encoding.Raw, serialization.PrivateFormat.Raw,
                                      serialization.NoEncryption())
        self.queue_key = sha256(b"financial-queue-ticket/v1\0" + seed).digest()
        self.proof_vault = ProofVault(root / ".semantic-proofs.db", self.queue_key, vault_entries, vault_policy)
        self.cache = {}

    def case_path(self, case):
        if not isinstance(case, str) or not re.fullmatch(r"[a-z0-9-]{1,70}", case):
            raise ValueError("Invalid registered case name")
        return self.root / f"{case}.db"

    def worker(self, case):
        if case not in self.cache:
            path = self.case_path(case)
            if not path.exists():
                raise ValueError("Unknown supplier case")
            with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)) as db:
                config, = db.execute("SELECT body FROM tool_descriptor").fetchone()
            config = json.loads(config)
            self.cache[case] = Worker(path, Quote.from_json(config["quote"]), self.queue_key,
                                      {}, mode=config["mode"], ordering=config["ordering"],
                                      node_budget=config["node_budget"], search_budget=config.get("search_budget", 4096),
                                      procurement=config.get("procurement"), delegation=config.get("delegation"),
                                      verification_cap=config.get("verification_cap"), retry_plan=config.get("retry_plan"),
                                      reference_rates=config.get("reference_rates"), proof_vault=self.proof_vault)
        return self.cache[case]

    def register(self, params):
        case = params["case"]
        target = self.case_path(case)
        if target.exists():
            raise ValueError("Case is already registered")
        quote = Quote.from_json(params["quote"])
        nodes = params.get("node_budget", 50000)
        search = params.get("search_budget", 4096)
        procurement = params.get("procurement")
        delegation = params.get("delegation")
        verification_cap = params.get("verification_cap")
        retry_plan = params.get("retry_plan")
        tariff_budget = delegation is not None and delegation["stage"] in RETRY_MENU_STAGES
        reference_rates = params["rates"] if tariff_budget else None
        descriptor = encoding({key: params[key] for key in ("quote", "mode", "ordering")}
                              | {"node_budget": nodes, "search_budget": search, "procurement": procurement,
                                 "delegation": delegation, "verification_cap": verification_cap, "retry_plan": retry_plan,
                                 "reference_rates": reference_rates})
        with TemporaryDirectory(dir=self.root, prefix=".register-") as scratch:
            prepared = Path(scratch) / "case.db"
            worker = Worker(prepared, quote, self.queue_key, params["rates"], mode=params["mode"],
                            ordering=params["ordering"], node_budget=nodes, search_budget=search,
                            procurement=procurement, delegation=delegation, verification_cap=verification_cap,
                            retry_plan=retry_plan, reference_rates=reference_rates, proof_vault=self.proof_vault)
            worker.initialize(params["original"], params["original"][0])
            with closing(worker.connect()) as db:
                with worker.write(db):
                    db.execute("CREATE TABLE tool_descriptor (body BLOB NOT NULL)")
                    db.execute("INSERT INTO tool_descriptor VALUES (?)", (descriptor,))
                    if worker.market is not None:
                        worker.market.initialize(db, params["catalog"])
                    if worker.verification_cap is not None:
                        initialize_verification(db, tariff_budget=tariff_budget)
                    if worker.mandate is not None:
                        db.execute("CREATE TABLE job_choices (attempt TEXT PRIMARY KEY REFERENCES jobs(attempt), "
                                   "choices BLOB NOT NULL)")
                db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            try:
                os.link(prepared, target)
            except FileExistsError as error:
                raise ValueError("Case is already registered") from error
        worker.path = target
        self.cache[case] = worker

    def sign_message(self, request, case, kind, payload):
        body = {"request": request, "supplier": self.supplier, "case": case, "kind": kind, "payload": payload}
        return {"body": body, "signature": self.key.sign(encoding(body)).hex()}

    def semantic_receipt(self, worker, result, certificate, supplied):
        history = worker.market.semantic.proof_history or {}
        if "resolved_bytes" in history:
            decision = result.get("conditional_proof", {}).get("market_bundle_symbolic", {}).get("semantic_decision", {})
            already_resolved = decision.get("proof_issued") == "forwarded" and decision.get("archive_reference_used")
            reference = self.proof_vault.reference(certificate) if already_resolved and supplied else None
            known = reference is not None and type(supplied) is tuple and any(
                type(entry) is tuple and len(entry) == 2 and entry[0] == reference for entry in supplied
            )
            addresses = decision.get("archive_reference_reads", ()) if self.proof_vault.policy == "lru" else ()
            if self.proof_vault.policy == "verified" and decision.get("proof_reuse") == "reused":
                address = decision.get("archive_reference_address")
                if address is not None:
                    addresses = (address,)
            if known:
                self.proof_vault.observe(addresses)
            else:
                reference = self.proof_vault.publish(certificate, addresses=addresses)
            if reference is not None:
                result["semantic_reference"] = reference
                if not known:
                    result["semantic_reference_scope"] = certificate[0][1:3]
                return
        result["semantic_proof"] = certificate

    def handle(self, method, params):
        case = params["case"]
        if method == "register":
            self.register(params)
            return {"quote": self.worker(case).quote}
        worker = self.worker(case)
        if method == "describe":
            codes = {state: state for state in STATES} if self.dialect == "invoice" else dict(zip(
                STATES, (10, 99, 41, 42, 67), strict=True))
            return {"quote": worker.quote, "methods": self.methods, "codes": codes,
                    "phase_field": "status" if self.dialect == "invoice" else "phase"}
        if method == "publish":
            worker.publish(params["updates"])
            return {"quote": worker.quote}
        if method == "set_coverage":
            worker.reconfigure(params["rates"])
            return {"quote": worker.quote}
        if method == "revise_catalog" and worker.market is not None:
            worker.market.revise(params["catalog"])
            return {"quote": worker.quote}
        if method == "catalogue_publication" and worker.market is not None:
            return {"quote": worker.quote, **worker.market.publication()}
        if method == "market_offer" and worker.market is not None:
            return {"quote": worker.quote, "attempt": params["attempt"],
                    "offer": worker.market.advertised(params["attempt"])}
        if worker.market is not None and worker.market.reservations is not None:
            reservations = worker.market.reservations
            if method == "reservation_offer":
                return {"quote": worker.quote, "offer": reservations.advertised()}
            if method == "reserve_evidence":
                receipts = reservations.purchase(freeze(params["offer"]), freeze(params["products"]))
                return {"quote": worker.quote, "receipts": receipts}
            if method == "reservation_status":
                return {"quote": worker.quote, "reservations": reservations.status()}
            if method == "catalogue_check_offer":
                return {"quote": worker.quote, "offer": reservations.release_advertised()}
            if method == "check_catalogue_release":
                return {"quote": worker.quote, "receipt": reservations.check_release(freeze(params["offer"]))}
            if method == "catalogue_release_signal_offers":
                return {"quote": worker.quote, "offers": reservations.signal_offers()}
            if method == "read_catalogue_release_signal":
                return {"quote": worker.quote, "receipt": reservations.read_signal(params["name"], freeze(params["offer"]))}
        if method == "audit_coverage":
            with closing(worker.connect()) as db, worker.write(db):
                try:
                    worker.check_coverage(db, freeze(params["receipt"]))
                except ValueError:
                    return {"quote": worker.quote, "current": False}
            return {"quote": worker.quote, "current": True}

        operation = self.operations.get(method)
        if operation == "coverage":
            return {"quote": worker.quote, "coverage": worker.advertise()}
        identity = params["attempt"]
        history = None
        if operation == "prepare":
            attempt = worker.prepare(identity, choices=freeze(params.get("choices")))
            _, _, _, preferred, choices = worker.decode_authorization(attempt.ticket)
            return {"quote": worker.quote, "attempt": identity, "ticket": attempt.ticket,
                    "digest": attempt.digest, "action": preferred, "choices": choices}
        if operation == "submit":
            ticket = Attempt(identity, freeze(params["ticket"]))
            envelope = worker.submit(ticket)
        elif operation == "poll":
            envelope = worker.poll(identity)
        elif operation == "execute":
            fault = params.get("fault")
            if fault not in (None, "before_commit", "after_commit"):
                raise ValueError("Unknown benchmark interruption")
            worker.last_fee, worker.last_reads, worker.last_state = 0, (), ()
            worker.proof_trace = {}
            history = freeze(params.get("semantic_history"))
            envelope = worker.execute(identity, interrupt=fault if fault == "before_commit" else False,
                                      market_offer=freeze(params.get("market_offer")),
                                      semantic_proof=freeze(params.get("semantic_proof")),
                                      semantic_alignment=params.get("semantic_alignment"),
                                      semantic_history=history)
            if fault == "after_commit":
                os._exit(74)
        else:
            raise ValueError("Unknown tool operation")
        if envelope is None:
            return {"quote": worker.quote, "attempt": identity, "available": False}
        body, _ = envelope
        _, _, _, _, digest, state, action, winner, checks = body
        result = {"quote": worker.quote, "attempt": identity, "digest": digest, "action": action,
                  "winner": winner, "checks": checks, "available": True}
        if self.dialect == "invoice":
            result["status"] = state
        else:
            result["phase"] = (10, 99, 41, 42, 67)[STATES.index(state)]
        if operation == "execute":
            result.update(reads=worker.last_reads, fee=worker.last_fee, observation=worker.last_state)
            if worker.proof_trace:
                result["conditional_proof"] = worker.proof_trace
        if worker.market is not None:
            result["purchases"] = worker.market.charges(identity)
            if worker.market.tracks_reference:
                result["reference_purchases"] = worker.market.reference_charges(identity)
            if worker.market.tracks_reference_budget:
                result["reference_supplement_fee"] = worker.market.reference_read_fee(identity)
            if worker.selection_stage in RETRY_MENU_AGGREGATE_STAGES:
                result["aggregate_advance"], result["aggregate_reused"] = worker.market.aggregate_receipts(identity)
            result["market_status"] = worker.market_status if operation == "execute" else "receipt_only"
            summaries = worker.market.summaries(identity)
            if summaries:
                result["summaries"] = summaries
        if worker.mandate is not None:
            with closing(worker.connect()) as db:
                result["choices"] = worker.choices(db, identity)
                posted = db.execute("SELECT action FROM effects WHERE attempt=?", (identity,)).fetchone()
            result["posted_action"] = posted[0] if posted else None
        if worker.verification_cap is not None:
            with closing(worker.connect()) as db:
                result["verification_debits"] = db.execute(
                    "SELECT role,kind,fee FROM verification_reads WHERE attempt=? ORDER BY seq", (identity,)).fetchall()
                if worker.market.semantic is not None:
                    result["semantic_observations"] = worker.market.semantic.charges(db, identity)
                    certificate = worker.market.semantic.receipt(db, identity)
                    if certificate is not None:
                        self.semantic_receipt(worker, result, certificate, history)
                if worker.selection_stage in RETRY_MENU_STAGES:
                    result["reference_tariffs"] = db.execute(
                        "SELECT seq,delta FROM verification_tariffs WHERE attempt=? ORDER BY seq", (identity,)
                    ).fetchall()
                    result["reference_menu"] = db.execute(
                        "SELECT lease,status FROM verification_menus WHERE attempt=?", (identity,)
                    ).fetchone()
            result["verification_cap"] = worker.verification_cap
        if worker.retry_plan is not None:
            result["retry_limits"] = worker.retry_plan.offer_terms(identity)
        return result


def serve(authority):
    for line in sys.stdin:
        message = {}
        try:
            message = json.loads(line)
            if message["jsonrpc"] != "2.0":
                raise ValueError("Unsupported protocol")
            method, params = message["method"], message["params"]
            payload = authority.handle(method, params)
            reply = {"result": authority.sign_message(message["id"], params["case"], method, payload)}
        except (ValueError, KeyError, TypeError, FileNotFoundError) as error:
            reply = {"error": {"code": -32602, "message": str(error)}}
        print(json.dumps({"jsonrpc": "2.0", "id": message.get("id"), **reply}, allow_nan=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--supplier", required=True)
    parser.add_argument("--dialect", choices=DIALECTS, required=True)
    parser.add_argument("--vault-entries", type=int)
    parser.add_argument("--vault-policy", choices=RETENTION_POLICIES, default="fifo")
    args = parser.parse_args()
    serve(Authority(args.root, args.supplier, args.dialect, args.vault_entries, args.vault_policy))
