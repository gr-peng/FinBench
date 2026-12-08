"""Metered evidence products whose observations and charges share the effect transaction."""

import json
from contextlib import closing
from copy import deepcopy
from dataclasses import dataclass
from fractions import Fraction
from functools import cache

from financial_choice_aggregate_plan import aggregate_advance
from financial_choice_branch_policy import BranchOrders, branch_weights
from financial_choice_bundle_symbolic import SymbolicBundles
from financial_choice_catalog_migration import (
    HistoricalSemanticsChanged,
    MissingHistoricalPrefix,
    certify_proposal,
    diagnose_limit,
    historical_support,
    migrate,
    product_policy,
    same_semantics,
    validate_role_bridge,
)
from financial_choice_catalog_screening import screen_migration
from financial_choice_budget import (
    BRANCH_STAGES,
    DEFERRED_STAGE,
    RELEASE_STAGES,
    reserve_bound,
)
from financial_choice_delegate import ChoiceProofs, TierSummaries, certify_opaque
from financial_choice_demand import Search
from financial_choice_menu_plan import capacity_seed, exact_menu_policy, verified_probes
from financial_choice_overlap import (
    ReferenceContinuation,
    ReferenceNeed,
    ReferenceVeto,
    prove_lazy_overlap,
    prove_overlap,
)
from financial_choice_possible_plan import PossibleCertificate
from financial_choice_proof import UNKNOWN, Quote, interval_permission
from financial_choice_reservation_ledger import CatalogueReservations
from financial_choice_retry import (
    RETRY_AUGMENTED,
    RETRY_BUDGET_STAGES,
    RETRY_CARRY_STAGES,
    RETRY_EXPLORATION_STAGES,
    RETRY_FUNDED,
    RETRY_LAZY_OVERLAP,
    RETRY_LOCAL,
    RETRY_MENU_AGGREGATE_STAGES,
    RETRY_MENU_BUNDLE_MINIMUM,
    RETRY_MENU_BUNDLE_SEARCH_STAGES,
    RETRY_MENU_BUNDLE_SYMBOLIC_STAGES,
    RETRY_MENU_BUNDLE_TAIL,
    RETRY_MENU_EARLY,
    RETRY_MENU_EXACT,
    RETRY_MENU_IDENTITY,
    RETRY_MENU_RECOVER,
    RETRY_OVERLAP,
    RETRY_OVERLAP_STAGES,
    RETRY_REFERENCE_STAGES,
    RETRY_TERMINAL_STAGES,
)
from financial_choice_route_rank import RouteFeatures, route_rank, weight_vector
from financial_choice_semantic_proof_archive import (
    DOMINANCE, TRANSPORT, behavioral_scope, dominance_bound, issue, issue_dominance, issue_transport, lookup_archive, previous_bound,
    proof_scope, transport_bound,
)
from financial_choice_semantic_purchase import SemanticPurchase
from finch_release_revalidation import commitment, encoding, sign, verify
from finch_symbolic_exposure import DiagramCapacity

KINDS = ("single", "batch", "aggregate", "summary")
AGGREGATE = "aggregate"
SUMMARY = "summary"


class UnseenSupplement(Exception):
    """A hypothetical protected read requires another replay branch."""


@dataclass(frozen=True)
class Product:
    name: str
    kind: str
    roles: tuple[str, ...]
    fee: int

    @property
    def body(self):
        return self.name, self.kind, self.roles, self.fee


class Market:
    """Read authority-owned terms, enforce a fixed spending mandate and record each use."""

    def __init__(self, configuration, worker):
        self.worker = worker
        self.cap = configuration["cap"]
        self.allowed = tuple(configuration["allowed"])
        self.rank = configuration["rank"]
        self.aggregate_hint = configuration.get("aggregate_hint")
        self.defer_aggregate = configuration.get("defer_aggregate", False)
        policy = configuration.get("symbolic_rank")
        self.symbolic_rank = None
        if policy is not None:
            limit = policy.get("limit") if isinstance(policy, dict) else None
            if type(limit) is not int or not 1 <= limit <= 16:
                raise ValueError("Invalid symbolic route limit")
            self.symbolic_rank = limit, weight_vector(policy.get("weights"))
        branch = configuration.get("symbolic_branch")
        self.symbolic_branch = None
        if branch is not None:
            if self.symbolic_rank is not None:
                raise ValueError("Contingent ranking needs the full fixed-policy reference")
            if branch == {"exhaustive": True}:
                self.symbolic_branch = (None, None)
            else:
                limit = branch.get("limit") if isinstance(branch, dict) else None
                if type(limit) is not int or not 1 <= limit <= 16:
                    raise ValueError("Invalid contingent policy limit")
                self.symbolic_branch = (limit, branch_weights(branch.get("weights")))
        history = configuration.get("catalogue_history")
        self.catalogue_history = None
        self.historical_quote = None
        self.historical_actions = None
        self.role_bridge = None
        self.semantic = None
        if history is not None:
            if (not isinstance(history, dict)
                    or not {"cap", "prefix", "policies"} <= history.keys() <= {
                        "cap", "prefix", "policies", "diagnose", "proposal", "screen_exact", "counterfactual_prefix",
                        "prefix_recovery", "current_prefix", "source_quote", "source_actions", "source_catalogue", "role_bridge",
                        "universal_semantics", "semantic_uncertainty"
                    }
                    or ("proposal" in history and not isinstance(history["proposal"], dict))
                    or type(history.get("screen_exact", False)) is not bool
                    or type(history.get("counterfactual_prefix", False)) is not bool
                    or type(history.get("universal_semantics", False)) is not bool
                    or history.get("prefix_recovery") not in (None, "reread", "bundle")
                    or ("current_prefix" in history and (
                        history.get("prefix_recovery") != "reread"
                        or not isinstance(history["current_prefix"], (tuple, list))
                        or any(type(role) is not str or role not in worker.offer.required for role in history["current_prefix"])
                        or len(set(history["current_prefix"])) != len(history["current_prefix"])
                    ))
                    or ("source_catalogue" in history and not isinstance(history["source_catalogue"], (tuple, list)))
                    or type(history["cap"]) is not int or history["cap"] < 0
                    or type(history.get("diagnose", False)) is not bool
                    or not isinstance(history["prefix"], (tuple, list))
                    or any(type(role) is not str for role in history["prefix"])
                    or len(set(history["prefix"])) != len(history["prefix"])
                    or not isinstance(history["policies"], (tuple, list))
                    or not history["policies"] or not self.defer_aggregate or self.symbolic_rank is not None):
                raise ValueError("Invalid historical catalogue commitment")
            if "source_quote" in history:
                try:
                    self.historical_quote = Quote.from_json(history["source_quote"])
                except (TypeError, KeyError, ValueError) as exc:
                    raise ValueError("Invalid archived quote semantics") from exc
                actions = history.get("source_actions", self.historical_quote.actions)
                if (not isinstance(actions, (list, tuple)) or not actions or any(type(a) is not str for a in actions)
                        or len(set(actions)) != len(actions) or set(actions) - set(self.historical_quote.actions)):
                    raise ValueError("Invalid archived action set")
                self.historical_actions = tuple(actions)
                if "role_bridge" in history:
                    if history.get("prefix_recovery"):
                        raise ValueError("Physical prefix recovery needs the original role names")
                    self.role_bridge = validate_role_bridge(self.historical_quote, worker.offer, history["role_bridge"])
                if "semantic_uncertainty" in history:
                    if self.role_bridge is not None or history.get("prefix_recovery") or history.get("universal_semantics"):
                        raise ValueError("A semantic purchase needs one unambiguous policy for the candidate set")
                    self.semantic = SemanticPurchase(self.historical_quote, worker.offer, history["semantic_uncertainty"],
                                                     configuration.get("semantic_truth"))
            elif {"source_actions", "source_catalogue", "role_bridge", "universal_semantics",
                  "semantic_uncertainty"} & history.keys():
                raise ValueError("Historical semantics must bind the archival inputs")
            if set(history["prefix"]) - set((self.historical_quote or worker.offer).required):
                raise ValueError("The historical prefix must refer to the archived fields")
            self.catalogue_history = history
        if "semantic_truth" in configuration and self.semantic is None:
            raise ValueError("A semantic finding needs an authorized candidate set")
        reservation_terms = configuration.get("catalogue_reservation")
        self.reservations = None
        if reservation_terms is not None:
            if self.catalogue_history is None:
                raise ValueError("Paid reservations require a historical catalogue commitment")
            self.reservations = CatalogueReservations(self, reservation_terms)
        if (type(self.cap) is not int or self.cap < 0 or not set(self.allowed) <= set(KINDS)
                or type(self.defer_aggregate) is not bool or (self.defer_aggregate and self.allowed != (AGGREGATE,))
                or self.rank not in ("witness", "scope", "cheapest", "proof")
                or (self.aggregate_hint is not None and (type(self.aggregate_hint) is not str or not self.aggregate_hint))):
            raise ValueError("Invalid procurement mandate")

    def products(self, terms, *, fields=None):
        allowed = set(self.worker.offer.required if fields is None else fields)
        entries = tuple(Product(name, kind, tuple(roles), price) for name, kind, roles, price in terms)
        if len({p.name for p in entries}) != len(entries):
            raise ValueError("Expected distinct product identifiers")
        for product in entries:
            roles = set(product.roles)
            if (type(product.name) is not str or not product.name or product.kind not in KINDS
                    or not roles or len(roles) != len(product.roles) or roles - allowed
                    or type(product.fee) is not int or product.fee <= 0
                    or (product.kind == "single" and len(roles) != 1)):
                raise ValueError("Invalid evidence product")
        return entries

    def historical_products(self, terms):
        return self.products(terms, fields=self.historical_quote.required if self.historical_quote is not None else None)

    def unbridged_semantics_change(self):
        return (self.historical_quote is not None and self.role_bridge is None and self.semantic is None
                and not same_semantics(self.historical_quote, self.worker.offer))

    def initialize(self, db, raw):
        terms = self.products(raw)
        if self.reservations is not None:
            self.reservations.validate_published(terms)
        db.execute("CREATE TABLE evidence_catalog (lease INTEGER NOT NULL, body BLOB NOT NULL)")
        db.execute("INSERT INTO evidence_catalog VALUES (0,?)", (encoding([p.body for p in terms]),))
        if self.catalogue_history is not None:
            archive = self.historical_products(self.catalogue_history["source_catalogue"]) if (
                "source_catalogue" in self.catalogue_history
            ) else self.historical_products([p.body for p in terms])
            models = {p.name: p for p in archive if p.kind == AGGREGATE}
            for policy in self.catalogue_history["policies"]:
                product_policy(policy, models, self.catalogue_history["cap"])
            db.execute("CREATE TABLE evidence_initial_catalogue (body BLOB NOT NULL)")
            db.execute("INSERT INTO evidence_initial_catalogue VALUES (?)", (encoding([p.body for p in archive]),))
        db.execute("""
            CREATE TABLE evidence_spend (
                attempt TEXT NOT NULL REFERENCES jobs(attempt), product TEXT NOT NULL, kind TEXT NOT NULL,
                catalog INTEGER NOT NULL, fee INTEGER NOT NULL, reads INTEGER NOT NULL, result TEXT NOT NULL,
                PRIMARY KEY (attempt, product)
            )
        """)
        if self.reservations is not None:
            self.reservations.initialize(db)
        if self.semantic is not None:
            self.semantic.initialize(db)
        if self.tracks_reference:
            db.execute("""
                CREATE TABLE evidence_reference (
                    attempt TEXT NOT NULL REFERENCES jobs(attempt), seq INTEGER NOT NULL,
                    product TEXT NOT NULL, catalog INTEGER NOT NULL, fee INTEGER NOT NULL CHECK(fee > 0),
                    reads INTEGER NOT NULL CHECK(reads > 0),
                    PRIMARY KEY (attempt, seq), UNIQUE (attempt, product)
                )
            """)
        if self.tracks_reference_budget:
            db.execute("""
                CREATE TABLE evidence_reference_reads (
                    attempt TEXT PRIMARY KEY REFERENCES jobs(attempt), fee INTEGER NOT NULL CHECK(fee > 0)
                )
            """)
        if self.worker.selection_stage in RETRY_MENU_AGGREGATE_STAGES:
            db.execute("""
                CREATE TABLE evidence_advances (
                    attempt TEXT PRIMARY KEY,
                    product TEXT NOT NULL,
                    fee INTEGER NOT NULL,
                    ordinary_room INTEGER NOT NULL,
                    premium_room INTEGER NOT NULL,
                    cash_room INTEGER NOT NULL,
                    ordinary_reserve INTEGER NOT NULL,
                    premium_reserve INTEGER NOT NULL,
                    cash_reserve INTEGER NOT NULL,
                    covered TEXT NOT NULL,
                    FOREIGN KEY (attempt, product) REFERENCES evidence_spend(attempt, product)
                )
            """)
            db.execute("""
                CREATE TABLE evidence_reused (
                    attempt TEXT NOT NULL,
                    seq INTEGER NOT NULL,
                    product TEXT NOT NULL,
                    catalog INTEGER NOT NULL,
                    fee INTEGER NOT NULL,
                    reads INTEGER NOT NULL,
                    result TEXT NOT NULL,
                    source TEXT NOT NULL,
                    PRIMARY KEY (attempt, seq),
                    UNIQUE (attempt, product),
                    FOREIGN KEY (attempt, source) REFERENCES evidence_spend(attempt, product)
                )
            """)
        if SUMMARY in self.allowed:
            db.execute("""
                CREATE TABLE evidence_summaries (
                    attempt TEXT NOT NULL, product TEXT NOT NULL, body BLOB NOT NULL,
                    PRIMARY KEY (attempt, product),
                    FOREIGN KEY (attempt, product) REFERENCES evidence_spend(attempt, product)
                )
            """)

    def revise(self, raw):
        terms = self.products(raw)
        if self.reservations is not None:
            self.reservations.validate_published(terms)
        worker = self.worker
        with closing(worker.connect()) as db, worker.write(db):
            worker.assert_lineage(db)
            db.execute("UPDATE evidence_catalog SET lease=lease+1, body=?", (encoding([p.body for p in terms]),))

    def publication(self):
        """The live catalogue before applying reservation entitlements."""
        with closing(self.worker.connect()) as db, self.worker.write(db):
            self.worker.assert_lineage(db)
            epoch, raw = db.execute("SELECT lease,body FROM evidence_catalog").fetchone()
            catalogue = json.loads(raw)
            return {"epoch": epoch, "digest": commitment(catalogue), "catalogue": catalogue}

    def scope(self, db, attempt):
        worker = self.worker
        deployment = worker.assert_lineage(db)
        row = worker.read_job(db, attempt)
        if row is None:
            raise ValueError("Register the attempt before requesting premium evidence")
        lease, _ = db.execute("SELECT lease, body FROM evidence_catalog").fetchone()
        coverage, = db.execute("SELECT lease FROM worker_coverage").fetchone()
        return ("price-catalog/v1", deployment, worker.quote, attempt, row[0], lease, coverage)

    def offer(self, db, attempt):
        scope = self.scope(db, attempt)
        stored, = db.execute("SELECT body FROM evidence_catalog").fetchone()
        published = self.products(json.loads(stored))
        effective = published if self.reservations is None else self.reservations.effective(db, published, scope[5])
        terms = tuple(p.body for p in effective)
        budget = (self.worker.verification_cap,) if self.worker.verification_cap is not None else ()
        retry = (self.worker.retry_plan.offer_terms(attempt),) if self.worker.retry_plan is not None else ()
        history = ()
        if self.catalogue_history is not None:
            initial, = db.execute("SELECT body FROM evidence_initial_catalogue").fetchone()
            history = (("catalogue-history/v1", commitment(json.loads(initial)), commitment(self.catalogue_history)),)
        cash = ()
        if self.reservations is not None and self.reservations.shared_cash:
            cash = (("reservation-cash/v1", self.worker.verification_cap, self.reservations.paid_cash(db)),)
        body = (*scope, self.cap, self.allowed, self.rank, *cash, *history, *budget, *retry, terms)
        return body, sign(self.worker.key, body)

    def advertised(self, attempt):
        with closing(self.worker.connect()) as db, self.worker.write(db):
            return self.offer(db, attempt)

    def authorization(self, db, attempt, receipt):
        if receipt is None:
            return None
        try:
            verify(self.worker.key, receipt, *self.scope(db, attempt))
        except (TypeError, ValueError):
            return None
        current = self.offer(db, attempt)
        if commitment(current) != commitment(receipt):
            return None
        return current[0][5], self.products(current[0][-1])

    def charges(self, attempt):
        with closing(self.worker.connect()) as db:
            return db.execute(
                "SELECT product,kind,catalog,fee,reads,result FROM evidence_spend WHERE attempt=? ORDER BY rowid",
                (attempt,),
            ).fetchall()

    @property
    def tracks_reference(self):
        return self.worker.retry_plan is not None and self.worker.selection_stage in RETRY_CARRY_STAGES

    @property
    def tracks_reference_budget(self):
        return self.tracks_reference and self.worker.selection_stage in RETRY_BUDGET_STAGES

    def reference_charges(self, attempt):
        with closing(self.worker.connect()) as db:
            return db.execute("""
                SELECT product, 'aggregate', catalog, fee, reads, 'opaque'
                FROM evidence_reference WHERE attempt=? ORDER BY seq
            """, (attempt,)).fetchall()

    def reference_read_fee(self, attempt):
        with closing(self.worker.connect()) as db:
            fee, = db.execute("SELECT coalesce(sum(fee),0) FROM evidence_reference_reads WHERE attempt=?", (attempt,)).fetchone()
            return fee

    def aggregate_receipts(self, attempt):
        with closing(self.worker.connect()) as db:
            advance = db.execute(
                "SELECT product,fee,ordinary_room,premium_room,cash_room,"
                "ordinary_reserve,premium_reserve,cash_reserve,covered FROM evidence_advances WHERE attempt=?", (attempt,),
            ).fetchone()
            if advance:
                advance = (*advance[:-1], json.loads(advance[-1]))
            reused = db.execute(
                "SELECT seq,product,catalog,fee,reads,result,source FROM evidence_reused WHERE attempt=? ORDER BY seq",
                (attempt,),
            ).fetchall()
            return advance, reused

    def physical_premium(self, db):
        spent, = db.execute("SELECT coalesce(sum(fee),0) FROM evidence_spend").fetchone()
        return self.cap - spent

    def premium_remaining(self, db):
        spent = self.cap - self.physical_premium(db)
        if self.worker.selection_stage in RETRY_MENU_AGGREGATE_STAGES:
            net_advance, = db.execute(
                "SELECT (SELECT coalesce(sum(fee),0) FROM evidence_advances) - "
                "(SELECT coalesce(sum(fee),0) FROM evidence_reused) + "
                "(SELECT coalesce(sum(fee),0) FROM evidence_spend WHERE result IN ('tail','tail_permit','exact'))"
            ).fetchone()
            spent -= net_advance
        if self.tracks_reference and self.worker.selection_stage in RETRY_REFERENCE_STAGES:
            omitted, = db.execute("SELECT coalesce(sum(fee),0) FROM evidence_reference").fetchone()
            spent += omitted
        if spent > self.cap:
            raise ValueError("Stored fees exceed the application mandate")
        return self.cap - spent

    def summaries(self, attempt):
        if SUMMARY not in self.allowed:
            return []
        with closing(self.worker.connect()) as db:
            return [json.loads(value) for value, in db.execute(
                "SELECT body FROM evidence_summaries WHERE attempt=? ORDER BY rowid", (attempt,)
            )]

    def eligible(self, products, unused, spent, state, positions, pair, solver, covered=()):
        def unknown(role):
            index = positions[role]
            return index not in covered and state[index] == UNKNOWN

        candidates = [p for p in products if p.kind in self.allowed and p.name not in spent and p.fee <= unused
                      and any(unknown(role) for role in p.roles)]
        if not candidates:
            return None, 0
        different = None
        if pair.adverse is not None and pair.acceptable is not None:
            different = pair.adverse ^ pair.acceptable

        def rank(product):
            active = tuple(positions[role] for role in product.roles if unknown(role))
            if self.rank == "cheapest":
                return product.fee, -len(active), product.name
            decisive = sum(bool(different & (1 << i)) for i in active) if different is not None else len(active)
            numerator = decisive if self.rank in ("witness", "proof") else len(active)
            return -Fraction(numerator, product.fee), -len(active), product.fee, product.name

        pruned = 0
        for product in sorted(candidates, key=rank):
            if self.rank == "proof" and solver is not None and product.kind == AGGREGATE:
                fresh = [role for role in product.roles if unknown(role)]
                if solver.no_value(state, fresh, pair):
                    pruned += 1
                    continue
            return product, pruned
        return None, pruned

    def buy(self, db, attempt, receipt, actions, visible, *, supplement=None):
        if len(actions) == 1 and SUMMARY not in self.allowed and supplement is None:
            result, state, cost, status, work = self.buy_fixed(db, attempt, receipt, actions[0], visible)
            return result, actions[0] if result is True else None, state, cost, status, work
        return self.buy_choices(db, attempt, receipt, actions, visible, supplement=supplement)

    def buy_fixed(self, db, attempt, receipt, action, visible):
        """Return a proof outcome and already-paid observations taken in this same transaction."""
        worker = self.worker
        authenticated = self.authorization(db, attempt, receipt)
        if authenticated is None:
            return None, tuple(visible), 0, "missing_or_stale", {}
        lease, products = authenticated
        if self.defer_aggregate:
            return None, tuple(visible), 0, "current", {}
        unused = self.premium_remaining(db)
        solver = Search(worker.offer, action, budget=worker.search_budget)
        positions = {role: i for i, role in enumerate(worker.offer.required)}
        state = list(visible)
        spent = set()
        total = 0
        private_visits = 0
        certified_opaque = 0
        billing = worker.verification.get()
        result = None
        while True:
            result = interval_permission(worker.offer, action, state)
            if result is not None:
                break
            judgement = solver.decide(state, allowance=64)
            result = judgement.permitted
            if result is not None:
                break
            affordable = unused if billing is None else min(unused, billing.ordinary_remaining)
            product, pruned = self.eligible(products, affordable, spent, state, positions, judgement, solver)
            certified_opaque += pruned
            if product is None:
                break
            if billing is not None:
                billing.buy(product.fee)
            missing = [role for role in product.roles if state[positions[role]] == UNKNOWN]
            evidence = state.copy() if product.kind == AGGREGATE else state
            for role in missing:
                evidence[positions[role]] = int(worker.read_matches(db, role))
            total += len(missing)
            if product.kind == AGGREGATE:
                result = interval_permission(worker.offer, action, evidence)
                remaining = worker.search_budget - solver.visited - private_visits
                if result is None and remaining > 0:
                    private = Search(worker.offer, action, budget=remaining)
                    result = private.decide(evidence, allowance=min(256, remaining)).permitted
                    private_visits += private.visited
                    solver.budget = worker.search_budget - private_visits
                verdict = "permit" if result is True else "reject" if result is False else "opaque"
            else:
                verdict = "read"
            db.execute("INSERT INTO evidence_spend VALUES (?,?,?,?,?,?,?)",
                       (attempt, product.name, product.kind, lease, product.fee, len(missing), verdict))
            spent.add(product.name)
            unused -= product.fee
            if result is not None:
                break
        work = {
            "visits": solver.visited + private_visits, "reused": solver.reused, "exhaustions": solver.exhaustions,
        }
        if self.rank == "proof":
            work["certified_opaque"] = certified_opaque
        return result, tuple(state), total, "current", work

    def affordable_completion(self, products, unused, spent, state, positions, supplement, billing):
        """Find a signed product whose reads and licensed follow-up can fill the snapshot."""
        merged = supplement.incorporate(state)
        missing = {role for role, i in positions.items() if merged[i] == UNKNOWN}
        candidates = []
        for p in products:
            if p.name in spent or p.kind not in self.allowed or p.kind != AGGREGATE or p.fee > unused:
                continue
            if not missing.intersection(p.roles):
                continue
            extra = missing - set(p.roles)
            if extra <= supplement.rates.keys():
                total = p.fee + sum(supplement.rates[role] for role in extra)
                if total <= billing.remaining:
                    candidates.append((total, p.fee, p.name, p))
        if not candidates:
            return None
        total, _, _, best = min(candidates)
        return best, total

    def allow_supplement(self, products, unused, spent, state, positions, covered, billing, *, packed):
        reserve = self.purchase_reserve(products, unused, billing.baseline_remaining, spent, state, positions, covered,
                                        packed=packed)
        return max(0, billing.reference_supplemental_remaining - reserve), reserve

    def purchase_reserve(self, products, unused, remaining, spent, state, positions, covered, *, packed=True):
        future = [p.fee for p in products if p.kind in self.allowed and p.name not in spent and p.fee <= unused
                  and any(state[positions[r]] == UNKNOWN and positions[r] not in covered for r in p.roles)]
        return reserve_bound(future, min(unused, remaining), packed=packed)

    def suffix_scopes(self, products, unused, spent, state, positions):
        future = [(p, tuple(positions[r] for r in p.roles if state[positions[r]] == UNKNOWN)) for p in products
                  if p.kind in self.allowed and p.name not in spent and p.fee <= unused]
        return [(p, fresh) for p, fresh in future if fresh]

    def redundant_suffix(self, products, unused, spent, state, local, positions):
        future = self.suffix_scopes(products, unused, spent, state, positions)
        if future and all(p.kind == AGGREGATE and all(local[i] != UNKNOWN for i in fresh) for p, fresh in future):
            return len(future)
        return 0

    def aggregate_proof(self, selector, evidence, summaries, private_visits):
        budget = self.worker.search_budget
        available = max(0, budget - selector.visits - private_visits)
        private = ChoiceProofs(self.worker.offer, selector.actions, min(256, available))
        decision = private.choose(evidence, summaries)
        private_visits += private.visits
        selector.budget = budget - private_visits
        return decision, private_visits

    def reference_path(self, products, unused, remaining, spent, state, local, positions, selector, summaries, private_visits,
                       *, discover=False, supplement=None, supplemental_remaining=None, record_supplement_fee=False):
        """Replay an aggregate-only suffix on one candidate private observation."""
        rows = []
        entry_fee = supplement.fee if supplement is not None else 0
        spent = set(spent)
        while True:
            decision = selector.choose(state, summaries, allowance=64)
            if decision.permitted is not None:
                return None, private_visits
            product, _ = self.eligible(products, min(unused, remaining), spent, state, positions, decision.proof, None)
            if product is None:
                break
            fresh = [positions[role] for role in product.roles if state[positions[role]] == UNKNOWN]
            if product.kind != AGGREGATE:
                return None, private_visits
            missing = tuple(i for i in fresh if local[i] == UNKNOWN)
            if missing:
                return (ReferenceNeed(missing) if discover else None), private_visits
            evidence = state.copy()
            for i in fresh:
                evidence[i] = local[i]
            verdict, private_visits = self.aggregate_proof(selector, evidence, summaries, private_visits)
            if verdict.permitted is not None:
                return None, private_visits
            rows.append((product.name, product.fee, len(fresh)))
            remaining -= product.fee
            unused -= product.fee
            spent.add(product.name)
            if supplement is not None:
                supplemental_remaining -= product.fee
                reserve = self.purchase_reserve(products, unused, remaining, spent, state, positions, ())
                allowance = max(0, supplemental_remaining - reserve)

                def read(role):
                    i = positions[role]
                    if local[i] == UNKNOWN:
                        raise UnseenSupplement(i)
                    return local[i]

                before = supplement.fee
                try:
                    selected = supplement.probe(evidence, read, allowance=allowance)
                except UnseenSupplement as need:
                    return ReferenceNeed((need.args[0],)), private_visits
                supplemental_remaining -= supplement.fee - before
                if selected is not None:
                    return ReferenceVeto("enhanced_permit"), private_visits
        if record_supplement_fee:
            return ReferenceContinuation(tuple(rows), supplement.fee - entry_fee), private_visits
        return tuple(rows), private_visits

    @staticmethod
    def write_reference(db, attempt, lease, rows):
        db.executemany("INSERT INTO evidence_reference VALUES (?,?,?,?,?,?)",
                       [(attempt, seq, name, lease, fee, reads) for seq, (name, fee, reads) in enumerate(rows)])

    def project_overlap(self, products, unused, remaining, spent, state, local, positions, selector, summaries,
                        private_visits, *, max_relevant, lazy=False, supplement=None, supplemental_remaining=None,
                        record_supplement_fee=False):
        def replay(world):
            return self.reference_path(products, unused, remaining, spent, state, world, positions,
                                       deepcopy(selector), summaries, private_visits, discover=lazy,
                                       supplement=deepcopy(supplement) if supplement is not None else None,
                                       supplemental_remaining=supplemental_remaining,
                                       record_supplement_fee=record_supplement_fee)[0]

        if lazy:
            seed = supplement.incorporate(local) if supplement is not None else local
            return prove_lazy_overlap(self.worker.offer, seed, replay, max_relevant=max_relevant,
                                      max_replays=192 if supplement is not None else 64)
        future = self.suffix_scopes(products, min(unused, remaining), spent, state, positions)
        if not future or any(item.kind != AGGREGATE for item, _ in future):
            return None
        missing = {i for _, scope in future for i in scope if local[i] == UNKNOWN}
        return prove_overlap(self.worker.offer, local, missing, replay, max_relevant=max_relevant)

    def commit_continuation(self, db, attempt, lease, continuation, billing):
        self.write_reference(db, attempt, lease, continuation.purchases)
        if continuation.supplemental_fee:
            db.execute("INSERT INTO evidence_reference_reads VALUES (?,?)", (attempt, continuation.supplemental_fee))
        billing.omitted += sum(fee for _, fee, _ in continuation.purchases) + continuation.supplemental_fee

    def terminal_probe(self, db, attempt, actions, state, rates, room):
        worker = self.worker
        positions = {role: i for i, role in enumerate(worker.offer.required)}
        for role, in db.execute("SELECT role FROM verification_reads WHERE attempt=?", (attempt,)):
            index = positions[role]
            if state[index] == UNKNOWN:
                state[index] = int(worker.read_matches(db, role))
        paid = 0

        def read(role):
            nonlocal paid
            value = worker.billed_read(db, role, rates, supplemental=True, terminal=True)
            if value is None:
                raise ValueError("The planner exceeded the signed terminal balance")
            paid += 1
            return value

        try:
            controller = PossibleCertificate(worker.offer, actions, rates, max_nodes=worker.node_budget, fixed=state)
            selected, _, _ = controller.replay(state, read, room)
        except DiagramCapacity:
            return None, paid, "capacity"
        return selected, paid, "permit" if selected is not None else "unresolved"

    def advance_aggregate(self, db, attempt, lease, products, unused, state, positions, selector, billing):
        """Buy one observation bundle while keeping the signed incumbent affordable."""
        menu = self.worker.menu.get()
        if menu.status != "compatible" or self.allowed != (AGGREGATE,):
            return None, {}, None
        decision = deepcopy(selector).choose(state, allowance=64)
        if decision.permitted is not None:
            return None, {}, None
        fresh = {p.name: frozenset(r for r in p.roles if state[positions[r]] == UNKNOWN) for p in products
                 if p.kind == AGGREGATE}
        products = [p for p in products if p.kind == AGGREGATE and fresh[p.name]]
        remaining = min(billing.baseline_remaining, unused)
        dynamic_limit = remaining if self.rank in ("witness", "proof") else None
        prefix, spent = [], set()
        while remaining > 0:
            product, _ = self.eligible(products, remaining, spent, state, positions, decision.proof, None)
            if product is None:
                break
            prefix.append(product)
            if dynamic_limit is not None:
                break
            spent.add(product.name)
            remaining -= product.fee

        base, = db.execute(
            "SELECT coalesce(sum(fee),0) FROM verification_reads WHERE attempt=? AND kind='base'", (attempt,)
        ).fetchone()
        ordinary = billing.attempt_cap - base
        premium, cash = self.physical_premium(db), billing.cash_remaining
        plan = aggregate_advance(products, prefix, fresh, menu.live, ordinary, premium, cash, billing.remaining,
                                 same_only=self.worker.selection_stage == RETRY_MENU_IDENTITY, preferred=self.aggregate_hint,
                                 dynamic_limit=dynamic_limit)
        if plan is None:
            return None, {}, None
        product, reserve = plan.product, plan.reserve
        billing.advance(product.fee)
        values = {positions[role]: int(self.worker.read_matches(db, role))
                  for role in product.roles if role in fresh[product.name]}
        evidence = [values.get(i, bit) for i, bit in enumerate(state)]
        offered = ChoiceProofs(self.worker.offer, selector.actions, self.worker.search_budget).choose(evidence)
        posted = offered.selected if offered.permitted is True else None
        db.execute("INSERT INTO evidence_spend VALUES (?,?,?,?,?,?,?)",
                   (attempt, product.name, product.kind, lease, product.fee, len(values), "permit" if posted else "advance"))
        db.execute("INSERT INTO evidence_advances VALUES (?,?,?,?,?,?,?,?,?,?)",
                   (attempt, product.name, product.fee, ordinary, premium, cash,
                    reserve.ordinary, reserve.premium, reserve.cash, encoding(plan.covered_orders)))
        return product, values, posted

    def migrate_catalogue(self, db, planner, choices, caps, rates, trace, *, must_observe=frozenset()):
        initial, = db.execute("SELECT body FROM evidence_initial_catalogue").fetchone()
        history = self.catalogue_history
        limit, weights = self.symbolic_branch or (None, None)
        nominated = "proposal" in history and not must_observe
        counterfactual = history.get("counterfactual_prefix", False) or bool(must_observe)
        universal = self.unbridged_semantics_change() and history.get("universal_semantics", False)
        if self.role_bridge is not None:
            trace["historical_semantics"] = "signed_bridge"
        elif universal:
            trace["historical_semantics"] = "universal"
        if counterfactual and not must_observe and self.role_bridge is None and not universal:
            unpaid = [role for role in history["prefix"] if planner.state[planner.positions[role]] == UNKNOWN]
            if unpaid:
                trace["historical_prefix"] = {"counterfactual": sorted(unpaid)}

        def protected_for(context):
            if universal:
                return 1
            archived = self.historical_products(json.loads(initial))
            return historical_support(context, archived,
                                      history["policies"], history["cap"], history["prefix"],
                                      actions=self.historical_actions or self.worker.mandate, counterfactual_prefix=counterfactual,
                                      source_quote=self.historical_quote, role_bridge=self.role_bridge)

        def fresh_context():
            rebuilt = SymbolicBundles(self.worker.offer, planner.actions, planner.state,
                                      max_nodes=planner.diagram.max_nodes, minimum=True)
            return rebuilt, protected_for(rebuilt)

        try:
            protected = protected_for(planner)
            plan = None
            if nominated:
                nodes = len(planner.diagram.nodes)
                capacity = False
                try:
                    plan = certify_proposal(planner, choices, caps, protected, history["proposal"])
                except DiagramCapacity:
                    capacity = True
                if plan is None and (capacity or len(planner.diagram.nodes) > nodes):
                    # Rejected candidates must leave the reference search its full node budget.
                    planner, protected = fresh_context()
            reused = plan is not None
            if reused:
                reference, checked = (), 0
            elif history.get("screen_exact") and limit is None and not must_observe:
                try:
                    reference, plan, stats = screen_migration(planner, choices, caps, rates, protected)
                except DiagramCapacity:
                    trace["screening"] = {"status": "capacity_fallback"}
                    planner, protected = fresh_context()
                    reference, plan, checked = migrate(planner, choices, caps, rates, protected)
                else:
                    checked = stats["checked"]
                    trace["screening"] = {"status": "screened", **stats}
            else:
                reference, plan, checked = migrate(planner, choices, caps, rates, protected, limit=limit, weights=weights,
                                                   must_observe=must_observe)
        except MissingHistoricalPrefix:
            trace["migration"] = {"status": "prefix_missing"}
        except HistoricalSemanticsChanged:
            trace["migration"] = {"status": "semantic_mismatch"}
        except DiagramCapacity:
            trace["migration"] = {"status": "capacity"}
        else:
            if plan is None:
                trace["migration"] = {"status": "infeasible" if limit is None else "unproven",
                                      "protected": planner.count(protected), "checked": checked, "limit": limit}
                if limit is None and history.get("diagnose") and not must_observe:
                    try:
                        trace["migration"]["diagnosis"] = diagnose_limit(planner, choices, caps, rates, protected)
                    except DiagramCapacity:
                        trace["migration"]["diagnosis"] = {"barrier": "capacity"}
            else:
                first = (plan.adaptive.first,) if plan.adaptive is not None else plan.fixed
                trace.update(status="certified", plan=[p.name for p in first], reference=[p.name for p in reference],
                             worlds=planner.worlds, protected=planner.count(protected), covered=plan.coverage,
                             nodes=len(planner.diagram.nodes) - 2)
                trace["migration"] = {"status": "certified", "policy": plan.description, "checked": checked,
                                      "limit": limit}
                if nominated:
                    trace["migration"]["proposal"] = "accepted" if reused else "fallback"
                return plan, planner
            if nominated:
                trace["migration"]["proposal"] = "fallback"
        return None, planner

    def buy_historical_prefix(self, state, positions, billing, rates, trace):
        history = self.catalogue_history
        prefix = history.get("current_prefix", history["prefix"])
        missing = [role for role in prefix if state[positions[role]] == UNKNOWN]
        if not missing:
            return 0
        if any(role not in rates for role in missing):
            trace["migration"] = {"status": "prefix_unavailable", "missing": missing}
            return None
        available = billing.cash_remaining
        if not billing.tariff_budget:
            available = min(available, billing.supplemental_remaining)
        cost = sum(rates[role] for role in missing)
        if cost > available:
            trace["migration"] = {"status": "prefix_unaffordable", "required_cash": cost, "available_cash": available}
            return None
        for role in missing:
            value = self.worker.billed_read(billing.db, role, rates, supplemental=True, terminal=True)
            if value is None:
                raise ValueError("The reserved prefix debit no longer fits the signed balance")
            state[positions[role]] = value
        trace["historical_prefix"] = {"reread": missing, "fee": cost}
        return len(missing)

    def migrate_semantics(self, db, attempt, lease, billing, planner, choices, caps, rates, trace):
        history = self.catalogue_history
        initial, = db.execute("SELECT body FROM evidence_initial_catalogue").fetchone()
        archive = self.historical_products(json.loads(initial))
        source_terms = (self.historical_quote.body, self.historical_actions, [p.body for p in archive],
                        history["cap"], history["prefix"], history["policies"], history.get("counterfactual_prefix", False))
        roles = self.worker.offer.required

        def obligations(context):
            return {name: historical_support(context, archive, history["policies"], history["cap"], history["prefix"],
                                             actions=self.historical_actions,
                                             counterfactual_prefix=history.get("counterfactual_prefix", False),
                                             source_quote=self.historical_quote, role_bridge=bridge)
                    for name, bridge in self.semantic.bridges.items()}

        def proof_behavior(context, roots, labels, order=None):
            return behavioral_scope(self.worker.key, context, roots, source_terms, rates, caps,
                                    self.semantic.max_queries, self.semantic.probes, choices, labels, order=order)

        def strict_scope(context):
            archive_context = (self.worker.offer.body, sorted(context.actions), context.state, rates,
                               *source_terms, self.semantic.bridges)
            return proof_scope(self.worker.key, archive_context, caps, self.semantic.max_queries,
                               self.semantic.probes, choices)

        def prove(context, allow_screen=True):
            roots = obligations(context)
            stored = self.semantic.proof_archive and not self.semantic.charges(db, attempt)
            prior, relation, forwarded, archive_lookup = None, None, None, None
            reuse, archive_stats = "capacity_fallback", {}
            limits = self.semantic.proof_history

            @cache
            def aligned(earlier, order):
                return proof_behavior(context, roots, dict(zip(order, earlier, strict=True)), order)

            def renamed(alignment, earlier):
                return aligned(earlier, tuple(alignment[role] for role in earlier))

            if stored and allow_screen:
                catalogue = self.worker.semantic_history.get() if limits is not None else None
                if catalogue is not None:
                    def archive_lookup(direct):
                        nonlocal reuse, relation, forwarded, archive_stats

                        def check(receipt, alignment):
                            return dominance_bound(self.worker.key, receipt, roles, alignment, renamed)

                        vault = self.worker.proof_vault if "resolved_bytes" in limits else None
                        addresses = [] if vault is not None and vault.policy == "lru" else None
                        reuse, chosen, relation, forwarded, archive_stats = lookup_archive(
                            catalogue, limits, direct, check, vault.resolve if vault else None, addresses=addresses,
                        )
                        if addresses:
                            archive_stats["archive_reference_reads"] = tuple(addresses)
                        return chosen
                else:
                    previous = self.worker.semantic_prior.get()
                    version = previous[0][:1] if type(previous) is tuple and previous and type(previous[0]) is tuple else ()
                    containment = self.semantic.proof_dominance and version == (DOMINANCE,)
                    if self.semantic.proof_transport and (containment or version == (TRANSPORT,)):
                        try:
                            args = self.worker.key, previous, roles, self.worker.semantic_alignment.get(), renamed
                            if containment:
                                reuse, prior, relation = dominance_bound(*args)
                            else:
                                reuse, prior = transport_bound(*args)
                        except DiagramCapacity:
                            reuse = "alignment_capacity"
                    elif previous is None:
                        reuse = "missing"
                    else:
                        reuse, prior = previous_bound(self.worker.key, previous, strict_scope(context))
            result = self.semantic.plan(
                db, attempt, lease, billing, context, choices, caps, rates, roots, allow_screen=allow_screen, prior=prior,
                archive_lookup=archive_lookup,
            )
            decision = result[-1]
            if stored:
                decision.setdefault("proof_reuse", reuse)
                if relation is not None:
                    decision["proof_relation"] = relation
                if forwarded is not None and limits["forward"]:
                    # This direct plan reached the authenticated prior optimum. The prior scope
                    # also dominates every scope that the current contract could certify later.
                    receipt = forwarded
                    decision["proof_issued"] = "forwarded"
                else:
                    origin = self.worker.assert_lineage(db), attempt, lease
                    optimum = decision["worst_case"]
                    if self.semantic.proof_dominance:
                        receipt = issue_dominance(self.worker.key, aligned(roles, roles), roles, origin, optimum)
                    elif self.semantic.proof_transport:
                        receipt = issue_transport(self.worker.key, aligned(roles, roles).scope, roles, origin, optimum)
                    else:
                        receipt = issue(self.worker.key, strict_scope(context), origin, optimum)
                    if limits is not None:
                        decision["proof_issued"] = "fresh"
                decision.update(archive_stats)
                self.semantic.store_receipt(db, attempt, receipt)
            return result

        try:
            try:
                protected, reference, plan, checked, selection = prove(planner)
            except DiagramCapacity:
                if not (self.semantic.proof_screen or self.semantic.proof_history is not None
                        or self.semantic.proof_archive and self.worker.semantic_prior.get() is not None):
                    raise
                if billing.cash_remaining != caps[0]:
                    raise ValueError("Semantic proof capacity was reached after a debit")
                # Discard speculative nodes before retrying the original proof.
                planner = SymbolicBundles(self.worker.offer, planner.actions, planner.state,
                                          max_nodes=planner.diagram.max_nodes, minimum=True)
                protected, reference, plan, checked, selection = prove(planner, allow_screen=False)
                if self.semantic.proof_screen:
                    selection["proof_screen"] = "capacity_fallback"
        except MissingHistoricalPrefix:
            trace["migration"] = {"status": "prefix_missing"}
            return None
        except DiagramCapacity:
            trace["migration"] = {"status": "capacity"}
            return None
        trace["historical_semantics"] = "authorized_candidates"
        trace["semantic_decision"] = selection
        if plan is None:
            trace["migration"] = {"status": "semantic_unaffordable" if protected is None else "infeasible",
                                  "protected": None if protected is None else planner.count(protected), "checked": checked}
            return None
        first = (plan.adaptive.first,) if plan.adaptive is not None else plan.fixed
        trace.update(status="certified", plan=[p.name for p in first], reference=[p.name for p in reference],
                     worlds=planner.worlds, protected=planner.count(protected), covered=plan.coverage,
                     nodes=len(planner.diagram.nodes) - 2)
        trace["migration"] = {"status": "certified", "policy": plan.description, "checked": checked, "limit": None}
        return plan

    def tail_aggregate(self, db, attempt, lease, products, actions, state, positions, billing, *,
                       symbolic_trace=None, minimum=False):
        """Use physically unspent balances after the incumbent and active planners end."""
        menu = self.worker.menu.get()
        if AGGREGATE not in self.allowed:
            return None, 0, []
        if menu.status != "compatible" and not (self.catalogue_history is not None and menu.status == "unchanged"):
            if self.catalogue_history is not None:
                symbolic_trace["migration"] = {"status": "incompatible_paid_menu"}
            return None, 0, []
        reads = 0
        must_observe = frozenset()
        if self.catalogue_history is not None:
            recovery = self.catalogue_history.get("prefix_recovery")
            if self.unbridged_semantics_change():
                if not self.catalogue_history.get("universal_semantics"):
                    symbolic_trace["migration"] = {"status": "semantic_mismatch"}
                    return None, 0, []
                recovery = None
            if recovery == "reread":
                reads = self.buy_historical_prefix(state, positions, billing, menu.live, symbolic_trace)
                if reads is None:
                    return None, 0, []
            if recovery == "bundle":
                must_observe = frozenset(role for role in self.catalogue_history["prefix"]
                                         if state[positions[role]] == UNKNOWN)
                if must_observe:
                    symbolic_trace["historical_prefix"] = {"required": sorted(must_observe)}
        base, = db.execute(
            "SELECT coalesce(sum(fee),0) FROM verification_reads WHERE attempt=? AND kind='base'", (attempt,)
        ).fetchone()
        paid = dict(db.execute("SELECT product,fee FROM evidence_spend WHERE attempt=?", (attempt,)))
        ordinary = billing.attempt_cap - base - sum(paid.values())
        choices = [p for p in products if p.kind == AGGREGATE and p.name not in paid]
        planner, route, adaptive = None, (), None
        premium, cash = self.physical_premium(db), billing.cash_remaining
        if self.catalogue_history is not None:
            try:
                planner = SymbolicBundles(self.worker.offer, actions, tuple(state), max_nodes=250000, minimum=True)
            except DiagramCapacity:
                symbolic_trace["migration"] = {"status": "capacity"}
                return None, reads, []
            if self.semantic is not None:
                plan = self.migrate_semantics(db, attempt, lease, billing, planner, choices, (cash, ordinary, premium),
                                              menu.live, symbolic_trace)
            else:
                plan, planner = self.migrate_catalogue(
                    db, planner, choices, (cash, ordinary, premium), menu.live, symbolic_trace,
                    must_observe=must_observe,
                )
            if plan is None:
                return None, reads, []
            route, adaptive = plan.fixed, plan.adaptive
        elif symbolic_trace is not None and any(
            p.fee <= min(ordinary, premium, cash) and any(state[positions[r]] == UNKNOWN for r in p.roles)
            for p in choices
        ):
            try:
                planner = SymbolicBundles(self.worker.offer, actions, tuple(state), max_nodes=250000, minimum=minimum)
                caps = cash, ordinary, premium
                shortlist, rank = None, None
                if minimum and self.symbolic_rank is not None:
                    shortlist, weights = self.symbolic_rank
                    rank = route_rank(RouteFeatures(self.worker.offer, tuple(state), menu.live, caps), weights)
                reference, route, protected, covered = planner.plan(choices, caps, menu.live, shortlist=shortlist, rank=rank)
            except DiagramCapacity:
                planner = None
                symbolic_trace.update(status="capacity")
            else:
                symbolic_trace.update(status="certified", plan=[p.name for p in route],
                                      reference=[p.name for p in reference], worlds=planner.worlds,
                                      protected=protected, covered=covered, nodes=len(planner.diagram.nodes) - 2)
                if shortlist is not None:
                    symbolic_trace["shortlist"] = shortlist
                if minimum and self.symbolic_branch is not None:
                    limit, weights = self.symbolic_branch
                    try:
                        branches = BranchOrders(planner, choices, caps, menu.live, route)
                        adaptive, checked = branches.search(limit, weights)
                    except DiagramCapacity:
                        symbolic_trace["contingent"] = {"status": "capacity", "limit": limit}
                    else:
                        symbolic_trace["contingent"] = {"status": "certified", "limit": limit, "checked": checked,
                                                       "fixed_covered": branches.fixed_support,
                                                       "adaptive_covered": adaptive.coverage if adaptive else branches.fixed_support,
                                                       "policy": adaptive.description if adaptive else None}
                        if adaptive is not None:
                            symbolic_trace["plan"] = [adaptive.first.name]
                            symbolic_trace["covered"] = adaptive.coverage
                    symbolic_trace["nodes"] = len(planner.diagram.nodes) - 2
        audits, selected = [], None
        if planner is not None and not must_observe and (selected := planner.selected(state)) is not None:
            return selected, reads, audits
        next_order = iter((adaptive.first,) if adaptive else route)
        for step in range(2):
            fresh = {p.name: frozenset(role for role in p.roles if state[positions[role]] == UNKNOWN) for p in choices}
            premium, cash = self.physical_premium(db), billing.cash_remaining
            if planner is None:
                plan = aggregate_advance(choices, (), fresh, menu.live, ordinary, premium, cash, 0)
                if plan is None:
                    break
                product = plan.product
            else:
                product = next(next_order, None)
                if product is None:
                    break
            billing.advance(product.fee)
            for role in product.roles:
                if role in fresh[product.name]:
                    state[positions[role]] = int(self.worker.read_matches(db, role))
            if step == 0 and adaptive is not None:
                guard = state[positions[adaptive.condition]]
                if guard not in (0, 1):
                    raise ValueError("The contingent observation was not acquired by the first order")
                second = adaptive.yes if guard else adaptive.no
                next_order = iter((second,) if second else ())
                if second is not None:
                    symbolic_trace["plan"].append(second.name)
            choices.remove(product)
            reads += len(fresh[product.name])
            audit = (product.name, product.fee, ordinary, premium, cash)
            audits.append(audit)
            ordinary -= product.fee
            if planner is None:
                verdict = ChoiceProofs(self.worker.offer, actions, self.worker.search_budget).choose(state)
                selected = verdict.selected if verdict.permitted is True else None
                finished = verdict.permitted is not None
            else:
                must_observe -= fresh[product.name]
                selected = planner.selected(state) if not must_observe else None
                finished = selected is not None
            db.execute("INSERT INTO evidence_spend VALUES (?,?,?,?,?,?,?)",
                       (attempt, product.name, product.kind, lease, product.fee, len(fresh[product.name]),
                        "tail_permit" if selected is not None else "tail"))
            if self.reservations is not None:
                self.reservations.exercise(db, attempt, product.name, lease)
            if finished:
                break
        return selected, reads, audits

    def menu_probe(self, db, attempt, actions, state, billing, *, stage, advance=None):
        worker = self.worker
        menu = worker.menu.get()
        roles = worker.offer.required
        positions = {role: i for i, role in enumerate(roles)}
        for role, in db.execute("SELECT role FROM verification_reads WHERE attempt=?", (attempt,)):
            index = positions[role]
            if state[index] == UNKNOWN:
                state[index] = int(worker.read_matches(db, role))
        before = tuple(state)
        reference_room = billing.supplemental_remaining
        shared, proofs, reference_path = {}, [], []
        paid = 0

        def purchase(role, lane=None):
            nonlocal paid
            value = worker.billed_read(db, role, menu.live, supplemental=True, terminal=True, lane=lane)
            if value is None:
                raise ValueError("A menu plan exceeded the signed physical balance")
            paid += 1
            state[positions[role]] = value
            return value

        def read_reference(role):
            reference_path.append((role, menu.reference[role]))
            if role in shared:
                return shared[role]
            return purchase(role, "reference_terminal")

        def finish(rates, initial, read, room):
            try:
                planner = PossibleCertificate(worker.offer, actions, rates, max_nodes=worker.node_budget, fixed=initial)
                selected, _, _ = planner.replay(initial, read, room)
            except DiagramCapacity:
                return None, "capacity"
            return selected, "permit" if selected is not None else "unresolved"

        if stage == RETRY_MENU_EXACT and menu.status == "compatible" and state.count(UNKNOWN) <= 6:
            selected, worlds, protected = exact_menu_policy(
                worker.offer, actions, menu, before, reference_room, billing.cash_remaining,
                purchase, max_nodes=worker.node_budget,
            )
            status = "permit" if selected is not None else "unresolved"
            return selected, paid, {"terminal_probe": status, "terminal_reads": paid,
                                    "menu_exact_worlds": worlds, "menu_exact_protected": protected}

        selected, early_only = None, False
        if stage in (RETRY_MENU_EARLY, RETRY_MENU_RECOVER, RETRY_MENU_EXACT, *RETRY_MENU_AGGREGATE_STAGES) and menu.status == "compatible":
            try:
                selected, shared, proofs = verified_probes(
                    worker.offer, actions, menu, state, reference_room, lambda: billing.cash_remaining,
                    lambda role: purchase(role, "menu_probe"), max_nodes=worker.node_budget,
                )
            except DiagramCapacity:
                pass
            early_only = selected is not None
        if early_only:
            status = "permit"
        else:
            selected, status = finish(menu.reference, before, read_reference, reference_room)
        if selected is None and menu.status == "compatible":
            if advance:
                for i, value in advance.items():
                    state[i] = value
            selected, status = finish(menu.live, state, purchase, billing.cash_remaining)
        seeds = []
        if stage in (RETRY_MENU_RECOVER, *RETRY_MENU_AGGREGATE_STAGES) and menu.status == "compatible":
            for _ in range(4):
                if status != "capacity":
                    break
                role = capacity_seed(worker.offer, state, menu.live, billing.cash_remaining)
                if role is None:
                    break
                purchase(role)
                seeds.append(role)
                selected, status = finish(menu.live, state, purchase, billing.cash_remaining)
        audit = {"terminal_probe": status, "terminal_reads": paid,
                 "menu_early": early_only, "menu_reserves": proofs, "menu_reference_terminal": reference_path}
        if stage in (RETRY_MENU_RECOVER, *RETRY_MENU_AGGREGATE_STAGES):
            audit["menu_seed_reads"] = seeds
        return selected, paid, audit

    def buy_choices(self, db, attempt, receipt, actions, visible, *, supplement=None):
        worker = self.worker
        authenticated = self.authorization(db, attempt, receipt)
        if authenticated is None:
            return None, None, tuple(visible), 0, "missing_or_stale", {}
        lease, products = authenticated
        tail_products = products
        if self.defer_aggregate:
            products = ()
        unused = self.premium_remaining(db)
        selector = ChoiceProofs(worker.offer, actions, worker.search_budget)
        summaries = TierSummaries(worker.offer) if SUMMARY in self.allowed else None
        positions = {role: i for i, role in enumerate(worker.offer.required)}
        state = list(visible)
        spent = set()
        total = private_visits = 0
        covered = summaries.covered if summaries is not None else set()
        selected_with_extra = None
        billing = worker.verification.get()
        stage = worker.selection_stage if billing is not None else None
        terminal = (stage in RETRY_TERMINAL_STAGES and worker.retry_plan.attempts[-1][0] == attempt
                    and supplement is not None)
        if terminal and stage in RETRY_MENU_BUNDLE_SEARCH_STAGES:
            exact = worker.execute_exact_bundle(db, attempt, actions[0], actions, visible=state, supplement=supplement)
            if exact is not None:
                permitted, selected, checks = exact
                return permitted, selected, worker.last_state, checks, "current", {}
        terminal_state = state.copy() if terminal else None
        maximum_reserve = certificate_paths = deferred_completions = 0
        released = release_visits = 0
        overlap = stage in RETRY_OVERLAP_STAGES
        reference_budget = stage in RETRY_BUDGET_STAGES
        augmented = stage == RETRY_AUGMENTED or reference_budget
        lazy_overlap = stage == RETRY_LAZY_OVERLAP or augmented
        overlap_worlds = overlap_relevant = overlap_collapsed = overlap_released = 0
        overlap_replays = overlap_enhanced_kept = 0
        overlap_status = "unused"
        probe_allowances = []
        exploration_trials = 0
        complete_enabled = stage in ("budget_complete", DEFERRED_STAGE)
        can_release = stage in (*RELEASE_STAGES, *RETRY_CARRY_STAGES)
        reserved = complete_enabled or can_release or stage in ("budget_reserve", "budget_packed", *BRANCH_STAGES,
                                                               RETRY_LOCAL, *RETRY_FUNDED)
        advanced, advance_values = None, {}
        if terminal and stage in RETRY_MENU_AGGREGATE_STAGES:
            advanced, advance_values, permitted = self.advance_aggregate(
                db, attempt, lease, products, unused, state, positions, selector, billing,
            )
            total += len(advance_values)
            if permitted is not None:
                return True, permitted, tuple(state), total, "current", {"aggregate_preempted": True}
        while True:
            decision = selector.choose(state, summaries, allowance=64)
            if decision.permitted is not None:
                break
            affordable = unused
            if billing is not None:
                affordable = min(unused, billing.baseline_remaining if reserved else billing.ordinary_remaining)
            complete = None
            if complete_enabled and supplement is not None and not covered:
                complete = self.affordable_completion(products, unused, spent, state, positions, supplement, billing)
            product, _ = self.eligible(products, affordable, spent, state, positions, decision.proof, None, covered)
            defer = False
            if complete is not None:
                fallback, fallback_total = complete
                if (stage == DEFERRED_STAGE and product is not None and product.kind == AGGREGATE
                        and product != fallback and product.fee + fallback.fee <= unused
                        and product.fee + fallback_total <= billing.remaining):
                    defer = True
                    deferred_completions += 1
                else:
                    product = fallback
            if product is None:
                break
            fresh = [role for role in product.roles if positions[role] not in covered and state[positions[role]] == UNKNOWN]
            reused = (advanced is not None and product.kind == AGGREGATE
                      and (stage != RETRY_MENU_IDENTITY or product.name == advanced.name)
                      and all(positions[role] in advance_values for role in fresh))
            if billing is not None:
                billing.buy(product.fee, reuse=reused)
            if reused:
                values = {positions[role]: advance_values[positions[role]] for role in fresh}
            else:
                values = {positions[role]: int(worker.read_matches(db, role)) for role in fresh}
                total += len(values)
            if terminal_state is not None and product.kind != SUMMARY:
                for index, value in values.items():
                    terminal_state[index] = value
            status, record = "read", None
            if product.kind == AGGREGATE:
                local = [values.get(i, flag) for i, flag in enumerate(state)]
                decision, private_visits = self.aggregate_proof(selector, local, summaries, private_visits)
                if complete is not None and not defer:
                    certificate_paths += 1
                    full = supplement.incorporate(local)
                    for role, index in positions.items():
                        if full[index] == UNKNOWN:
                            value = worker.billed_read(db, role, supplement.rates, supplemental=True)
                            if value is None:
                                raise ValueError("Certified completion exceeded its advertised cost")
                            supplement.observations[role] = full[index] = value
                    decision = selector.choose(full)
                    if decision.permitted is None:
                        raise ValueError("A complete protected snapshot yielded no decision")
                elif decision.permitted is None and supplement is not None and not defer:
                    allowance = None
                    reserve = 0
                    probed = False
                    if billing is not None:
                        if reserved:
                            allowance, reserve = self.allow_supplement(
                                products, unused - product.fee, spent | {product.name}, state, positions, covered,
                                billing, packed=stage != "budget_reserve",
                            )
                            maximum_reserve = max(maximum_reserve, reserve)
                            if can_release and not covered and reserve:
                                ceiling = min(unused - product.fee, billing.baseline_remaining)
                                redundant = self.redundant_suffix(products, ceiling, spent | {product.name},
                                                                  state, local, positions)
                                if augmented:
                                    selected_with_extra = supplement.probe(local, lambda role: worker.billed_read(
                                        db, role, supplement.rates, supplemental=True), allowance=allowance)
                                    probed = True
                                if redundant and not augmented:
                                    cert, visits = certify_opaque(worker.offer, actions, local, min(worker.search_budget, 768))
                                    release_visits += visits
                                    if cert:
                                        released = redundant
                                        if self.tracks_reference:
                                            rows, private_visits = self.reference_path(
                                                products, unused - product.fee,
                                                billing.baseline_remaining, spent | {product.name}, state, local,
                                                positions, selector, summaries, private_visits,
                                            )
                                            if rows is None:
                                                raise ValueError("A reference path disagrees with the opaque certificate")
                                            self.write_reference(db, attempt, lease, rows)
                                            released = len(rows)
                                        allowance = billing.supplemental_remaining
                                elif overlap and selected_with_extra is None:
                                    proof = self.project_overlap(
                                        products, unused - product.fee, billing.baseline_remaining, spent | {product.name},
                                        state, local, positions, selector, summaries, private_visits,
                                        max_relevant=6 if augmented else 4 if stage == RETRY_OVERLAP or lazy_overlap else 0,
                                        lazy=lazy_overlap, supplement=supplement if augmented else None,
                                        supplemental_remaining=billing.reference_supplemental_remaining if augmented else None,
                                        record_supplement_fee=reference_budget,
                                    )
                                    if proof is not None:
                                        overlap_worlds += proof.worlds
                                        overlap_relevant += proof.relevant
                                        overlap_collapsed += proof.collapsed
                                        overlap_replays += proof.replays
                                        overlap_enhanced_kept += int(proof.reason == "enhanced_permit")
                                        overlap_status = proof.reason
                                        if isinstance(proof.rows, ReferenceContinuation) and proof.rows.purchases:
                                            self.commit_continuation(db, attempt, lease, proof.rows, billing)
                                            overlap_released = released = len(proof.rows.purchases)
                                        elif proof.rows and not reference_budget:
                                            self.write_reference(db, attempt, lease, proof.rows)
                                            overlap_released = released = len(proof.rows)
                                            allowance = billing.supplemental_remaining
                                            probed = False
                        else:
                            allowance = billing.remaining
                    if reference_budget:
                        probe_allowances.append((product.name, allowance))
                    if not probed:
                        selected_with_extra = supplement.probe(local, lambda role: worker.billed_read(
                            db, role, supplement.rates, supplemental=True), allowance=allowance)
                    if stage in RETRY_EXPLORATION_STAGES and selected_with_extra is None:
                        real_slack = max(0, billing.supplemental_remaining - (0 if released else reserve))
                        room = min(real_slack, billing.exploration_remaining)
                        if room:
                            explore = deepcopy(supplement)
                            initial_reads = len(explore.observations)
                            selected_with_extra = explore.probe(local, lambda role: worker.billed_read(
                                db, role, supplement.rates, supplemental=True, exploratory=True), allowance=room)
                            exploration_trials += 1
                            total += len(explore.observations) - initial_reads
                status = "permit" if decision.permitted is True or selected_with_extra is not None else (
                    "reject" if decision.permitted is False else "opaque"
                )
            elif product.kind == SUMMARY:
                record = {"product": product.name, "roles": fresh, "tiers": summaries.add(values)}
                status = "summary"
            else:
                for i, bit in values.items():
                    state[i] = bit
            if reused:
                db.execute("INSERT INTO evidence_reused VALUES (?,?,?,?,?,?,?,?)",
                           (attempt, len(spent), product.name, lease, product.fee, len(values), status, advanced.name))
            else:
                db.execute("INSERT INTO evidence_spend VALUES (?,?,?,?,?,?,?)",
                           (attempt, product.name, product.kind, lease, product.fee, len(values), status))
            if record is not None:
                db.execute("INSERT INTO evidence_summaries VALUES (?,?,?)", (attempt, product.name, encoding(record)))
            spent.add(product.name)
            unused -= product.fee
            if decision.permitted is not None or selected_with_extra is not None or released:
                break
        work = selector.work
        work["visits"] += private_visits
        if billing is not None:
            work.update(maximum_reserved=maximum_reserve, certificate_paths=certificate_paths)
        if stage == DEFERRED_STAGE:
            work["deferred_completions"] = deferred_completions
        if can_release:
            work.update(released_products=released, release_visits=release_visits)
        if overlap:
            work.update(overlap_worlds=overlap_worlds, overlap_relevant=overlap_relevant,
                        overlap_collapsed=overlap_collapsed, overlap_released=overlap_released,
                        overlap_status=overlap_status)
        if lazy_overlap:
            work["overlap_replays"] = overlap_replays
        if augmented:
            work["overlap_enhanced_kept"] = overlap_enhanced_kept
        if reference_budget:
            work.update(reference_allowances=probe_allowances, exploration_trials=exploration_trials)
        if terminal_state is not None and selected_with_extra is None and decision.permitted is None:
            if worker.menu.get() is not None:
                selected_with_extra, finished_reads, planning = self.menu_probe(
                    db, attempt, actions, terminal_state, billing, stage=stage, advance=advance_values,
                )
                work.update(planning)
            else:
                selected_with_extra, finished_reads, status = self.terminal_probe(
                    db, attempt, actions, terminal_state, supplement.rates, billing.supplemental_remaining,
                )
                work.update(terminal_probe=status, terminal_reads=finished_reads)
            total += finished_reads
            if stage in (RETRY_MENU_BUNDLE_TAIL, *RETRY_MENU_BUNDLE_SEARCH_STAGES) and selected_with_extra is None:
                closing = (worker.execute_exact_bundle(db, attempt, actions[0], actions,
                                                       visible=terminal_state, closing=True)
                           if stage in RETRY_MENU_BUNDLE_SEARCH_STAGES else None)
                if closing is None:
                    symbolic = {} if stage in RETRY_MENU_BUNDLE_SYMBOLIC_STAGES else None
                    selected_with_extra, extra, tail = self.tail_aggregate(
                        db, attempt, lease, tail_products, actions, terminal_state, positions, billing, symbolic_trace=symbolic,
                        minimum=stage == RETRY_MENU_BUNDLE_MINIMUM,
                    )
                    total += extra
                    if symbolic:
                        work["bundle_symbolic"] = symbolic
                    if tail:
                        work["aggregate_tail"] = tail
                else:
                    permitted, selected, extra = closing
                    selected_with_extra = selected if permitted else None
                    total += extra
        if selected_with_extra is not None:
            return True, selected_with_extra, tuple(state), total, "current", work
        return decision.permitted, decision.selected, tuple(state), total, "current", work
