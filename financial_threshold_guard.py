"""Compile weighted filing quotes into execution-time evidence certificates."""

import json
from collections.abc import Mapping
from contextlib import closing
from dataclasses import dataclass
from functools import cache
from math import isfinite

from financial_async_commit import Provider
from financial_tool_contract import sign, verify
from finch_financial_loss import Offer

COVERAGE = "atomic-filing-coverage/v1"
UNKNOWN = -1


@dataclass(frozen=True)
class ThresholdOffer(Offer):
    weights: tuple[int, ...]
    floor: int
    vetoes: tuple[str, ...]

    def __post_init__(self):
        super().__post_init__()
        if (len(self.weights) != len(self.required)
                or any(type(weight) is not int or weight <= 0 for weight in self.weights)
                or type(self.floor) is not int or not 1 <= self.floor <= sum(self.weights)):
            raise ValueError("Expected a positive weighted threshold over the quote's roles")
        if len(set(self.vetoes)) != len(self.vetoes) or set(self.vetoes) - set(self.required):
            raise ValueError("Vetoes must name distinct quote roles")

    @property
    def body(self):
        return (*super().body, self.weights, self.floor, self.vetoes)

    def support(self, state):
        low, high = 0, 0
        veto_unknown, veto_failed = False, False
        for role, weight, bit in zip(self.required, self.weights, state, strict=True):
            low += weight * (bit == 1)
            high += weight * (bit != 0)
            if role in self.vetoes:
                veto_unknown |= bit == UNKNOWN
                veto_failed |= bit == 0
        return low >= self.floor and not (veto_unknown or veto_failed), high >= self.floor and not veto_failed

    def permission(self, state, action, limit=0):
        certain, possible = self.support(state)
        unsupported_regret = self.fee if action == "claim" else 0
        supported_regret = (max(0, self.supported - self.skip) if action == "claim"
                            else max(0, self.skip - self.supported))
        enabled = tuple(regret <= limit for use, regret in ((not certain, unsupported_regret),
                                                            (possible, supported_regret)) if use)
        return enabled[0] if all(value == enabled[0] for value in enabled) else None

    def optimal(self, state):
        certain, possible = self.support(state)
        if certain != possible:
            raise ValueError("An unresolved quote has no single known support state")
        return "claim" if certain and self.supported < self.skip else "skip"


def set_bit(state, i, bit):
    return (*state[:i], bit, *state[i + 1:])


class Plan:
    """Propose a bounded-cost read schedule. A deterministic verifier decides release."""

    def __init__(self, offer, paid, order, *, shortcut=True, probabilities=None):
        if not isinstance(paid, Mapping) or any(type(rate) is not int or rate <= 0 for rate in paid.values()):
            raise ValueError("Each atomic evidence role has a positive integer price")
        if len(set(order)) != len(order) or set(order) != set(paid) or set(order) - set(offer.required):
            raise ValueError("An evidence schedule must cover exactly the attested roles")
        if probabilities is not None and (len(probabilities) != len(offer.required)
                                           or any(not isfinite(p) or not 0 < p < 1 for p in probabilities)):
            raise ValueError("Adaptive planning requires one interior probability per role")
        self.quote = offer
        self.prices = tuple(paid.get(role) for role in offer.required)
        self.order = tuple(offer.required.index(role) for role in order)
        self.shortcut = shortcut
        self.probabilities = probabilities

    def terminal(self, state, action):
        result = self.quote.permission(state, action)
        if result is not None:
            return True, result
        if not self.shortcut:
            return False, None
        # To decide if any available tests can ever settle this action, try both
        # monotone extremes of the unknown readable roles, leaving opaque roles unknown.
        pessimistic = tuple(0 if bit == UNKNOWN and price is not None else bit
                            for bit, price in zip(state, self.prices, strict=True))
        optimistic = tuple(1 if bit == UNKNOWN and price is not None else bit
                           for bit, price in zip(state, self.prices, strict=True))
        no_value = (self.quote.permission(pessimistic, action) is None
                    and self.quote.permission(optimistic, action) is None)
        return no_value, None

    def scheduler(self, action):
        order, probabilities = self.order, self.probabilities
        if probabilities is None:
            return lambda state: next(i for i in order if state[i] == UNKNOWN)

        @cache
        def remaining(state):
            if self.terminal(state, action)[0]:
                return 0, None
            return min((self.prices[i] + (1 - probabilities[i]) * remaining(set_bit(state, i, 0))[0]
                        + probabilities[i] * remaining(set_bit(state, i, 1))[0], i)
                       for i in order if state[i] == UNKNOWN)

        return lambda state: remaining(state)[1]

    def execute(self, action, read, *, seed=None):
        state = seed if seed is not None else (UNKNOWN,) * len(self.quote.required)
        taken = []
        if not self.shortcut:
            for i in self.order:
                bit = int(read(self.quote.required[i]))
                taken.append(self.quote.required[i])
                state = set_bit(state, i, bit)
            return self.quote.permission(state, action), tuple(taken), state
        choose = self.scheduler(action)
        while True:
            stop, allow = self.terminal(state, action)
            if stop:
                return allow, tuple(taken), state
            i = choose(state)
            bit = int(read(self.quote.required[i]))
            taken.append(self.quote.required[i])
            state = set_bit(state, i, bit)


class GuardProvider(Provider):
    """A queue worker can lock a set of quoted roles declared by its own authority."""

    def __init__(self, path, offer, key, paid, *, strategy, ordering=None, probabilities=None, predicate=None):
        super().__init__(path, offer, key, "worker_action")
        self.initial_rates = self.validate_rates(paid)
        self.strategy, self.ordering, self.probabilities = strategy, ordering, probabilities
        self.predicate = predicate
        self.last_reads = ()
        self.preview = None

    def validate_rates(self, rates):
        if (set(rates) - set(self.offer.required)
                or any(type(rate) is not int or rate <= 0 for rate in rates.values())):
            raise ValueError("Coverage has invalid roles or rates")
        return dict(rates)

    def initialize(self, original, unrelated, *, deployment=None):
        super().initialize(original, unrelated, deployment=deployment)
        with closing(self.connect()) as db, self.write(db):
            db.execute("CREATE TABLE worker_coverage (lease INTEGER NOT NULL, rates TEXT NOT NULL)")
            db.execute("INSERT INTO worker_coverage VALUES (0,?)", (json.dumps(self.initial_rates, sort_keys=True),))

    def reconfigure(self, paid):
        rates = json.dumps(self.validate_rates(paid), sort_keys=True)
        with closing(self.connect()) as db, self.write(db):
            self.assert_lineage(db)
            db.execute("UPDATE worker_coverage SET lease = lease + 1, rates = ?", (rates,))

    def authorize(self, db, scope):
        self.preview = tuple(int(self.read_matches(db, role)) for role in self.offer.required)
        action = self.offer.optimal(self.preview)
        if self.offer.permission(self.preview, action) is not True:
            raise ValueError("Preparation produced an inadmissible action")
        body = ("tool-action/v1", *scope.fields(), action)
        return body, sign(self.key, body)

    def coverage(self, db):
        deployment = self.assert_lineage(db)
        lease, rates = db.execute("SELECT lease, rates FROM worker_coverage").fetchone()
        terms = tuple(json.loads(rates).items())
        body = (COVERAGE, deployment, self.offer.name, self.quote, lease, terms)
        return body, sign(self.key, body)

    def advertise(self):
        with closing(self.connect()) as db:
            return self.coverage(db)

    def check_coverage(self, db, envelope):
        deployment = self.assert_lineage(db)
        lease, = db.execute("SELECT lease FROM worker_coverage").fetchone()
        items, = verify(self.key, envelope, COVERAGE, deployment, self.offer.name, self.quote, lease)
        if len(dict(items)) != len(items):
            raise ValueError("The signed coverage has duplicate roles")
        return self.validate_rates(dict(items))

    def action_allowed(self, db, action, *, short_circuit):
        rates = self.check_coverage(db, self.coverage(db))
        if self.strategy == "whole_vector" and len(rates) < len(self.offer.required):
            self.last_reads = ()
            return None, 0
        order = tuple(dict.fromkeys((*self.ordering, *self.offer.required))) if self.ordering else self.offer.required
        covered_order = tuple(role for role in order if role in rates)
        plan = Plan(self.offer, rates, covered_order,
                    shortcut=self.strategy != "materialize", probabilities=self.probabilities)
        seed = None
        if self.strategy == "provisional_blend":
            seed = tuple(UNKNOWN if role in rates else bit
                         for role, bit in zip(self.offer.required, self.preview, strict=True))
        allowed, self.last_reads, state = plan.execute(action, lambda role: self.read_matches(db, role), seed=seed)
        if self.predicate is not None and self.predicate(self.offer, state, action) is not allowed:
            return None, len(self.last_reads)
        return allowed, len(self.last_reads)
