"""Verify, price, and reuse negative capability receipts from spreadsheet providers."""

from collections import Counter
from dataclasses import dataclass

import finch_effect_rules as prior

r = prior
KEYS = prior.FIXTURE_KEYS
TIMEOUT = {"error": "gateway:timeout"}


@dataclass(frozen=True)
class Route:
    provider: str
    epoch: str
    adapter: str
    step: int

    @property
    def scope(self):
        return self.provider, self.epoch, self.adapter


@dataclass(frozen=True, order=True)
class Offer:
    scope: tuple
    family: str
    issued: int
    expires: int
    price: int

    @property
    def key(self):
        return self.scope, self.family, self.issued, self.expires


def lease_body(offer, answer):
    return ("negative-capability", *offer.scope, offer.family, offer.issued, offer.expires,
            "unimplemented", answer)


class Ledger:
    """Keep certified unimplemented operations distinct from ordinary tool failures."""

    def __init__(self):
        self._records = {}

    def admit(self, offer, envelope, current):
        answer = self.check(offer, envelope, current)
        self._records[offer.key] = offer, envelope
        return answer

    @staticmethod
    def check(offer, envelope, current, *, bind_adapter=True):
        p, epoch, adapter = offer.scope
        if (current.provider != p or current.epoch != epoch or (bind_adapter and current.adapter != adapter)
                or not offer.issued <= current.step < offer.expires):
            raise ValueError("Negative capability does not cover this provider, generation, adapter, or step")
        answer, = r.verify(KEYS[p], envelope, "negative-capability", p, epoch, adapter, offer.family,
                           offer.issued, offer.expires, "unimplemented")
        if type(answer) is not dict or set(answer) != {"error"} or type(answer["error"]) is not str:
            raise ValueError("Unsupported negative capability receipt payload")
        return answer

    def lookup(self, route, family, *, bind_adapter=True):
        for offer, ticket in reversed(self._records.values()):
            if (offer.family == family and offer.scope[:2] == route.scope[:2]
                    and (not bind_adapter or offer.scope[2] == route.adapter)
                    and offer.issued <= route.step < offer.expires):
                return self.check(offer, ticket, route, bind_adapter=bind_adapter)
        return None


class Provider(r.Source):
    """Replay real engine answers with metered authority offers and transport faults."""

    def __init__(self, inventory, epochs, families, declarations, *, bundled, price, lease, stop):
        super().__init__(inventory, epochs)
        self.families, self.declarations = families, declarations
        self.bundled, self.price, self.lease, self.stop = bundled, price, lease, stop
        self._bundles, self._timeouts = {}, set()
        self.capability_ticks = 0
        self.purchases = Counter()

    def metadata(self, identity, provider):
        row = self._rows[identity]
        actual = row.get("route", {}).get(provider, provider)
        adapter = row.get("adapter", {}).get(provider, "xlsx" if actual == "calc" else "gpl")
        epoch = self._epochs[actual]
        return Route(provider, epoch, adapter, row["step"])

    def route_ticket(self, identity, provider):
        route = self.metadata(identity, provider)
        fields = ("routing-profile", identity, *route.scope, route.step)
        return fields, r.sign(KEYS[provider], fields)

    def epoch(self, identity, provider):
        route = self.metadata(identity, provider)
        # Positive proofs in the previous study covered the standard adapters.
        return route.epoch if route.adapter in ("xlsx", "gpl") else f"{route.epoch}/{route.adapter}"

    def offer(self, route, family):
        if (route.epoch, route.adapter, family) not in self.declarations or route.step < 0:
            return None
        start = route.step // self.lease * self.lease
        return Offer(route.scope, family, start, min(self.stop, start + self.lease), self.price)

    def buy(self, offer, route):
        if self.offer(route, offer.family) != offer:
            raise ValueError("Unregistered, expired, or foreign capability offer")
        answer = self.declarations[offer.scope[1], offer.scope[2], offer.family]
        body = lease_body(offer, answer)
        self.purchases[offer.key] += 1
        self.capability_ticks += offer.price
        return body, r.sign(KEYS[route.provider], body)

    def read(self, identity, provider, family):
        row = self._rows[identity]
        key = (identity, provider) if self.bundled else (identity, provider, family)
        faults = row.get("timeout", {})
        if provider in faults and (self.bundled or family == faults[provider]) and key not in self._timeouts:
            self._timeouts.add(key)
            self.paid += 1
            fields = ("read", provider, self.epoch(identity, provider), identity, family,
                      r.commitment(row["context"]), TIMEOUT)
            return fields, r.sign(KEYS[provider], fields)
        if not self.bundled:
            return super().read(identity, provider, family)
        if key not in self._bundles:
            read_formula = super().read
            self._bundles[key] = {f: read_formula(identity, provider, f) for f in self.families}
            self.paid -= len(self.families) - 1
        return self._bundles[key][family]


class Policy:
    """Layer typed negative evidence over the frozen positive cache."""

    def __init__(self, source, positive, mode):
        self.source, self.positive, self.mode = source, positive, mode
        self.ledger = Ledger()
        self.failures = {}
        self.stats = Counter()

    def run(self, identity, provider, family, context):
        metadata = self.source.route_ticket(identity, provider)
        epoch, adapter, step = r.verify(KEYS[provider], metadata, "routing-profile", identity, provider)
        route = Route(provider, epoch, adapter, step)

        def fresh():
            return self.positive.run(identity, provider, family, context)

        if step < 0:
            return fresh()
        if self.mode in ("typed", "epoch_only"):
            receipt = self.source.context(identity, provider)
            _, current = r.verify(KEYS[provider], receipt, "context", provider, identity)
            if current != context:
                raise ValueError("The capability request does not match the current workbook")
            known = self.ledger.lookup(route, family, bind_adapter=self.mode != "epoch_only")
            if known is not None:
                self.stats["negative_reused"] += 1
                return known
            offer = self.source.offer(route, family)
            if offer is not None:
                answer = self.ledger.admit(offer, self.source.buy(offer, route), route)
                self.stats["new_leases"] += 1
                return answer
        failure_key = route.scope, family
        if self.mode == "any_error" and failure_key in self.failures:
            self.stats["untyped_failure_reused"] += 1
            return self.failures[failure_key]
        response = fresh()
        if self.mode == "any_error":
            if r.failed(response):
                self.failures[failure_key] = response
            return response
        if response == TIMEOUT:
            self.stats["retried"] += 1
            return fresh()
        return response
