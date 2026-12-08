"""Authorize quoted actions under a per-backend-spell decision regret budget."""

from collections import Counter
from dataclasses import dataclass
from functools import cache
from secrets import token_bytes

from finch_drift_renewal import r, distinct
from finch_capability_discovery import OK


ACTIONS = ("skip", "claim")


@dataclass(frozen=True)
class Offer:
    name: str
    required: tuple[str, ...]
    skip: int
    supported: int
    fee: int

    def __post_init__(self):
        if not self.required or self.required != distinct(self.required):
            raise ValueError("An offer requires one or more distinct functions")
        if any(type(value) is not int or value < 0 for value in (self.skip, self.supported, self.fee)):
            raise ValueError("Invoice terms must be nonnegative integer ticks")

    @property
    def body(self):
        return self.name, self.required, self.skip, self.supported, self.fee

    def costs(self, signature):
        claim = self.supported if all(signature[f] == OK for f in self.required) else self.skip + self.fee
        return self.skip, claim


@dataclass(frozen=True)
class Prices:
    point: int
    full: int
    decision: int

    def __post_init__(self):
        if any(type(price) is not int or price < 1 for price in self.body):
            raise ValueError("Evidence prices must be positive integer ticks")

    @property
    def body(self):
        return self.point, self.full, self.decision

    def charge(self, query):
        return getattr(self, query[0])


@dataclass(frozen=True)
class Policy:
    mode: str
    limit: int = 0
    decision_quote: bool = False
    feedback: bool = False
    economic: bool = False

    def __post_init__(self):
        if self.mode not in ("fresh", "raw", "sticky", "count", "loss", "myopic"):
            raise ValueError("Unknown policy")
        if type(self.limit) is not int or self.limit < 0:
            raise ValueError("Invalid exposure budget")


class QuotedDecision:
    def __init__(self, offer, signatures):
        self.offer, self.signatures = offer, signatures
        self.costs = {world: offer.costs(status) for world, status in signatures.items()}
        self.losses = {world: tuple(value - min(costs) for value in costs)
                       for world, costs in self.costs.items()}
        if any(tuple(status) != tuple(next(iter(signatures.values()))) for status in signatures.values()):
            raise ValueError("Backend signatures must expose the same ordered functions")

    def observe(self, world, query):
        kind, target = query
        profile = self.signatures[world]
        if kind == "point" and target in profile:
            return profile[target]
        if kind == "full" and target is None:
            return tuple(profile[f] for f in self.offer.required)
        if kind == "decision" and target is None:
            return tuple(action for action, loss in zip(ACTIONS, self.losses[world]) if loss == 0)
        if kind == "settle" and target in ACTIONS:
            return self.costs[world][ACTIONS.index(target)]
        raise ValueError("Invalid evidence query")

    def partitions(self, worlds, query):
        groups = {}
        for world in worlds:
            groups.setdefault(self.observe(world, query), []).append(world)
        return tuple(tuple(group) for group in groups.values())


class Provider:
    """A trusted test environment with an immutable backend within each view."""

    def __init__(self, workflow, signatures, offers, actual, prices, key=None):
        if not offers or len(offers) != len(actual) or not set(actual) <= signatures.keys():
            raise ValueError("Expected a nonempty schedule of registered profiles")
        self.workflow, self.signatures, self.prices = workflow, signatures, prices
        self.offers, self.actual = tuple(offers), tuple(actual)
        self.key = token_bytes() if key is None else key
        self.index, self.serial, self.committed = -1, 0, True

    def open(self):
        body = ("financial-loss-workflow", self.workflow, r.commitment(self.signatures),
                r.commitment(tuple(offer.body for offer in self.offers)), self.prices.body)
        return body, r.sign(self.key, body)

    def start(self, index):
        if not self.committed or index != self.index + 1 or index >= len(self.offers):
            raise ValueError("Unexpected decision view")
        self.index, self.committed = index, False
        self.decision = QuotedDecision(self.offers[index], self.signatures)
        self.offer_hash = r.commitment(self.offers[index].body)

    def _issue(self, query, charge):
        if self.committed:
            raise ValueError("The view has no active decision")
        answer = self.decision.observe(self.actual[self.index], query)
        self.serial += 1
        body = ("financial-loss-evidence", self.workflow, self.index, self.offer_hash, self.serial,
                query, answer, charge)
        return body, r.sign(self.key, body)

    def request(self, query):
        if query[0] not in ("point", "full", "decision"):
            raise ValueError("Unknown diagnostic")
        return self._issue(query, self.prices.charge(query))

    def settle(self, action):
        if action not in ACTIONS:
            raise ValueError("Unknown settlement action")
        ticket = self._issue(("settle", action), 0)
        self.committed = True
        return ticket


class Ledger:
    """Debit each compatible possibility and renew only from authenticated exclusion."""

    def __init__(self, provider, opening, policy):
        self.key, self.workflow, self.prices = provider.key, provider.workflow, provider.prices
        self.signatures, self.offers = provider.signatures, provider.offers
        terms = (r.commitment(self.signatures), r.commitment(tuple(offer.body for offer in self.offers)),
                 self.prices.body)
        if r.verify(self.key, opening, "financial-loss-workflow", self.workflow) != terms:
            raise ValueError("Offer or profile registry differs from the opening quote")
        self.policy = policy
        self.exposure = dict.fromkeys(self.signatures, 0)
        self.nominal = tuple(self.signatures)
        self.index, self.serial = -1, 0
        self.action, self.complete = None, True
        self.metrics = Counter()

    def start(self, index):
        if not self.complete or index != self.index + 1 or index >= len(self.offers):
            raise ValueError("Unexpected ledger view")
        self.index = index
        self.decision = QuotedDecision(self.offers[index], self.signatures)
        self.offer_hash = r.commitment(self.offers[index].body)
        self.worlds = tuple(self.signatures)
        self.action, self.complete = None, False

    def read(self, ticket, query):
        prefix = "financial-loss-evidence", self.workflow, self.index, self.offer_hash
        serial, observed, answer, charge = r.verify(self.key, ticket, *prefix)
        if serial <= self.serial or observed != query or self.complete:
            raise ValueError("Evidence was reused or belongs to another query")
        settles = query[0] == "settle"
        if (settles and self.action != query[1]) or (not settles and self.action is not None):
            raise ValueError("Evidence is out of order for the authorization")
        if charge != (0 if settles else self.prices.charge(query)):
            raise ValueError("Evidence invoice differs from its quote")
        inside = tuple(w for w in self.worlds if self.decision.observe(w, query) == answer)
        if not inside:
            raise ValueError("Evidence contradicts the within-view registry")
        self.serial = serial
        if not settles:
            self.metrics.update({query[0]: 1, "evidence_ticks": charge})
        if not settles or self.policy.feedback:
            nominal = tuple(w for w in self.nominal if w in inside)
            self.metrics["contradictions"] += not nominal
            self.nominal = nominal or inside
            for excluded in set(self.worlds) - set(inside):
                self.exposure[excluded] = 0
            self.worlds = inside
        self.complete = settles
        return answer

    def risk(self, world, action):
        loss = self.decision.losses[world][ACTIONS.index(action)]
        return int(loss > 0) if self.policy.mode == "count" else loss

    def admissible(self, worlds):
        mode = self.policy.mode
        if mode == "sticky":
            return ACTIONS
        if mode in ("raw", "fresh") and len(self.decision.partitions(worlds, ("full", None))) != 1:
            return ()
        return tuple(a for a in ACTIONS if all(
            (0 if mode == "myopic" else self.exposure[w]) + self.risk(w, a) <= self.policy.limit
            for w in worlds))

    def next_query(self):
        families = next(iter(self.signatures.values()))
        queries = [("full", None), *(("point", f) for f in families)]
        if self.policy.decision_quote:
            queries.append(("decision", None))

        @cache
        def solve(worlds):
            candidates = self.admissible(worlds)
            if candidates and not self.policy.economic:
                return 0, None
            options = []
            if candidates:
                options.append((min(self.worst_local(worlds, a) for a in candidates), -1, None))
            for rank, query in enumerate(queries):
                branches = self.decision.partitions(worlds, query)
                if len(branches) > 1:
                    cost = self.prices.charge(query) + max(solve(branch)[0] for branch in branches)
                    options.append((cost, rank, query))
            if not options:
                raise ValueError("No diagnostic can certify a financially safe action")
            cost, _, query = min(options)
            return cost, query

        return solve(self.worlds)[1]

    def authorize(self, action):
        if self.action is not None or self.complete or action not in self.admissible(self.worlds):
            raise ValueError("Action exceeds the registered decision limit")
        self.action = action
        for world in self.worlds:
            self.exposure[world] += self.risk(world, action)

    def worst_local(self, worlds, action):
        return max(self.decision.losses[w][ACTIONS.index(action)] for w in worlds)

    def recommend(self):
        def rank(action):
            risk = self.worst_local(self.worlds, action) if self.policy.economic else 0
            nominal = sum(self.decision.costs[w][ACTIONS.index(action)] for w in self.nominal)
            return risk, nominal

        return min(self.admissible(self.worlds), key=rank)


def run(provider, policy, trace=False):
    ledger = Ledger(provider, provider.open(), policy)
    totals = Counter()
    previous, spell, worst, events = None, 0, 0, []
    for index, actual in enumerate(provider.actual):
        if actual != previous:
            previous, spell = actual, 0
        provider.start(index)
        ledger.start(index)
        queries = []
        if policy.mode == "fresh":
            query = ("full", None)
            ledger.read(provider.request(query), query)
            queries.append(query)
        while (query := ledger.next_query()) is not None:
            ledger.read(provider.request(query), query)
            queries.append(query)
        action = ledger.recommend()
        unverified_facts = len(ledger.decision.partitions(ledger.worlds, ("full", None))) > 1
        universal = all(ledger.risk(w, action) == 0 for w in ledger.worlds)
        pre_settlement = (ledger.nominal, ledger.worlds, ledger.exposure.copy()) if trace else None
        ledger.authorize(action)
        charge = ledger.read(provider.settle(action), ("settle", action))
        regret = charge - min(ledger.decision.costs[actual])
        spell += regret
        worst = max(worst, spell)
        totals.update(views=1, paid_ticks=charge, regret_ticks=regret, wrong=int(regret > 0),
                      claim=int(action == "claim"), safe_despite_fact_disagreement=int(unverified_facts and universal),
                      bad_claim=int(regret > 0 and action == "claim"), missed_claim=int(regret > 0 and action == "skip"))
        if trace:
            events.append(dict(view=index, offer=provider.offers[index].body, actual=actual, action=action,
                               evidence=queries, before=pre_settlement, paid=charge, regret=regret, spell=spell))
    for metric in ("point", "full", "decision", "evidence_ticks", "contradictions"):
        totals[metric] = ledger.metrics[metric]
    totals["invoice_ticks"] = totals["paid_ticks"] + totals["evidence_ticks"]
    totals["avoidable_ticks"] = totals["regret_ticks"] + totals["evidence_ticks"]
    totals["worst_spell_regret"] = worst
    return dict(totals), events
