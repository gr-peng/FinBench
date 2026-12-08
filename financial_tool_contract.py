"""An executable contract for pricing decisions under partial tool evidence."""

from dataclasses import dataclass
from functools import cache
from itertools import product

from finch_financial_loss import ACTIONS
from finch_release_revalidation import commitment, sign, verify


class ScopeChanged(ValueError):
    """A prepared decision no longer matches the provider's action lease."""


@dataclass(frozen=True)
class Scope:
    tool: str
    lease: str
    request: str
    quote: str

    def __post_init__(self):
        if any(not isinstance(val, str) or not val for val in self.fields()):
            raise ValueError("A tool scope requires populated identifiers")

    def fields(self):
        return self.tool, self.lease, self.request, self.quote


@dataclass(frozen=True)
class Channel:
    """Provider-observable partition of a finite set of decision states."""

    name: str
    cost: int
    projection: tuple

    def __post_init__(self):
        if not self.name or type(self.cost) is not int or self.cost < 0 or not self.projection:
            raise ValueError("A registered channel needs a name, nonnegative cost, and projection")
        if any(type(item) not in (bool, int, str) for item in self.projection):
            raise ValueError("Channel outcomes must be typed scalar values")


def standard_channels(roles, costs):
    if set(roles) & {"all_current", "current_count", "materialize"}:
        raise ValueError("Role identifiers cannot shadow aggregate evidence channels")
    worlds = tuple(product((False, True), repeat=len(roles)))
    standard = {name: tuple(w[i] for w in worlds) for i, name in enumerate(roles)}
    standard["all_current"] = tuple(all(w) for w in worlds)
    standard["current_count"] = tuple(sum(w) for w in worlds)
    standard["materialize"] = tuple("".join(str(int(x)) for x in w) for w in worlds)
    if set(costs) - standard.keys():
        raise ValueError("Unknown evidence channel")
    return tuple(Channel(name, cost, standard[name]) for name, cost in costs.items())


class Contract:
    """Evaluate action validity independently of the model's proposed explanation."""

    def __init__(self, key, scope, offer, channels, *, limit=0):
        if type(limit) is not int or limit < 0 or commitment(offer.body) != scope.quote:
            raise ValueError("Invalid decision limit or scope price")
        self.key, self.scope, self.offer, self.limit = key, scope, offer, limit
        self.states = tuple(product((False, True), repeat=len(offer.required)))
        self.channels = {c.name: c for c in channels}
        if len(channels) != len(self.channels) or any(len(ch.projection) != len(self.states) for ch in channels):
            raise ValueError("Each registered channel must cover the complete state space")
        self.possible = tuple(range(len(self.states)))
        self.received = set()
        self.issued = None

    @property
    def receipt_scope(self):
        return "tool-evidence/v1", *self.scope.fields()

    def receipt(self, source, channel, raw):
        body = *self.receipt_scope, source, channel, raw, self.channels[channel].cost
        return body, sign(self.key, body)

    def observe(self, ticket):
        body, signature = ticket
        source, name, value, cost = verify(self.key, (tuple(body), signature), *self.receipt_scope)
        if not isinstance(source, str) or source in self.received or self.issued is not None:
            raise ValueError("Expected unused evidence for an unsettled scope")
        ch = self.channels.get(name)
        if ch is None or type(cost) is not int or ch.cost != cost:
            raise ValueError("Channel or quote was not advertised")
        surviving = tuple(i for i in self.possible if type(ch.projection[i]) is type(value) and ch.projection[i] == value)
        if not surviving:
            raise ValueError("The receipt contradicts the registered semantics")
        self.possible = surviving
        self.received.add(source)
        return cost

    def admissible(self, candidates=None):
        current = self.possible if candidates is None else candidates
        if not current:
            raise ValueError("An empty belief cannot authorize an action")
        return tuple(action for j, action in enumerate(ACTIONS) if all(
            self.regret(i)[j] <= self.limit for i in current))

    def regret(self, i):
        claim = self.offer.supported if all(self.states[i]) else self.offer.skip + self.offer.fee
        return self.offer.skip - min(self.offer.skip, claim), claim - min(self.offer.skip, claim)

    def plan(self):
        @cache
        def solve(states):
            if self.admissible(states):
                return 0, None
            alternatives = []
            for name, channel in self.channels.items():
                pieces = {}
                for i in states:
                    symbol = channel.projection[i]
                    pieces.setdefault((type(symbol), symbol), []).append(i)
                if len(pieces) < 2:
                    continue
                remaining = [solve(tuple(part))[0] for part in pieces.values()]
                if all(cost is not None for cost in remaining):
                    alternatives.append((channel.cost + max(remaining), name))
            return min(alternatives) if alternatives else (None, None)

        return solve(self.possible)

    def authorize(self, action):
        if self.issued is not None or action not in self.admissible():
            raise ValueError("Action exceeds the verified decision contract")
        self.issued = action
        body = "tool-action/v1", *self.scope.fields(), action
        return body, sign(self.key, body)


class Settlement:
    """Consume a one-use authorization while the provider holds its action lease."""

    def __init__(self, key, request, current_scope, *, effect=None):
        self.key, self.request, self.current_scope = key, request, current_scope
        self.action = None
        self.effect = effect

    def settle(self, ticket):
        if self.action is not None:
            raise ValueError("The request already settled")
        now = self.current_scope()
        if now.request != self.request:
            raise ScopeChanged("Settlement is bound to another request")
        body, signature = ticket
        tool, lease, request, quote, action = verify(self.key, (tuple(body), signature), "tool-action/v1")
        if (tool, lease, request, quote) != now.fields():
            raise ScopeChanged("Authorization expired before commitment")
        if action not in ACTIONS:
            raise ValueError("Unregistered action")
        if self.effect is not None:
            self.effect(now, action)
        self.action = action
        return action
