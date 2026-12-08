"""Certify competing tiered quotes under shared, partially observable evidence."""

from dataclasses import asdict, dataclass
from functools import cache, cached_property

from finch_symbolic_exposure import Diagram

UNKNOWN = -1
SKIP = "skip"


@dataclass(frozen=True)
class Tier:
    price: int
    floor: int
    weights: tuple[int, ...]
    mandatory: tuple[str, ...] = ()

    def qualifies(self, names, world):
        points = sum(w for w, bit in zip(self.weights, world, strict=True) if bit == 1)
        selected = {role for role, bit in zip(names, world, strict=True) if bit == 1}
        return points >= self.floor and set(self.mandatory) <= selected


@dataclass(frozen=True)
class Alternative:
    name: str
    fee: int
    tiers: tuple[Tier, ...]


@dataclass(frozen=True)
class Quote:
    name: str
    required: tuple[str, ...]
    skip: int
    choices: tuple[Alternative, ...]
    evidence_schema: str | None = None

    def __post_init__(self):
        if (not self.name or not self.required or len(set(self.required)) != len(self.required)
                or "unrelated" in self.required):
            raise ValueError("Expected a quote with distinct source roles")
        if self.evidence_schema is not None and (type(self.evidence_schema) is not str or not self.evidence_schema):
            raise ValueError("An evidence schema identifier must be a nonempty string")
        names = self.actions
        if len(set(names)) != len(names) or len(names) < 2 or any(not entry for entry in names):
            raise ValueError("Expected distinct registered actions")
        if type(self.skip) is not int or self.skip < 0:
            raise ValueError("Invalid skip cost")
        for option in self.choices:
            if type(option.fee) is not int or option.fee <= 0 or not option.tiers:
                raise ValueError("Each claim requires a positive failure fee and at least one tier")
            for tier in option.tiers:
                if (len(tier.weights) != len(self.required)
                        or any(type(weight) is not int or weight < 0 for weight in tier.weights)
                        or type(tier.floor) is not int or not 1 <= tier.floor <= sum(tier.weights)
                        or set(tier.mandatory) - set(self.required)
                        or type(tier.price) is not int or not 0 <= tier.price < self.skip):
                    raise ValueError("Invalid tier terms")

    @property
    def actions(self):
        return (SKIP, *(option.name for option in self.choices))

    @property
    def body(self):
        body = asdict(self)
        if self.evidence_schema is None:
            del body["evidence_schema"]
        return body

    @classmethod
    def from_json(cls, data):
        options = tuple(Alternative(c["name"], c["fee"], tuple(
            Tier(t["price"], t["floor"], tuple(t["weights"]), tuple(t["mandatory"])) for t in c["tiers"]
        )) for c in data["choices"])
        return cls(data["name"], tuple(data["required"]), data["skip"], options, data.get("evidence_schema"))

    def prices(self, state):
        if len(state) != len(self.required) or any(x not in (0, 1) for x in state):
            raise ValueError("An oracle price requires a fully observed state")
        return {SKIP: self.skip, **{
            option.name: min((tier.price for tier in option.tiers if tier.qualifies(self.required, state)),
                             default=self.skip + option.fee) for option in self.choices
        }}


class Certificate:
    """Represent each action's cost buckets over one joint set of evidence worlds."""

    def __init__(self, quote, limit=0, max_nodes=50000, *, fixed=None, minimum=False):
        if type(limit) is not int or limit < 0:
            raise ValueError("Expected a nonnegative regret budget")
        if fixed is not None and (len(fixed) != len(quote.required)
                                  or any(bit not in (UNKNOWN, 0, 1) for bit in fixed)):
            raise ValueError("Invalid initial quote evidence")
        self.quote = quote
        self.fixed = tuple(fixed) if fixed is not None else None
        self.diagram = Diagram(max_nodes=max_nodes)
        self.thresholds = {}
        if minimum and limit:
            raise ValueError("Minimum-price compilation requires zero regret")
        self.bad = self.minimum_bad() if minimum else self.regret_bad(limit)
        self.good = {action: self.diagram.negate(root) for action, root in self.bad.items()}

    @cached_property
    def buckets(self):
        return {SKIP: {self.quote.skip: 1}, **{o.name: self.option_buckets(o) for o in self.quote.choices}}

    def regret_bad(self, limit):
        bad = dict.fromkeys(self.quote.actions, 0)
        for action, own in self.buckets.items():
            for other, alternatives in self.buckets.items():
                if action == other:
                    continue
                for price, region in own.items():
                    for alternative, other_region in alternatives.items():
                        if price - alternative > limit:
                            violates = self.diagram.intersect(region, other_region)
                            bad[action] = self.diagram.unite(bad[action], violates)
        return bad

    def minimum_bad(self):
        """Use nested affordability predicates to detect a strictly better offer."""
        priced = {}
        for option in self.quote.choices:
            for tier in option.tiers:
                priced.setdefault(tier.price, []).append((option.name, tier))
        affordable = dict.fromkeys(self.quote.actions, 0)
        bad = dict(affordable)
        market = 0
        for price in sorted(priced):
            for action, tier in priced[price]:
                eligible = self.threshold(tier)
                affordable[action] = self.diagram.unite(affordable[action], eligible)
                market = self.diagram.unite(market, eligible)
            for action, region in affordable.items():
                inferior = self.diagram.intersect(market, self.diagram.negate(region))
                bad[action] = self.diagram.unite(bad[action], inferior)
        for action in bad:
            if action != SKIP:
                bad[action] = self.diagram.unite(bad[action], self.diagram.negate(affordable[action]))
        return bad

    def threshold(self, tier):
        @cache
        def build(i, remaining):
            if i == len(tier.weights):
                return int(remaining == 0)
            optional = self.quote.required[i] not in tier.mandatory
            known = self.fixed[i] if self.fixed is not None else UNKNOWN
            if known == 0:
                return build(i + 1, remaining) if optional else 0
            high = max(0, remaining - tier.weights[i])
            if known == 1:
                return build(i + 1, high)
            return self.diagram.node(i, build(i + 1, remaining) if optional else 0, build(i + 1, high))
        if tier not in self.thresholds:
            self.thresholds[tier] = build(0, tier.floor)
        return self.thresholds[tier]

    def option_buckets(self, option):
        remaining, prices = 1, {}
        for tier in sorted(option.tiers, key=lambda x: x.price):
            match = self.threshold(tier)
            bucket = self.diagram.intersect(remaining, match)
            prices[tier.price] = self.diagram.unite(prices.get(tier.price, 0), bucket)
            remaining = self.diagram.intersect(remaining, self.diagram.negate(match))
        prices[self.quote.skip + option.fee] = remaining
        return prices

    def feasible(self, root, state):
        width = len(self.quote.required)
        if len(state) != width or any(bit not in (UNKNOWN, 0, 1) for bit in state):
            raise ValueError("Invalid partial evidence")
        if self.fixed is not None and any(bit != UNKNOWN and bit != state[i] for i, bit in enumerate(self.fixed)):
            raise ValueError("The partial evidence dropped or contradicted a fixed observation")
        diagram = self.diagram

        @cache
        def visit(node):
            if node < 2:
                return bool(node)
            i, low, high = diagram.nodes[node]
            bit = state[i]
            if bit == UNKNOWN:
                return visit(low) or visit(high)
            return visit(high if bit else low)

        return visit(root)

    def permission(self, action, state):
        bad = self.bad[action]
        if not self.feasible(bad, state):
            return True
        if not self.feasible(self.good[action], state):
            return False
        return None

    def worst_regret(self, action, state):
        loss = 0
        for other in self.quote.actions:
            if other == action:
                continue
            for own, own_region in self.buckets[action].items():
                for rival, rival_region in self.buckets[other].items():
                    if own - rival > loss and self.feasible(self.diagram.intersect(own_region, rival_region), state):
                        loss = own - rival
        return loss

    def decidable(self, action, readable):
        """Project unreadable roles away to find visible states that decide the action."""
        diagram = self.diagram
        protected = frozenset(self.quote.required.index(role) for role in readable)

        @cache
        def project(node):
            if node < 2:
                return node
            i, low, high = diagram.nodes[node]
            left, right = project(low), project(high)
            return diagram.node(i, left, right) if i in protected else diagram.unite(left, right)

        bad = self.bad[action]
        certain_bad = diagram.negate(project(self.good[action]))
        certain_good = diagram.negate(project(bad))
        return diagram.unite(certain_bad, certain_good)


def complete(state, missing):
    return tuple(missing if bit == UNKNOWN else bit for bit in state)


def endpoints(quote, state):
    return quote.prices(complete(state, 0)), quote.prices(complete(state, 1))


def interval_permission(quote, action, state):
    worst, best = endpoints(quote, state)
    rivals = [other for other in quote.actions if other != action]
    if worst[action] <= min(best[other] for other in rivals):
        return True
    if best[action] > min(worst[other] for other in rivals):
        return False
    return None


def corner_permission(quote, action, state):
    # This intentionally weak control assumes endpoint comparisons determine relative cost.
    wins = tuple(result[action] == min(result.values()) for result in endpoints(quote, state))
    return wins[0] if wins[0] == wins[1] else None
