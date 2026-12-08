"""Track bounded decision regret over binary capability assignments without listing profiles."""

from finch_financial_loss import ACTIONS, OK
from finch_financial_open_registry import UNAVAILABLE


class DiagramCapacity(RuntimeError):
    """The diagram cannot grow further within its configured limit."""


class Diagram:
    """Reduced ordered Boolean decision diagrams backed by canonical nodes."""

    def __init__(self, max_nodes=None):
        self.max_nodes = max_nodes
        self.nodes = [None, None]
        self.unique = {}
        self.memo = {}
        self.negated = {0: 1, 1: 0}

    def node(self, variable, low, high):
        if low == high:
            return low
        key = variable, low, high
        if key not in self.unique:
            if self.max_nodes is not None and len(self.nodes) - 2 >= self.max_nodes:
                raise DiagramCapacity("The binary decision diagram reached its node limit")
            self.unique[key] = len(self.nodes)
            self.nodes.append(key)
        return self.unique[key]

    def negate(self, root):
        if root not in self.negated:
            variable, low, high = self.nodes[root]
            result = self.node(variable, self.negate(low), self.negate(high))
            self.negated[root] = result
            self.negated[result] = root
        return self.negated[root]

    def combine(self, left, right, both):
        left, right = sorted((left, right))
        if left == right:
            return left
        if left == 0:
            return 0 if both else right
        if left == 1:
            return right if both else 1
        key = left, right, both
        if key not in self.memo:
            lv, ll, lh = self.nodes[left]
            rv, rl, rh = self.nodes[right]
            top = min(lv, rv)
            if lv > top:
                ll = lh = left
            if rv > top:
                rl = rh = right
            self.memo[key] = self.node(top, self.combine(ll, rl, both), self.combine(lh, rh, both))
        return self.memo[key]

    def intersect(self, left, right):
        return self.combine(left, right, True)

    def unite(self, left, right):
        return self.combine(left, right, False)

    def value(self, root, choices):
        while root > 1:
            variable, low, high = self.nodes[root]
            root = high if choices[variable] else low
        return bool(root)

    def reachable(self, roots):
        live = set()
        todo = list(roots)
        while todo:
            node = todo.pop()
            if node > 1 and node not in live:
                live.add(node)
                todo.extend(self.nodes[node][1:])
        return len(live)


class Exposure:
    """Partition all capability assignments by their bounded accumulated regret."""

    def __init__(self, families, cap, max_nodes=None):
        if not families or len(set(families)) != len(families) or type(cap) is not int or cap < 0:
            raise ValueError("Expected distinct capabilities and a nonnegative integer budget")
        self.diagram = Diagram(max_nodes)
        self.offsets = {f: i for i, f in enumerate(families)}
        self.cap = cap
        self.buckets = [1] + [0] * cap
        self.offer, self.action = None, None

    def start(self, offer):
        if self.offer is not None:
            raise ValueError("An earlier decision has no authenticated settlement")
        if set(offer.required) - self.offsets.keys():
            raise ValueError("Offer names an unregistered capability")
        self.offer = offer
        self.worlds = 1
        self.support = 1
        for family in offer.required:
            self.support = self.diagram.intersect(self.support, self.literal(family, OK))
        self.regret = {action: self.regrets(i) for i, action in enumerate(ACTIONS)}

    def literal(self, name, status):
        if name not in self.offsets or status not in (OK, UNAVAILABLE):
            raise ValueError("Expected a registered binary capability outcome")
        return self.diagram.node(self.offsets[name], int(status == UNAVAILABLE), int(status == OK))

    def costs(self, supported):
        claim = self.offer.supported if supported else self.offer.skip + self.offer.fee
        return self.offer.skip, claim

    def regrets(self, index):
        result = {}
        for possible, mask in ((True, self.support), (False, self.diagram.negate(self.support))):
            costs = self.costs(possible)
            regret = costs[index] - min(costs)
            result[regret] = self.diagram.unite(result.get(regret, 0), mask)
        return result

    def compatible(self, query, outcome):
        kind, target = query
        if kind == "point":
            return self.literal(target, outcome)
        if kind == "full" and len(outcome) == len(self.offer.required):
            mask = 1
            for f, status in zip(self.offer.required, outcome):
                mask = self.diagram.intersect(mask, self.literal(f, status))
            return mask
        if kind in ("decision", "settle"):
            mask = 0
            for supported, options in ((True, self.support), (False, self.diagram.negate(self.support))):
                costs = self.costs(supported)
                if kind == "decision":
                    expected = tuple(a for a, charge in zip(ACTIONS, costs) if charge == min(costs))
                else:
                    expected = costs[ACTIONS.index(target)]
                if outcome == expected:
                    mask = self.diagram.unite(mask, options)
            return mask
        raise ValueError("Unknown binary capability diagnostic")

    def observe(self, query, outcome):
        """Consume an already authenticated diagnostic or settlement."""
        if self.offer is None or (query[0] == "settle") != (self.action is not None):
            raise ValueError("Diagnostic and settlement must follow the active view order")
        if query[0] == "settle" and query[1] != self.action:
            raise ValueError("Settlement must match the authorized action")
        inside = self.diagram.intersect(self.worlds, self.compatible(query, outcome))
        if not inside:
            raise ValueError("Evidence is inconsistent with the active quote")
        self.worlds = inside
        self.buckets = [self.diagram.intersect(group, inside) for group in self.buckets]
        self.buckets[0] = self.diagram.unite(self.buckets[0], self.diagram.negate(inside))
        if query[0] == "settle":
            self.offer, self.action = None, None

    def violations(self, action):
        violating = 0
        for regret, mask in self.regret[action].items():
            for bucket in self.buckets[max(0, self.cap + 1 - regret):]:
                violating = self.diagram.unite(violating, self.diagram.intersect(mask, bucket))
        return self.diagram.intersect(violating, self.worlds)

    def admissible(self):
        if self.offer is None or self.action is not None:
            raise ValueError("There is no decision to authorize in this view")
        return tuple(action for action in ACTIONS if not self.violations(action))

    def authorize(self, action):
        if action not in self.admissible():
            raise ValueError("Action exceeds the symbolic regret budget")
        self.action = action
        next_buckets = [self.diagram.negate(self.worlds)] + [0] * self.cap
        for regret, mask in self.regret[action].items():
            compatible_mask = self.diagram.intersect(mask, self.worlds)
            for value, bucket in enumerate(self.buckets[:max(0, self.cap + 1 - regret)]):
                intersected = self.diagram.intersect(bucket, compatible_mask)
                next_buckets[value + regret] = self.diagram.unite(next_buckets[value + regret], intersected)
        self.buckets = next_buckets
