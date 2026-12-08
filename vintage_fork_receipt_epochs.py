"""Online receipt learning with separate scope and delivery generations."""

from collections import Counter, deque
from dataclasses import dataclass
from functools import reduce
from operator import or_

from vintage_fork_probe_policy import DELIVERIES, FIELD_MASK, KINDS
from vintage_fork_receipt_policy import action


@dataclass(frozen=True)
class Signals:
    global_epoch: int
    scope_epochs: tuple
    clock_epochs: tuple


@dataclass(frozen=True)
class Contract:
    fields: tuple
    late: tuple
    signals: Signals

    def evolve(self, fields, late):
        scopes = tuple(epoch + int(old != new) for old, new, epoch in
                       zip(self.fields, fields, self.signals.scope_epochs, strict=True))
        clocks = tuple(epoch + int(old != new) for old, new, epoch in
                       zip(self.late, late, self.signals.clock_epochs, strict=True))
        return Contract(tuple(fields), tuple(late), Signals(self.signals.global_epoch + 1, scopes, clocks))


@dataclass(frozen=True)
class Request:
    notice: int
    channel: int
    edition: int
    fields: tuple
    published_revision: int
    announced: Signals | None


@dataclass(frozen=True)
class Receipt:
    scope_token: tuple
    scope_epoch: int
    revision: int
    value: int

    def identity(self):
        return self.scope_token, self.scope_epoch, self.revision


@dataclass(frozen=True)
class Order:
    request: Request
    receipt: Receipt
    authoritative: Signals
    operating_fee: int


def projection(fields, mask):
    return tuple(value for i, value in enumerate(fields) if mask & (1 << i))


def changed_fields(left, right):
    return sum(1 << i for i, (a, b) in enumerate(zip(left, right, strict=True)) if a != b)


RESET = ("none", "global", "scope_only", "factored")
HITS = ("conditional", "learned_push")
VISIBILITY = ("current", "late", "purchase_only")


@dataclass(frozen=True)
class Rule:
    reset: str
    hits: str
    audit_every: int = 0


def parse(program):
    if not isinstance(program, dict) or set(program) != set(VISIBILITY):
        raise ValueError("Expected a policy for every announcement interface")
    output = {}
    for source, values in program.items():
        if not isinstance(values, dict) or set(values) != {"reset", "hits", "audit_every"}:
            raise ValueError("Expected three executable policy fields")
        r = Rule(**values)
        if r.reset not in RESET or r.hits not in HITS or type(r.audit_every) is not int or not 0 <= r.audit_every <= 20:
            raise ValueError("A policy field is outside the registered rule space")
        output[source] = r
    return output


class Harness:
    """Select cache matches from learned public keys. An authority meters any validation."""

    def __init__(self, rule, capacity):
        self.rule = rule
        self.masks = [set(range(FIELD_MASK + 1)) for _ in KINDS]
        self.prompt = [False] * len(DELIVERIES)
        self.scopes = [0] * len(KINDS)
        self.clocks = [0] * len(DELIVERIES)
        self.global_epoch = 0
        self.saved = [deque(maxlen=capacity) for _ in KINDS]
        self.evidence = [deque(maxlen=32) for _ in KINDS]
        self.hits = 0

    def invalidate_scope(self, notice):
        self.masks[notice] = set(range(FIELD_MASK + 1))
        evicted = len(self.saved[notice])
        self.saved[notice].clear()
        self.evidence[notice].clear()
        return evicted

    def receive(self, signals):
        evicted = 0
        if signals is None or self.rule.reset == "none":
            return evicted
        if self.rule.reset == "global":
            if signals.global_epoch > self.global_epoch:
                self.global_epoch = signals.global_epoch
                self.prompt = [False] * len(DELIVERIES)
                evicted = sum(self.invalidate_scope(n) for n in range(len(KINDS)))
            return evicted
        for notice, epoch in enumerate(signals.scope_epochs):
            if epoch > self.scopes[notice]:
                self.scopes[notice] = epoch
                evicted += self.invalidate_scope(notice)
        if self.rule.reset == "factored":
            for channel, epoch in enumerate(signals.clock_epochs):
                if epoch > self.clocks[channel]:
                    self.clocks[channel] = epoch
                    self.prompt[channel] = False
        return evicted

    def candidate(self, request):
        mask = reduce(or_, self.masks[request.notice], 0)
        key = projection(request.fields, mask)
        # Match again under the current learned projection, retaining valid warm entries after coarsening.
        for fields, receipt in reversed(self.saved[request.notice]):
            if projection(fields, mask) == key:
                return receipt
        return None

    def hit_path(self, request, candidate):
        if candidate is None:
            return "fresh"
        self.hits += 1
        audit = self.rule.audit_every and self.hits % self.rule.audit_every == 0
        if self.rule.hits == "conditional" or not self.prompt[request.channel] or audit:
            return "conditional"
        return "fresh" if candidate.revision < request.published_revision else "push"

    def observe_purchase(self, request, receipt):
        notice, channel = request.notice, request.channel
        candidates = self.masks[notice]
        for fields, older in self.evidence[notice]:
            if older.scope_epoch != receipt.scope_epoch:
                continue
            difference = changed_fields(fields, request.fields)
            equal = older.scope_token == receipt.scope_token
            tighter = {mask for mask in candidates if bool(mask & difference) != equal}
            if tighter:
                candidates = tighter
        self.masks[notice] = candidates
        self.evidence[notice].append((request.fields, receipt))
        self.saved[notice].append((request.fields, receipt))
        # A receipt that proves a new material revision at this release witnesses the delivery clock.
        if 0 < receipt.revision == request.edition == request.published_revision:
            self.prompt[channel] = True


def settle(order, cached, route, quote_fee, stamp_fee):
    """Pay for the authoritative operation before exposing its result."""
    actual = order.receipt
    if route == "push":
        return cached, 0, False
    if route == "conditional" and cached.identity() == actual.identity():
        return cached, stamp_fee, False
    return actual, quote_fee, True


def run_stream(orders, rule, fees, capacity):
    h = Harness(rule, capacity)
    totals, trace = Counter(), []
    for i, order in enumerate(orders):
        q = order.request
        actual = order.receipt
        invalidated = h.receive(q.announced)
        cached = h.candidate(q)
        route = h.hit_path(q, cached)
        receipt, cash, bought = settle(order, cached, route, fees["quote"], fees["stamp"])
        if bought:
            invalidated += h.receive(order.authoritative)
            h.observe_purchase(q, receipt)
        true_action = action(KINDS[q.notice], actual.value)
        taken = action(KINDS[q.notice], receipt.value)
        result = dict(visits=1, purchases=int(bought), conditional=int(route == "conditional"),
                      direct_reuses=int(route == "push"), valid_reuses=int(not bought and receipt.identity() == actual.identity()),
                      fees=cash, invalidated=invalidated, wrong_scope=int(receipt.scope_token != actual.scope_token),
                      broken_epoch=int(receipt.scope_epoch != actual.scope_epoch), stale=int(receipt.revision != actual.revision),
                      wrong_action=int(true_action != taken), cost_saving=fees["quote"] - cash,
                      operating_regret=(taken - true_action) * order.operating_fee)
        totals.update(result)
        trace.append(dict(i=i, edition=q.edition, notice=KINDS[q.notice], channel=DELIVERIES[q.channel], route=route,
                          scope_epoch=actual.scope_epoch, seen_global=None if q.announced is None else q.announced.global_epoch,
                          **result))
    return dict(totals) | dict(net_saving=totals["cost_saving"] - totals["operating_regret"]), trace
