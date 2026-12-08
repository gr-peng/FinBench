"""Price authenticated backend identity separately from receipt normalization."""

from dataclasses import dataclass, replace
from functools import lru_cache

import vintage_queue_codec_learning as codec
import vintage_queue_receipt_reconstruction as recon

joint = recon.joint
STALE = recon.observation(codec.NO, "stamp")


@dataclass(frozen=True)
class Tag:
    scope: tuple
    site: codec.Site
    wire: int
    backend: int


@dataclass(frozen=True)
class Audit:
    receipt: codec.Audit
    backend: int | None


@dataclass(frozen=True)
class Action:
    query: recon.Query
    identify: bool = False


@dataclass(frozen=True)
class Branch:
    value: int
    backend: int | None
    support: tuple
    mask: int
    tags: int
    verify: bool
    probability: float


@dataclass(frozen=True)
class Plan:
    action: Action | None
    worst: int
    mean: float


class Compiler:
    def __init__(self, pair, fees, verification, route_price, backends, mode, early=None):
        self.base = recon.Compiler(pair, fees)
        self.pair, self.fees = pair, fees
        self.verification, self.route_price = verification, route_price
        self.backends = tuple(backends)
        self.mode, self.early = mode, early
        self.plan = lru_cache(maxsize=32768)(self._plan)
        self.branches = lru_cache(maxsize=32768)(self._branches)

    def domain(self, job, field, backend):
        return (codec.features(self.pair.slots[job], field), backend)

    def bit(self, job, field, backend):
        context, _ = self.domain(job, field, backend)
        return 1 << ((context >> 1) + 4 * self.backends.index(backend))

    def extra(self, branch):
        return branch.tags + branch.verify * self.verification

    def _branches(self, job, policy, support, action, mask):
        query = action.query
        groups = self.base.partition(job, support, query)
        if query.tool == "stamp":
            return tuple(Branch(value, None, group, mask, 0, False, len(group) / len(support))
                         for value, group in groups.items())
        result = []
        if codec.MATCH in groups:
            group = groups[codec.MATCH]
            result.append(Branch(codec.MATCH, None, group, mask, 0, False, len(group) / len(support)))
        stale = tuple(sorted(world for value in (codec.NO, codec.YES) for world in groups.get(value, ())))
        if not stale:
            return tuple(result)
        if self.base.output(job, policy, stale) is not None:
            result.append(Branch(STALE, None, stale, mask, 0, False, len(stale) / len(support)))
            return tuple(result)
        if self.mode == "early":
            routes = (self.early[job][query.field],)
        else:
            routes = self.backends if action.identify else (None,)
        tag_price = self.route_price if action.identify else 0
        for route in routes:
            bit = self.bit(job, query.field, route) if route is not None else 0
            verify = not mask & bit
            for value in (codec.NO, codec.YES):
                if value in groups:
                    group = groups[value]
                    result.append(Branch(value, route, group, mask | bit, tag_price, verify,
                                         len(group) / (len(routes) * len(support))))
        return tuple(result)

    def actions(self, job):
        for query in self.base.queries[job]:
            if query.tool != "quote" or self.mode != "late":
                yield Action(query)
            if query.tool == "quote" and self.mode in ("late", "priced"):
                yield Action(query, True)

    def _plan(self, job, policy, support, budget, mask):
        if self.base.output(job, policy, support) is not None:
            return Plan(None, 0, 0.)
        best = None
        for action in self.actions(job):
            price = self.fees[action.query.tool]
            if price > budget:
                continue
            branches = self.branches(job, policy, support, action, mask)
            if any(branch.support == support for branch in branches):
                continue
            costs = []
            for branch in branches:
                extra = self.extra(branch)
                if price + extra > budget:
                    break
                after = self.plan(job, policy, branch.support, budget - price - extra, branch.mask)
                if after is None:
                    break
                costs.append((extra + after.worst, branch.probability * (extra + after.mean)))
            if len(costs) != len(branches):
                continue
            witness = Plan(action, price + max(worst for worst, _ in costs),
                           price + sum(mean for _, mean in costs))
            if best is None or (witness.worst, witness.mean) < (best.worst, best.mean):
                best = witness
        return best

    def close(self):
        self.plan.cache_clear()
        self.branches.cache_clear()
        self.base.close()


class BoundTools:
    """Bind both the route label and a dual read to the original wire receipt."""

    def __init__(self, scope, raw, identity, audit):
        self.scope, self.raw, self.identity, self.audit = scope, raw, identity, audit

    def backend(self, raw, supported):
        reply = self.identity(raw)
        if (not isinstance(reply, Tag) or
                (reply.scope, reply.site, reply.wire) != (self.scope, codec.Site(raw.job, raw.query.field), raw.value) or
                reply.backend not in supported):
            raise recon.ScopeMismatch("Route proof does not bind this wire receipt")
        return reply.backend

    def canonical(self, raw, route):
        reply = self.audit(raw, route)
        if not isinstance(reply, Audit) or not isinstance(reply.receipt, codec.Audit):
            raise recon.ScopeMismatch("Malformed canonical audit")
        auth = reply.receipt
        if ((auth.edition, auth.site, auth.wire) != (self.scope, codec.Site(raw.job, raw.query.field), raw.value) or
                auth.canonical not in (codec.NO, codec.YES) or (route is not None and reply.backend != route)):
            raise recon.ScopeMismatch("Canonical audit does not bind this wire receipt and route")
        return auth.canonical


def advance(planner, compiler, state, task, budget, clock, tools, proofs, mask):
    move, (job, policy), _ = task
    rows = []
    while (output := compiler.base.output(job, policy, state.support[job])) is None:
        support = state.support[job]
        action = compiler.plan(job, policy, support, budget, mask).action
        query = action.query
        price = compiler.fees[query.tool]
        raw = tools.raw(job, query)
        rows.append(dict(kind="receipt", arm=move.arm, job=job, field=query.field, tool=query.tool,
                         charge=price / clock))
        branches = compiler.branches(job, policy, support, action, mask)
        choices = {(branch.value, branch.backend): branch for branch in branches}
        value, backend = getattr(raw, "value", None), None
        codes = (codec.MATCH, STALE) if query.tool == "stamp" else (codec.MATCH, codec.NO, codec.YES)
        try:
            if (not isinstance(raw, recon.Reply) or (raw.scope, raw.job, raw.query) != (tools.scope, job, query) or
                    value not in codes):
                raise recon.ScopeMismatch("Raw receipt does not bind this task")
            if query.tool == "quote" and value != codec.MATCH:
                if (STALE, None) in choices:
                    value = STALE
                else:
                    if action.identify:
                        rows.append(dict(kind="route", job=job, field=query.field,
                                         charge=compiler.route_price / clock))
                        backend = tools.backend(raw, compiler.backends)
                        rows[-1]["backend"] = backend
                    elif compiler.mode == "early":
                        backend = compiler.early[job][query.field]
                    domain = compiler.domain(job, query.field, backend)
                    if domain in proofs:
                        value = codec.flip(raw.value) if proofs[domain] else raw.value
                    else:
                        rows.append(dict(kind="verify", job=job, field=query.field, backend=backend,
                                         charge=compiler.verification / clock))
                        value = tools.canonical(raw, backend)
                        if backend is not None:
                            proofs[domain] = value != raw.value
            branch = choices.get((value, backend))
            if branch is None:
                raise recon.ScopeMismatch("Authenticated evidence conflicts with the designated world set")
        except recon.ScopeMismatch as error:
            rows[-1]["rejected"] = str(error)
            return state, rows, mask, True
        rows[-1]["value"] = value
        state = recon.replace_job(state, job, branch.support)
        mask = branch.mask
        budget -= price + compiler.extra(branch)
    possible = planner.pair.outcomes((job, policy), state.support)
    state = planner.shadow(state, (joint.Move(move.arm, 0.), (job, policy), possible), output)
    rows.append(dict(kind="reconstructed", arm=move.arm, job=job, policy=policy, charge=0.,
                     settled=output.bill, export=output.receipts, likelihood=output.likelihood))
    return state, rows, mask, False


def execute(planner, compiler, state, exact, buy, tools, cap, ticks, clock):
    proofs, mask, steps = {}, 0, []
    quote = next(iter(planner.quotes(state)), None)
    if quote is not None:
        reply = buy(quote.quote)
        state = planner.priced(state, quote, reply)
        steps.append(dict(kind="binding_quote", charge=quote.cost, amount=reply))
    bound = planner.bounds_for(state)
    while True:
        bound = joint.paired.intersection(bound, planner.bounds_for(state))
        if bound[0] > state.paid + joint.EPS or bound[1] <= state.paid + joint.EPS:
            break
        remaining = cap - state.paid
        limit = min(ticks - 1, round(remaining * clock))
        options = []
        for task in planner.tasks(state):
            move, (job, policy), _ = task
            plan = compiler.plan(job, policy, state.support[job], limit, mask) if move.cost and limit > 0 else None
            if plan is not None or move.cost <= remaining + joint.EPS:
                options.append((task, plan))
        if not options:
            break
        task, plan = min(options, key=lambda option: (option[0][0].cost,
                         len(state.cursors[option[0][0].arm].order), option[0][0].arm))
        move, action, possible = task
        if plan is not None:
            state, rows, mask, rejected = advance(planner, compiler, state, task, limit, clock, tools, proofs, mask)
            steps.extend(rows)
            state = replace(state, paid=state.paid + sum(row["charge"] for row in rows))
            if rejected:
                return dict(accept=False, paid=state.paid, steps=steps, bound=None)
            continue
        reply = planner.pair.observe(action, exact) if move.cost else next(iter(possible))
        steps.append(dict(kind="full" if move.cost else "deduced", arm=move.arm, job=action[0],
                          policy=action[1], charge=move.cost, settled=reply.bill,
                          export=reply.receipts, likelihood=reply.likelihood))
        if reply not in possible:
            steps[-1]["rejected"] = "Full execution contradicts previously authenticated support"
            return dict(accept=False, paid=state.paid + move.cost, steps=steps, bound=None)
        state = planner.shadow(state, task, reply)
    if state.paid > cap + joint.EPS:
        raise ValueError("Route-aware reconstruction exceeded the budget")
    return dict(accept=bound[0] > state.paid + joint.EPS, paid=state.paid, steps=steps, bound=bound)
