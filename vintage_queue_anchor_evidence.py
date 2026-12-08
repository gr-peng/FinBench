"""Reconstruct receipts using authenticated comparisons to previous decoders."""

from dataclasses import dataclass, replace
from functools import lru_cache

import vintage_queue_route_evidence as routes

codec, recon, joint, STALE = routes.codec, routes.recon, routes.joint, routes.STALE


@dataclass(frozen=True)
class Relation:
    current: recon.Reply
    anchor: recon.Reply
    predicate: str
    holds: bool


@dataclass(frozen=True)
class Choice:
    query: recon.Query | None
    method: str
    worst: int
    mean: float


class Compiler:
    def __init__(self, pair, fees, verification, prices, methods, rank="mean"):
        self.base = recon.Compiler(pair, fees)
        self.pair, self.fees = pair, fees
        self.verification, self.prices, self.methods, self.rank = verification, prices, methods, rank
        self.sites = tuple(codec.Site(job, field) for job, slot in enumerate(pair.slots)
                           for field in range(len(slot.task.cached)))
        self.bits = {site: 1 << i for i, site in enumerate(self.sites)}
        self.contexts = {site: codec.features(pair.slots[site.job], site.field) for site in self.sites}
        self.peers = {site: tuple(s for s in self.sites if s != site and self.contexts[s] == self.contexts[site])
                      for site in self.sites}
        self.plan = lru_cache(maxsize=32768)(self._plan)

    def close(self):
        self.plan.cache_clear()
        self.base.close()

    def anchor(self, site, mask):
        peers = (peer for peer in self.peers[site] if mask & self.bits[peer])
        return min(peers, key=lambda p: (p.job != site.job, abs(p.job - site.job),
                                        abs(p.field - site.field), p.job, p.field), default=None)

    def branches(self, job, policy, support, query):
        groups = self.base.partition(job, support, query)
        if query.tool == "quote":
            stale = tuple(sorted(w for code in (codec.NO, codec.YES) for w in groups.get(code, ())))
            if stale and self.base.output(job, policy, stale) is not None:
                groups = {code: group for code, group in groups.items() if code == codec.MATCH}
                groups[STALE] = stale
        return groups

    def offers(self, site, mask):
        if self.bits[site] & mask:
            return (("site", 0, 0.),)
        offers = [("dual", self.verification, float(self.verification))]
        anchor = self.anchor(site, mask)
        if anchor is not None:
            for method in self.methods:
                price = self.prices[method]
                if method == "origin":
                    same = .75 if anchor.job == site.job else .50
                    offers.append((method, price + self.verification, price + (1 - same) * self.verification))
                else:
                    offers.append((method, price, float(price)))
        return tuple(offers)

    def credit(self, site, mask, forecast):
        credit = 0.
        for upcoming, value in forecast:
            previous_credit = max(0., value - self.prices["parity"]) if self.anchor(upcoming, mask) is not None else 0.
            if upcoming == site:
                credit += value - previous_credit
            elif site in self.peers[upcoming] and not mask & self.bits[upcoming]:
                credit += max(0., value - self.prices["parity"]) - previous_credit
        return credit

    def forecast(self, state, task, budget, mask):
        _, (job, policy), _ = task
        support = state.support[job]
        plan = self.plan(job, policy, support, budget, mask)
        if plan is None or plan.query is None or plan.query.tool != "quote":
            return ()
        site = codec.Site(job, plan.query.field)
        if mask & self.bits[site]:
            return ()
        groups = self.branches(job, policy, support, plan.query)
        stale = sum(len(groups.get(code, ())) for code in (codec.NO, codec.YES))
        return ((site, stale * self.verification / len(support)),) if stale else ()

    def _plan(self, job, policy, support, budget, mask, forecast=()):
        if self.base.output(job, policy, support) is not None:
            return Choice(None, "", 0, 0.)
        best = None
        for query in self.base.queries[job]:
            price = self.fees[query.tool]
            if price > budget:
                continue
            groups = self.branches(job, policy, support, query)
            if len(groups) < 2:
                continue
            site = codec.Site(job, query.field)
            exact = query.tool == "quote" and bool(groups.keys() & {codec.NO, codec.YES})
            for method, maximum, expected in self.offers(site, mask) if exact else (("", 0, 0.),):
                costs = []
                for value, group in groups.items():
                    needed = exact and value in (codec.NO, codec.YES)
                    extra = maximum if needed else 0
                    after = mask | self.bits[site] if needed else mask
                    if budget < price + extra:
                        break
                    child = self.plan(job, policy, group, budget - price - extra, after, forecast)
                    if child is None:
                        break
                    value_credit = self.credit(site, mask, forecast) if needed and after != mask else 0.
                    costs.append((extra + child.worst,
                                  (child.mean + (expected if needed else 0) - value_credit)
                                  * len(group) / len(support)))
                if len(costs) != len(groups):
                    continue
                witness = Choice(query, method, price + max(w for w, _ in costs), price + sum(m for _, m in costs))
                key = (witness.mean, witness.worst) if self.rank == "mean" else (witness.worst, witness.mean)
                if best is None or key < best[0]:
                    best = key, witness
        return None if best is None else best[1]


class Tools:
    def __init__(self, bound, compare):
        self.bound, self.compare = bound, compare

    def relation(self, current, anchor, predicate):
        if (current.scope != anchor.scope or any(read.query.tool != "quote" or read.value not in (codec.NO, codec.YES)
                                                 for read in (current, anchor))):
            raise recon.ScopeMismatch("Relation requires current-scope exact stale receipts")
        row = self.compare(current, anchor, predicate)
        if (not isinstance(row, Relation) or (row.current, row.anchor, row.predicate) != (current, anchor, predicate)
                or type(row.holds) is not bool):
            raise recon.ScopeMismatch("Relation does not bind both stale receipts and their predicate")
        return row.holds


def advance(planner, compiler, original, task, budget, clock, tools, proofs, mask, forecast):
    move, (job, policy), _ = task
    state, events = original, []
    while (output := compiler.base.output(job, policy, state.support[job])) is None:
        support = state.support[job]
        choice = compiler.plan(job, policy, support, budget, mask, forecast)
        query = choice.query
        price = compiler.fees[query.tool]
        raw = tools.bound.raw(job, query)
        events.append(dict(kind="receipt", arm=move.arm, job=job, field=query.field,
                           tool=query.tool, charge=price / clock))
        groups = compiler.branches(job, policy, support, query)
        site = codec.Site(job, query.field)
        extra = 0
        try:
            values = (codec.MATCH, STALE) if query.tool == "stamp" else (codec.MATCH, codec.NO, codec.YES)
            if (not isinstance(raw, recon.Reply) or
                    (raw.scope, raw.job, raw.query) != (tools.bound.scope, job, query) or raw.value not in values):
                raise recon.ScopeMismatch("The raw evidence does not bind this read")
            value = raw.value
            if query.tool == "quote" and value != codec.MATCH:
                if STALE in groups:
                    value = STALE
                else:
                    method = choice.method
                    if method == "site":
                        _, flip = proofs[site]
                    if method in ("origin", "parity"):
                        anchor = compiler.anchor(site, mask)
                        prior, previous = proofs[anchor]
                        extra += compiler.prices[method]
                        events.append(dict(kind=method, job=job, field=query.field,
                                           anchor_job=anchor.job, anchor_field=anchor.field, charge=extra / clock))
                        answer = tools.relation(raw, prior, method)
                        events[-1]["holds"] = answer
                        if method == "origin" and not answer:
                            method = "dual"
                        else:
                            flip = previous ^ (not answer)
                    if method == "dual":
                        extra += compiler.verification
                        events.append(dict(kind="verify", job=job, field=query.field,
                                           charge=compiler.verification / clock))
                        flip = raw.value != tools.bound.canonical(raw, None)
                    value = codec.flip(raw.value) if flip else raw.value
                    proofs[site] = raw, flip
                    mask |= compiler.bits[site]
            if value not in groups:
                raise recon.ScopeMismatch("The authenticated receipt contradicts the public support")
        except recon.ScopeMismatch as error:
            events[-1]["rejected"] = str(error)
            return state, events, mask, True
        events[-1]["value"] = value
        state = recon.replace_job(state, job, groups[value])
        budget -= price + extra
    possible = planner.pair.outcomes((job, policy), state.support)
    state = planner.shadow(state, (joint.Move(move.arm, 0.), (job, policy), possible), output)
    events.append(dict(kind="reconstructed", arm=move.arm, job=job, policy=policy, charge=0.,
                       settled=output.bill, export=output.receipts, likelihood=output.likelihood))
    return state, events, mask, False


def execute(planner, compiler, state, exact, buy, tools, cap, ticks, clock, lookahead=False):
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
        tasks = planner.tasks(state)
        for task in tasks:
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
            forecast = ()
            if lookahead:
                next_task = next((other for other in tasks if other[0].arm != move.arm and other[0].cost), None)
                if next_task is not None:
                    forecast = compiler.forecast(state, next_task, limit, mask)
            state, rows, mask, rejected = advance(planner, compiler, state, task, limit, clock, tools, proofs,
                                                  mask, forecast)
            steps.extend(rows)
            state = replace(state, paid=state.paid + sum(row["charge"] for row in rows))
            if rejected:
                return dict(accept=False, paid=state.paid, steps=steps, bound=None)
            continue
        reply = planner.pair.observe(action, exact) if move.cost else next(iter(possible))
        state = planner.shadow(state, task, reply)
        steps.append(dict(kind="full" if move.cost else "deduced", arm=move.arm, job=action[0],
                          policy=action[1], charge=move.cost, settled=reply.bill,
                          export=reply.receipts, likelihood=reply.likelihood))
    if state.paid > cap + joint.EPS:
        raise ValueError("Anchor evidence exceeded the budget")
    return dict(accept=bound[0] > state.paid + joint.EPS, paid=state.paid, steps=steps, bound=bound)
