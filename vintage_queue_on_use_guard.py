"""Reconstruct shadow results using only batch-bound decoder proofs."""

from dataclasses import dataclass, replace
from functools import lru_cache

import vintage_queue_codec_learning as codec
import vintage_queue_receipt_reconstruction as recon

joint = recon.joint


def bit(context):
    return 1 << (context >> 1)


@dataclass(frozen=True)
class Choice:
    query: recon.Query | None
    worst: int
    mean: float


class GuardCompiler:
    """A quote pays its verification premium only on an unresolved stale branch."""

    def __init__(self, pair, fees, premium, reuse=True):
        self.base = recon.Compiler(pair, fees)
        self.pair, self.fees, self.premium, self.reuse = pair, fees, premium, reuse
        self.plan = lru_cache(maxsize=32768)(self._plan)
        self.branches = lru_cache(maxsize=32768)(self._branches)

    def _branches(self, job, policy, support, query, known):
        replies = self.base.partition(job, support, query)
        if query.tool == "stamp":
            return tuple((val, world, known, 0) for val, world in replies.items())
        ctx = codec.features(self.pair.slots[job], query.field)
        stale = tuple(w for code in (codec.NO, codec.YES) for w in replies.get(code, ()))
        unresolved = not known & bit(ctx) and bool(stale)
        if unresolved and self.base.output(job, policy, stale) is not None:
            # A wire value can safely carry less information than a verified exact reply.
            return tuple([(codec.MATCH, replies[codec.MATCH], known, 0)] if codec.MATCH in replies else ()) + (
                (recon.observation(codec.NO, "stamp"), tuple(sorted(stale)), known, 0),)
        pending = known | bit(ctx) if unresolved and self.reuse else known
        return tuple((val, world, pending if val != codec.MATCH else known,
                      self.premium if unresolved and val != codec.MATCH else 0)
                     for val, world in replies.items())

    def _plan(self, job, policy, support, budget, known):
        if self.base.output(job, policy, support) is not None:
            return Choice(None, 0, 0.)
        best = None
        for query in self.base.queries[job]:
            fee = self.fees[query.tool]
            if fee > budget:
                continue
            branches = self.branches(job, policy, support, query, known)
            if len(branches) < 2:
                continue
            prices = []
            for _, child, after, add in branches:
                if fee + add > budget:
                    break
                future = self.plan(job, policy, child, budget - fee - add, after)
                if future is None:
                    break
                prices.append((add + future.worst, (add + future.mean) * len(child)))
            if len(prices) != len(branches):
                continue
            witness = Choice(query, fee + max(x[0] for x in prices),
                             fee + sum(x[1] for x in prices) / len(support))
            if best is None or (witness.worst, witness.mean) < (best.worst, best.mean):
                best = witness
        return best

    def close(self):
        self.plan.cache_clear()
        self.branches.cache_clear()
        self.base.close()


class BatchProofs:
    def __init__(self, scope, reuse):
        self.scope, self.reuse = scope, reuse
        self.contexts = {}

    def mask(self):
        return sum(bit(ctx) for ctx in self.contexts)

    def verify(self, reply, job, field, wire, context):
        if ((reply.edition, reply.site, reply.wire) != (self.scope, codec.Site(job, field), wire)
                or wire not in (codec.NO, codec.YES) or reply.canonical not in (codec.NO, codec.YES)):
            raise ValueError("Receipt audit is not a valid binding for this batch")
        if self.reuse:
            self.contexts[context] = wire != reply.canonical
        return reply.canonical

    def convert(self, context, wire):
        return codec.flip(wire) if self.contexts[context] else wire


def advance(planner, compiler, state, task, budget, clock, proof, raw_read, audited):
    move, (job, policy), _ = task
    scope = proof.scope
    events = []
    while (output := compiler.base.output(job, policy, state.support[job])) is None:
        mask = proof.mask()
        choice = compiler.plan(job, policy, state.support[job], budget, mask)
        query = choice.query
        raw = raw_read(job, query)
        if (raw.scope, raw.job, raw.query) != (scope, job, query):
            raise ValueError("Raw receipt is not bound to the requested task")
        branches = compiler.branches(job, policy, state.support[job], query, mask)
        options = {v: (world, after, add) for v, world, after, add in branches}
        if query.tool == "stamp" or raw.value == codec.MATCH:
            normalized = raw.value
        else:
            context = codec.features(planner.pair.slots[job], query.field)
            stale = recon.observation(raw.value, "stamp")
            if context in proof.contexts:
                normalized = proof.convert(context, raw.value)
            elif stale in options:
                normalized = stale
            else:
                evidence = audited(job, query.field)
                normalized = proof.verify(evidence, job, query.field, raw.value, context)
                events.append(dict(kind="verify", context=context, job=job, field=query.field,
                                   wire=raw.value, canonical=normalized, charge=compiler.premium / clock))
        if normalized not in options:
            raise ValueError("Authenticated value contradicts the shadow world set")
        kept, next_mask, premium = options[normalized]
        if next_mask != proof.mask():
            raise ValueError("Scoped authorization diverged from its planned branch")
        base = compiler.fees[query.tool]
        events.append(dict(kind="receipt", arm=move.arm, job=job, field=query.field,
                           tool=query.tool, value=normalized, charge=base / clock))
        state = recon.replace_job(state, job, kept)
        state = replace(state, paid=state.paid + (base + premium) / clock)
        budget -= base + premium
    available = planner.pair.outcomes((job, policy), state.support)
    step = (joint.Move(move.arm, 0.), (job, policy), available)
    state = planner.shadow(state, step, output)
    events.append(dict(kind="reconstructed", arm=move.arm, job=job, policy=policy, charge=0,
                       settled=output.bill, export=output.receipts, likelihood=output.likelihood))
    return state, events


def execute(planner, compiler, state, accurate, buy, raw_read, audited, scope, cap, ticks, clock):
    proof = BatchProofs(scope, compiler.reuse)
    steps = []
    quote = next(iter(planner.quotes(state)), None)
    if quote is not None:
        reply = buy(quote.quote)
        state = planner.priced(state, quote, reply)
        steps.append(dict(kind="binding_quote", charge=quote.cost, amount=reply))
    bounds = planner.bounds_for(state)
    while True:
        bounds = joint.paired.intersection(bounds, planner.bounds_for(state))
        if bounds[0] > state.paid + joint.EPS or bounds[1] <= state.paid + joint.EPS:
            break
        options = []
        remaining = cap - state.paid
        limit = min(ticks - 1, round(remaining * clock))
        for task in planner.tasks(state):
            move, (job, policy), _ = task
            choice = None
            if move.cost and limit > 0:
                choice = compiler.plan(job, policy, state.support[job], limit, proof.mask())
            if choice is not None or move.cost <= remaining + joint.EPS:
                options.append((task, choice))
        if not options:
            break
        task, replacement = min(options, key=lambda item: (item[0][0].cost,
                                 len(state.cursors[item[0][0].arm].order), item[0][0].arm))
        move, action, possible = task
        if replacement is not None:
            state, recovered = advance(planner, compiler, state, task, limit, clock, proof, raw_read, audited)
            steps.extend(recovered)
        else:
            reply = planner.pair.observe(action, accurate) if move.cost else next(iter(possible))
            state = planner.shadow(state, task, reply)
            steps.append(dict(kind="full" if move.cost else "deduced", arm=move.arm, job=action[0], policy=action[1],
                              charge=move.cost, settled=reply.bill, export=reply.receipts, likelihood=reply.likelihood))
    if state.paid > cap + joint.EPS:
        raise ValueError("Batch-bound verification exceeded the budget")
    return dict(accept=bounds[0] > state.paid + joint.EPS, paid=state.paid, steps=steps, bound=bounds)
