"""Rank codec checks by the next shadow signatures they could protect."""

from collections import Counter

import vintage_queue_codec_learning as codec
import vintage_queue_receipt_reconstruction as recon


def relevant_contexts(pair, prices, ticks, support):
    """Expected stale-quote dependence that can change the current shadow output."""
    compiler = recon.Compiler(pair, prices)
    influence = Counter()

    def visit(job, policy, feasible, budget, weight):
        plan = compiler.plan(job, policy, feasible, budget, False)
        if plan is None or plan.query is None:
            return
        query = plan.query
        fee = prices[query.tool]
        groups = compiler.partition(job, feasible, query)
        if query.tool == "quote" and codec.NO in groups and codec.YES in groups:
            stale = groups[codec.NO] + groups[codec.YES]
            if compiler.output(job, policy, stale) is None:
                ctx = codec.features(pair.slots[job], query.field)
                influence[ctx] += weight * len(stale) / len(feasible)
        for child in groups.values():
            visit(job, policy, child, budget - fee, weight * len(child) / len(feasible))

    try:
        starts, _ = pair.initial()
        for arm, cursor in enumerate(starts):
            job, policy = pair.action(arm, cursor)
            visit(job, policy, support[job], ticks - 1, .5)
    finally:
        compiler.close()
    return dict(influence)


def stale_probability(pair, site):
    s = pair.slots[site.job]
    calm, stress = pair.compiled.engine.events
    p = pair.compiled.engine.stationary
    risk = s.task.risk[site.field]
    return 1 - (1 - p) * calm["match"][risk] - p * stress["match"][risk]


def ranked_sites(pair, influence):
    best = {}
    for job, slot in enumerate(pair.slots):
        for field in range(len(slot.task.cached)):
            site = codec.Site(job, field)
            ctx = codec.features(slot, field)
            chance = stale_probability(pair, site)
            if ctx not in best or chance > best[ctx][1]:
                best[ctx] = (site, chance)
    return [(site, ctx, chance, influence.get(ctx, 0.)) for ctx, (site, chance) in best.items()]
