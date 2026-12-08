"""Price claims under its current and next-task consequences before reserving money."""

from dataclasses import replace
from math import prod

import vintage_queue_interactive as env

bp = env.bp


def weights(session, state, job, calibrated):
    worlds = state.support[job]
    if not calibrated:
        return {world: 1 / len(worlds) for world in worlds}
    planner = session.planner
    prior = planner.world_priors
    modes = [probability * prod(float(prior[i][mode, list(support)].sum())
                                for i, support in enumerate(state.support) if i != job)
             for mode, probability in enumerate(planner.initial_mode)]
    by_world = {world: sum(float(prior[job][mode, world]) * probability
                          for mode, probability in enumerate(modes)) for world in worlds}
    total = sum(by_world.values())
    return {world: value / total for world, value in by_world.items()} if total else weights(session, state, job, False)


def expected_spend(session, task, state, mask, calibrated, horizon):
    compiler, planner, cap, ticks, clock = session.compiler, session.planner, session.cap, session.ticks, session.clock
    move, (job, policy), possible = task
    limit = min(ticks - 1, round((cap - state.paid) * clock))
    plan = compiler.plan(job, policy, state.support[job], limit, mask) if limit > 0 else None
    probability = weights(session, state, job, calibrated)
    if plan is None and state.paid + move.cost > cap + bp.joint.EPS:
        return None
    if plan is None:
        outcomes = ((tuple(worlds), signature, mask, move.cost * clock, False) for signature, worlds in possible.items())
    else:
        visible = planner.pair.visible[job][policy]
        outcomes = ((worlds, visible[worlds[0]], after, paid, True) for worlds, after, paid in
                    bp.micro_leaves(compiler, job, policy, state.support[job], limit, mask))
    cost = 0.
    for worlds, signature, after, paid, reconstructed in outcomes:
        remainder = sum(probability[w] for w in worlds)
        if remainder == 0.:
            continue
        future = 0.
        if horizon == 2:
            if reconstructed:
                advanced = bp.recon.replace_job(replace(state, paid=state.paid + paid / clock), job, worlds)
                step = (bp.joint.Move(move.arm, 0.), (job, policy), {signature: worlds})
            else:
                advanced, step = state, task
            advanced = planner.shadow(advanced, step, signature)
            future = bp.future_cost(planner, compiler, advanced, after, session._bound, cap, ticks, clock)
            if future is None:
                return None
        cost += remainder * (paid + future)
    return cost


def choose(session, observation, *, calibrated, horizon):
    actions = observation["actions"]
    fallback = env.scripted(observation, "never")
    current = next(item for item in actions if item["id"] == fallback)
    if current["kind"] not in ("reconstruct", "full"):
        return fallback
    claims = [item for item in actions if item["kind"] == "claim" and item["new_proof"]]
    if not claims:
        return fallback
    task = next(t for t in session.planner.tasks(session.state)
                if (t[0].arm, *t[1]) == (current["arm"], current["job"], current["policy"]))
    old = expected_spend(session, task, session.state, session._mask, calibrated, horizon)
    if old is None:
        return env.scripted(observation, "adaptive")
    ranked = []
    for offer in claims:
        mask = session._mask | bp.bits(session.compiler, offer["job"], offer["fields"])
        price = offer["fee"]
        with_fee = replace(session.state, paid=session.state.paid + price / session.clock)
        after = expected_spend(session, task, with_fee, mask, calibrated, horizon)
        if after is not None:
            ranked.append((old - after - price, offer["turn_issued"], offer["id"]))
    return max(ranked)[2] if ranked and max(ranked)[0] > bp.joint.EPS else fallback
