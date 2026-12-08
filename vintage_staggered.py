"""Dispatch a warm edit across overlapping, causally settled client lifecycles."""

from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from itertools import pairwise
from random import Random

import vintage_intervention_experiment as interventions
import vintage_online_rollback as rollout
from vintage_intervention import KEEP, Window, scope


@dataclass(frozen=True)
class Client:
    key: str
    starts: int
    world: object


@dataclass(frozen=True)
class Opportunity:
    key: str
    group: str
    incumbent: int
    patch: int


def alternative(view, parent):
    if not view["price"]:
        return "", KEEP
    proposed = 0 if parent == 2 or scope(view) == "160/low" else 2
    direction = "regional" if proposed == 0 else "snapshot"
    coverage = "warm" if view["retained"] * 2 >= view["available"] else "sparse"
    return f'{direction}/{view["price"]}/{coverage}', proposed


def classify(opportunities, policy, status, cap, seed):
    groups = defaultdict(list)
    for op in opportunities:
        groups[op.group].append(op)
    def order(op):
        return rollout.deployment_order(op.key, seed)

    unknown, known = {}, set()
    for group, members in groups.items():
        if status.get(group) == "on":
            known.update(o.key for o in members)
        elif status.get(group, "trial") == "trial":
            unknown[group] = sorted(members, key=order)
    quoted = set()
    for rows in unknown.values():
        quoted.update(o.key for o in [x for x in rows if x.incumbent == 2][:cap])
    if policy == "quote":
        exploratory = quoted
    elif policy == "matched":
        merged = sorted(o.key for rows in unknown.values() for o in rows)
        exploratory = set(Random(seed).sample(merged, len(quoted)))
    elif policy == "canary":
        exploratory = {o.key for rows in unknown.values() for o in rows[:cap]}
    else:
        exploratory = set()
    return known, exploratory


def settled_audit(tickets, status, limits, now, method, audit_fee):
    arm = rollout.Arm("scoped", method=method, cap=audit_fee, defer=True)
    return rollout.check(tickets, arm, {"probe_seed": limits["seed"]}, status, now)


def guarded_opening(world, window, step, patch):
    quote = window.phases[0].price
    if step.action != 3 or patch != 0 or not quote:
        raise ValueError("The capped regional trial requires a quoted parent snapshot")
    if step.bill < quote:
        exact = world.transition(window.offset, window.start, patch)
        if exact.cash != step.bill or exact.observed != frozenset(step.raw):
            raise ValueError("A completed capped trial diverged from its regional candidate")
        return replace(step, action=patch)
    if step.bill >= 2 * quote or step.raw.keys() != window.phases[0].current.keys():
        raise ValueError("A capped trial violated its fee and fallback cache contract")
    return step


def run(clients, parent, regime, spec, policy, method="decision", audit_cap=None, *, guard_trials=False):
    arrival = spec["arrival"]
    limits = spec["conditions"]
    age = arrival["dispatch_age"]
    cap = limits["audit_cap"] if audit_cap is None else audit_cap
    offsets = arrival["offsets"]
    lifetime = arrival["lifetime"]
    previous_anchor = {b + age: a + age for a, b in pairwise(offsets)}
    cache, billing = {}, Counter()
    status, pending, matured = {}, {}, {}
    selections, invoices, events = [], [], []
    ordered = sorted(clients.values(), key=lambda x: x.key)
    for t in range(max(offsets) + lifetime):
        actions, offers, windows = {}, [], {}
        capped = set()
        live = [c for c in ordered if c.starts <= t < c.starts + lifetime]
        for client in live:
            i = t - client.starts
            if i == 0:
                cache[client.key] = dict(client.world.initial.raw)
            now = frozenset(cache[client.key])
            default, valid, view = interventions.parent_action(client.world, i, now, parent, regime)
            actions[client.key] = default
            if i == age:
                name, alternate = alternative(view, default)
                if alternate in valid and alternate != default:
                    offers.append(Opportunity(client.key, name, default, alternate))
                    windows[client.key] = Window(client.world, i, now)

        if offers:
            predecessor = previous_anchor.get(t)
            if policy not in ("baseline", "always") and predecessor is not None:
                wanted = {o.group for o in offers}
                selected = [item for item in matured.pop(predecessor, ()) if item.group in wanted]
                if selected:
                    event, spent = settled_audit(selected, status, limits, t, method, cap)
                    if event["matured_at"] >= t:
                        raise ValueError("A later client received unclosed data")
                    events.append(event)
                    invoices.extend(spent)
            known, exploratory = classify(offers, policy, status, limits["canary_limit"], limits["seed"] + t)
            actual = {o.key for o in offers} if policy == "always" else known | exploratory
            for op in offers:
                if op.key in actual:
                    actions[op.key] = op.patch
                    if guard_trials and op.key in exploratory and (op.incumbent, op.patch) == (2, 0):
                        actions[op.key] = 3
                        capped.add(op.key)
            selections.append({"time": t, "eligible": [o.key for o in offers], "certified": sorted(known),
                               "canaries": sorted(exploratory), "deployed": sorted(actual), "status": dict(status),
                               "opportunities": [(o.key, o, windows[o.key], actions[o.key]) for o in offers]})

        steps = {c.key: rollout.run_step(c.world, t - c.starts, cache[c.key], actions[c.key]) for c in live}
        for c in live:
            step = steps[c.key]
            if c.key in capped:
                audited = guarded_opening(c.world, windows[c.key], step, 0)
                event = "fallback" if audited.action == 3 else "completed_trial"
                selections[-1].setdefault(event, []).append(c.key)
                steps[c.key] = audited
            cache[c.key] = step.raw
            billing[c.key] += step.bill
            if c.key in pending:
                from_time, op, before, first = pending.pop(c.key)
                pair = rollout.SettledPair(before, parent, regime, first, step)
                ticket = rollout.Ticket(c.key, op.group, from_time, pair, op.incumbent, op.patch)
                matured.setdefault(from_time, []).append(ticket)
        groups = defaultdict(list)
        for o in offers:
            groups[o.group].append(o)
        if offers and t - age != offsets[-1] and policy not in ("baseline", "always"):
            for group in groups.values():
                selected = sorted(group, key=lambda o: rollout.deployment_order(o.key, t))[:limits["audit_sample"]]
                for op in selected:
                    pending[op.key] = t, op, windows[op.key], steps[op.key]

    effects, by_group, by_wave = Counter(), defaultdict(Counter), defaultdict(Counter)
    for batch in selections:
        canaries, certified = set(batch["canaries"]), set(batch["certified"])
        deployed = set(batch["deployed"])
        for key, op, window, served in batch.pop("opportunities"):
            w = window.world
            at, observed = window.offset, window.start
            a = interventions.pair_cost(w, at, observed, op.incumbent, parent, regime)
            target = interventions.pair_cost(w, at, observed, op.patch, parent, regime)
            b = interventions.pair_cost(w, at, observed, served, parent, regime)
            changed = key in deployed
            measures = {"eligible": 1, "edits": int(changed), "canaries": int(key in canaries),
                        "beneficial": int(changed and b < a), "harmful": int(changed and b > a),
                        "missed_benefit": int(not changed and target < a),
                        "certified_beneficial": int(key in certified and b < a),
                        "pair_delta": int(changed) * (b - a)}
            effects.update(measures)
            by_group[op.group].update(measures)
            by_wave[batch["time"]].update(measures)
    return {"billing": dict(billing), "audit": sum(i[-1] for i in invoices), "purchases": invoices,
            "reviews": events, "batches": selections, "effects": dict(effects),
            "by_group": {k: dict(v) for k, v in by_group.items()},
            "by_wave": {str(k): dict(v) for k, v in by_wave.items()}}
