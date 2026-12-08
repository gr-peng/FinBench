"""A causal rollout controller with delayed two-release audits and scoped rollback."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
from random import Random

import vintage_active_feedback as evidence
import vintage_active_feedback_experiment as menus
import vintage_delayed_feedback as delayed
import vintage_intervention as warm
import vintage_intervention_experiment as receiver
from vintage_intervention_receipts import BillingInterview, SharedReceipts
from vintage_lazy_feedback import LazyInterview


@dataclass(frozen=True)
class Step:
    action: int
    bill: int
    raw: dict
    receipts: object


@dataclass(frozen=True)
class Ticket:
    key: str
    group: str
    index: int
    context: object
    incumbent: int
    patch: int

    @property
    def source(self):
        return self.key.split("/", 1)[0]


class SettledPair:
    def __init__(self, window, parent, regime, first, second):
        self.world = window
        self.parent = parent
        self.regime = regime
        self.opening, self.following = window.phases
        self.initial = first.action
        self.baseline = first.bill + second.bill
        self.first_bill = first.bill
        self.first_log, self.second_log = first.receipts, second.receipts
        self.after_actual = delayed.archive(first.raw)
        if second.action != self.later_action(frozenset(first.raw)):
            raise ValueError("An observed successor must run the incumbent on the actual cache")

    def later_action(self, observed):
        w = self.world
        return receiver.parent_action(w.world, w.offset + 1, observed, self.parent, self.regime)[0]

    def exact(self, action, one_release=False):
        base = self.world.transition(0, self.world.start, action)
        if one_release:
            return base.cash
        parent = self.later_action(base.observed)
        return base.cash + self.world.transition(1, base.observed, parent).cash


class FullInterview(LazyInterview):
    def compare(self, action):
        if action == self.context.initial:
            bill = self.context.baseline
            return delayed.TwoReleaseCost(bill, bill)
        return super().compare(action)


@dataclass(frozen=True)
class Arm:
    allocation: str
    telemetry: str = "billing"
    method: str = "decision"
    cap: int = 0
    public_pool: bool = True
    one_release: bool = False
    defer: bool = False


def group_for(view, frozen):
    first = frozen.get(warm.scope(view), warm.KEEP)
    if first != warm.KEEP:
        return "regional", first
    if view["price"] >= 64 and view["retained"] * 100 >= 40 * view["available"]:
        return "snapshot", 2
    return "", warm.KEEP


def deployment_order(key, index):
    return sha256(f"{index}/{key}".encode()).hexdigest(), key


def run_step(world, i, prior, action):
    archive = world.initial if i == 0 else delayed.archive(prior)
    bill, new, log = evidence.initial_log(world.phases[i], archive, action)
    return Step(action, bill, new, log)


def signed(delta):
    lo, hi = delta
    return "on" if hi < 0 else "off" if lo > 0 else "trial"


def interval(session, action, one_release):
    if not one_release:
        return session.compare(action)
    if action == session.context.initial:
        n = session.context.first_bill
        return delayed.TwoReleaseCost(n, n)
    if action == 2:
        n = session.context.opening.price
        return delayed.TwoReleaseCost(n, n)
    out = session.inquiries[0].replay(action)
    return delayed.TwoReleaseCost(out.lower, out.upper, (0, out.need) if out.need is not None else None)


def paired_bounds(tickets, labels, global_group):
    result = defaultdict(lambda: [0, 0])
    for t, row in zip(tickets, labels, strict=True):
        incumbent, edit = row[t.incumbent], row[t.patch]
        band = result["all" if global_group else t.group]
        band[0] += edit.lower - incumbent.upper
        band[1] += edit.upper - incumbent.lower
    return dict(result)


def audit(tickets, arm, seed):
    sessions = [(BillingInterview if arm.telemetry == "billing" else FullInterview)(t.context, arm.cap) for t in tickets]
    for ticket, session in zip(tickets, sessions, strict=True):
        for stage, connector in enumerate(session.inquiries):
            connector.available_index = 1 in menus.valid_choices(connector.phase, ticket.index + stage, ticket.context.regime)
    rng = Random(seed)
    shared = SharedReceipts(tickets, sessions) if arm.public_pool else None
    whole = arm.allocation == "global"

    def labels_for(i):
        t, session = tickets[i], sessions[i]
        return {a: interval(session, a, arm.one_release) for a in (t.incumbent, t.patch)}

    labels = [labels_for(i) for i in range(len(tickets))]
    draws, paid = [], 0
    while paid < arm.cap:
        by_group = paired_bounds(tickets, labels, whole)
        options = {}
        for i, (ticket, session, seen) in enumerate(zip(tickets, sessions, labels, strict=True)):
            if arm.method == "decision" and signed(by_group["all" if whole else ticket.group]) != "trial":
                continue
            weights = warm.probe_values(session, seen, seen.keys(), "coverage", arm.cap - paid)
            for token, weight in weights.items():
                fee = session.fee(token)
                if not fee or fee > arm.cap - paid:
                    continue
                address = shared.address(i, token) if shared else (i, token)
                if shared and address in shared.purchases:
                    continue
                proposal = (fee, i, token)
                first, strength = options.get(address, (proposal, 0))
                options[address] = min(proposal, first), strength + weight
        if not options:
            break
        choices = list(options.values())
        step, _ = (rng.choice(choices) if arm.method == "random" else
                   min(choices, key=lambda row: (-Fraction(row[1]) / row[0][0], row[0])))
        cost, i, token = step
        stage, probe = token
        s = sessions[i]
        s.inquiries[stage].buy(probe)
        s.close()
        for j in shared.publish(i, token) if shared is not None else (i,):
            labels[j] = warm.update_rows(labels[j], labels_for(j))
        paid += cost
        draws.append([tickets[i].key, stage, probe.tool, probe.key, cost])
    return labels, draws


def update(status, bounds):
    for group, interval_ in bounds.items():
        conclusion = signed(interval_)
        if conclusion != "trial":
            status[group] = conclusion


def check(tickets, arm, spec, status, decision_at):
    settled_at = max(t.index + 1 for t in tickets)
    if settled_at >= decision_at:
        raise ValueError("A rollout decision tried to use an open successor")
    if arm.method == "oracle":
        rows = [{a: delayed.TwoReleaseCost(v, v) for a in (t.incumbent, t.patch)
                 for v in (t.context.exact(a),)} for t in tickets]
        draws = []
    else:
        rows, draws = audit(tickets, arm, spec["probe_seed"] + settled_at)
    bounds = paired_bounds(tickets, rows, arm.allocation == "global")
    before = dict(status)
    update(status, bounds)
    event = {"matured_at": settled_at, "previous": before, "next": dict(status), "bounds": bounds,
             "sources": sorted({t.source for t in tickets}), "n": len(tickets)}
    if arm.defer:
        event["reviewed_at"] = decision_at
    for t, row in zip(tickets, rows, strict=True):
        for a, cert in row.items():
            if not cert.lower <= t.context.exact(a, arm.one_release) <= cert.upper:
                raise ValueError("A mature audit excluded its independently replayed two-release cost")
    purchase_at = decision_at if arm.defer else settled_at
    return event, [[purchase_at, *draw] for draw in draws]


def run(paths, parent, frozen, regime, spec, arm, *, trace_states=False):
    anchors = spec["anchors"]
    raw = {key: dict(world.initial.raw) for key, world in paths.items()}
    bills = Counter()
    status = defaultdict(lambda: "trial")
    trace, checks, all_draws, rollouts = [], [], [], []
    states = {}
    pending = {}
    available = {}
    for i in range(len(next(iter(paths.values())).phases)):
        visits = defaultdict(list)
        actions = {}
        for key, world in paths.items():
            default, allowed, view = receiver.parent_action(world, i, frozenset(raw[key]), parent, regime)
            actions[key] = default
            if i in anchors:
                name, a = group_for(view, frozen)
                if a in allowed and a != default:
                    visits[name].append((key, default, a))
        if i in anchors:
            if trace_states:
                states[i] = {key: sorted(pool) for key, pool in raw.items()}
            if arm.defer:
                ready = [t for g in visits for t in available.pop(g, ())]
                if ready:
                    event, taken = check(ready, arm, spec, status, i)
                    checks.append(event)
                    all_draws.extend(taken)
            for group, group_visits in visits.items():
                group_visits.sort(key=lambda row: deployment_order(row[0], i))
                mode = status["all" if arm.allocation == "global" else group]
                if arm.allocation == "always" or (arm.allocation == "known" and group == "regional"):
                    n = len(group_visits)
                elif arm.allocation in ("scoped", "global", "canary"):
                    n = {"on": len(group_visits), "off": 0, "trial": spec["canaries"]}[mode]
                else:
                    n = 0
                edits = []
                for rank, (key, incumbent, patch) in enumerate(group_visits):
                    world = paths[key]
                    if rank < n:
                        actions[key] = patch
                        edits.append(key)
                        rollouts.append((world, i, frozenset(raw[key]), incumbent, patch))
                    if rank < spec["audit_examples"] and i != anchors[-1] and arm.allocation in ("scoped", "global"):
                        window = warm.Window(world, i, frozenset(raw[key]))
                        pending[key] = group, incumbent, patch, window
                trace.append({"anchor": i, "group": group, "status": mode, "eligible": len(group_visits), "edited": edits})

        steps = {key: run_step(world, i, raw[key], actions[key]) for key, world in paths.items()}
        for key, step in steps.items():
            bills[key] += step.bill
            raw[key] = step.raw
        if i in anchors:
            pending = {key: (*data, steps[key]) for key, data in pending.items()}
        elif pending:
            tickets = []
            for key, (group, incumbent, patch, window, first) in pending.items():
                pair = SettledPair(window, parent, regime, first, steps[key])
                tickets.append(Ticket(key, group, i - 1, pair, incumbent, patch))
            if arm.defer:
                just_settled = defaultdict(list)
                for ticket in tickets:
                    just_settled[ticket.group].append(ticket)
                available.update(just_settled)
            else:
                event, taken = check(tickets, arm, spec, status, i + 1)
                checks.append(event)
                all_draws.extend(taken)
            pending = {}

    # The following evaluator uses full archives only after the last decision.
    signs = Counter()
    for w, i, state, incumbent, patch in rollouts:
        delta = (receiver.pair_cost(w, i, state, patch, parent, regime)
                 - receiver.pair_cost(w, i, state, incumbent, parent, regime))
        signs.update(harmful=int(delta > 0), beneficial=int(delta < 0), neutral=int(delta == 0),
                     verified_pair_delta=delta)
    output = {"cash": dict(bills), "audit": sum(d[-1] for d in all_draws), "draws": all_draws,
              "rollout": trace, "updates": checks, "applied": len(rollouts), "local_effects": dict(signs)}
    if trace_states:
        output["incoming_cache_keys"] = states
    return output
