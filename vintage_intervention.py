"""Buy mature historical evidence for the actual edit decision in a warmed harness."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction
from random import Random

import vintage_delayed_feedback as delayed
import vintage_lazy_feedback as lazy
import vintage_lifecycle_engine as life
from vintage_intervention_receipts import SharedReceipts

KEEP = -1


class Window:
    """A two-release view of an existing path, preserving the prior workload metadata."""

    def __init__(self, world, start, incoming):
        if not 0 < start < len(world.phases) - 1:
            raise ValueError("A warm intervention requires a predecessor and a successor")
        self.world = world
        self.offset = start
        self.phases = world.phases[start:start + 2]
        self.start = incoming
        previous = self.phases[0].old
        self.initial = delayed.archive({key: previous[key] for key in incoming})

    def public(self, i, observed, mode):
        return self.world.public(self.offset + i, observed, mode)

    def transition(self, i, observed, action):
        return self.world.transition(self.offset + i, observed, action)


def scope(view):
    coverage = 100 * view["retained"]
    size = view["available"]
    return f'{view["price"]}/{"low" if coverage < 25 * size else "high" if coverage >= 75 * size else "middle"}'


@dataclass(frozen=True)
class Example:
    key: str
    source: str
    group: str
    context: delayed.Portfolio


def examples(paths, parent, anchors):
    for key, world in paths:
        source = key.split("/", 1)[0]
        observed = world.start
        for i, phase in enumerate(world.phases):
            current = world.public(i, observed, "hidden")
            if i in anchors:
                pair = delayed.Portfolio(Window(world, i, observed), parent)
                yield Example(f"{key}/{i + 1}", source, scope(current), pair)
            action, invalid = life.normalize(parent(current), phase)
            if invalid:
                raise ValueError("Incumbent proposed an invalid action")
            observed = world.transition(i, observed, action).observed


def admissible(windows, change_floor, required_sources):
    counts = Counter()
    support = defaultdict(set)
    for e in windows:
        for a in life.legal(e.context.opening):
            if a != e.context.initial:
                counts[e.group, a] += 1
                support[e.group, a].add(e.source)
    by_group = {e.group: set() for e in windows}
    for (group, a), n in counts.items():
        if n >= change_floor and len(support[group, a]) >= required_sources:
            by_group[group].add(a)
    return by_group


def envelopes(windows, admissible_actions, rows):
    scores = {group: {a: [0, 0] for a in (*sorted(actions), KEEP)} for group, actions in admissible_actions.items()}
    for e, row in zip(windows, rows, strict=True):
        for a in admissible_actions[e.group]:
            b = scores[e.group][a]
            b[0] += row[a].lower - e.context.baseline
            b[1] += row[a].upper - e.context.baseline
    return scores


def shortlist(scores):
    """Keep only actions whose certified intervals still permit a different winner."""
    threshold = min(hi for _, hi in scores.values())
    challengers = {a for a, (lo, hi) in scores.items() if lo < threshold or (lo == threshold and hi == threshold)}
    if len(challengers) <= 1:
        return set()
    return challengers - {KEEP}


def selected(scores):
    return {g: min(by_action, key=lambda a: (by_action[a][1], a)) for g, by_action in scores.items()}


def cost_rows(interview):
    return {a: interview.compare(a) for a in life.legal(interview.context.opening)}


def probe_values(interview, row, actions, method, remaining):
    for local in interview.inquiries:
        local.cap = local.spent + remaining
    if method == "improvement":
        return interview.candidates({a: row[a] for a in actions if not row[a].cost_known}, method, interview.context.baseline)
    return interview.candidates({a: row[a] for a in actions if not row[a].cost_known}, "coverage", interview.context.baseline)


def update_rows(old, new):
    joint = {}
    for a, rebound in new.items():
        before = old[a]
        lo, hi = max(before.lower, rebound.lower), min(before.upper, rebound.upper)
        if lo > hi:
            raise ValueError("Purchased evidence contradicted a previous bound")
        joint[a] = delayed.TwoReleaseCost(lo, hi, rebound.blocker)
    return joint


def collect(windows, allowed, method, cap, seed, *, interview_type=lazy.LazyInterview, share=False,
            stop_on_promotion=False, planning_cap=None):
    interviews = [interview_type(e.context, cap) for e in windows]
    rows = [cost_rows(session) for session in interviews]
    draws, spent = [], 0
    prng = Random(seed)
    board = SharedReceipts(windows, interviews) if share else None
    lookahead = cap if planning_cap is None else max(cap, planning_cap)
    while spent < cap and method != "passive":
        scores = envelopes(windows, allowed, rows)
        if stop_on_promotion and any(a != KEEP for a in selected(scores).values()):
            break
        focus = {g: shortlist(cell) for g, cell in scores.items()} if method == "decision" else allowed
        # A deterministic preference uses only current receipts and public fees.
        options = []
        shared = {}
        still = cap - spent
        for i, (e, session, row) in enumerate(zip(windows, interviews, rows, strict=True)):
            actions = focus[e.group] - {e.context.initial}
            if not actions:
                continue
            weights = probe_values(session, row, actions, method, lookahead - spent)
            for token, weight in weights.items():
                fee = session.fee(token)
                if weight > 0 and fee and fee <= still:
                    option = (i, token, fee, weight)
                    if board is None:
                        options.append(option)
                    else:
                        address = board.address(i, token)
                        if address in board.purchases:
                            continue
                        saved, total_weight = shared.get(address, (option, 0))
                        if (fee, i, token) < (saved[2], saved[0], saved[1]):
                            saved = option
                        shared[address] = (saved, total_weight + weight)
        if board is not None:
            options = [(*option[:3], weight) for option, weight in shared.values()]
        if not options:
            break
        if method == "random":
            i, token, fee, _ = prng.choice(options)
        else:
            i, token, fee, _ = min(options, key=lambda option: (-Fraction(option[3]) / option[2], option[2], option[:2]))
        session = interviews[i]
        phase, probe = token
        session.inquiries[phase].buy(probe)
        session.spent += fee
        session.close()
        notified = board.publish(i, token) if board is not None else (i,)
        for j in notified:
            rows[j] = update_rows(rows[j], cost_rows(interviews[j]))
        spent += fee
        draws.append((windows[i].key, phase, probe.tool, probe.key, fee))
    return rows, draws
