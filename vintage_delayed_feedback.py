"""Identify and buy feedback for the cost of a policy change across two publications."""

from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from random import Random

import vintage_active_feedback as audit
import vintage_lifecycle_engine as life
import vintage_stream_data as data


@dataclass(frozen=True)
class TwoReleaseCost:
    lower: int
    upper: int
    blocker: tuple | None = None

    @property
    def cost_known(self):
        return self.lower == self.upper


def archive(raw):
    return data.Earlier(raw, {}, 0, 0, 0)


class Portfolio:
    """Version-indexed observations are shared for learning, not granted to a live alternative."""

    def __init__(self, world, parent):
        self.world = world
        self.parent = parent
        self.opening = world.phases[0]
        self.following = world.phases[1]
        if self.opening.current_version != self.following.old_version:
            raise ValueError("The learning observations must describe the same middle release")
        first_state = world.public(0, world.start, "hidden")
        self.initial = life.normalize(parent(first_state), self.opening)[0]
        paid, raw, self.first_log = audit.initial_log(self.opening, world.initial, self.initial)
        prior = archive(raw)
        view = world.public(1, frozenset(raw), "hidden")
        preference = life.normalize(parent(view), self.following)[0]
        continued, _, self.second_log = audit.initial_log(self.following, prior, preference)
        self.after_actual = prior
        self.baseline = paid + continued

    def later_action(self, outgoing):
        visible = self.world.public(1, outgoing, "hidden")
        return life.normalize(self.parent(visible), self.following)[0]

    def reference(self):
        gold = {}
        for action in life.legal(self.opening):
            first = self.world.transition(0, self.world.start, action)
            second = self.world.transition(1, first.observed, self.later_action(first.observed))
            gold[action] = first.cash + second.cash
        if gold[self.initial] != self.baseline:
            raise ValueError("Behavior's original two-release bill did not replay")
        return gold


class DelayedInterview:
    def __init__(self, context, cap):
        self.context = context
        self.cap = cap
        self.spent = 0
        self.inquiries = (
            audit.Interview(context.opening, context.world.initial, context.first_log, cap, True),
            audit.Interview(context.following, context.after_actual, context.second_log, cap, True),
        )
        before, after = self.inquiries
        # The exact middle edition lives in one dictionary for both learning connectors.
        for k, v in after.previous.items():
            if k in before.tape.raw and before.tape.raw[k] != v:
                raise ValueError("Two receipts disagree about a shared archive version")
            before.tape.raw[k] = v
        after.previous = before.tape.raw
        after.source.previous = after.previous
        self.close()

    def close(self):
        a, b = self.inquiries
        while True:
            old_size = len(a.previous) + len(a.tape.raw) + len(b.tape.raw)
            a.close_equalities()
            b.close_equalities()
            if old_size == len(a.previous) + len(a.tape.raw) + len(b.tape.raw):
                break

    @staticmethod
    def one_probe(stage, probe):
        if stage == 1 and probe.tool == "old":
            return 0, audit.Probe("current", probe.key)
        return stage, probe

    def fee(self, token):
        stage, probe = token
        return self.inquiries[stage].fee(probe)

    def compare(self, action):
        first, second = self.inquiries
        earlier = first.replay(action)
        next_phase = self.context.following
        if earlier.outgoing is None:
            largest = max(audit.upper_cost(next_phase, a) for a in life.legal(next_phase))
            return TwoReleaseCost(earlier.lower, earlier.upper + largest, (0, earlier.need))
        prior = archive({k: first.tape.raw[k] for k in earlier.outgoing})
        later_action = self.context.later_action(earlier.outgoing)
        later = second.replay(later_action, earlier=prior)
        return TwoReleaseCost(earlier.lower + later.lower, earlier.upper + later.upper,
                              (1, later.need) if later.need is not None else None)

    def candidates(self, alternatives, method, baseline):
        weights = Counter()
        for record in alternatives.values():
            if record.blocker is None:
                continue
            stage, need = record.blocker
            direct = self.one_probe(stage, need)
            possible = self.inquiries[stage].possible_resolution(need)
            local = {}
            for probe, chance in possible.items():
                p = self.one_probe(stage, probe)
                if self.inquiries[p[0]].affordable(p[1]):
                    local[p] = max(local.get(p, 0), chance)
            for p, resolves in local.items():
                if method == "frequency":
                    weights[p] += int(p == direct)
                elif method == "improvement":
                    weights[p] += resolves * max(0, baseline - record.lower)
                else:
                    weights[p] += resolves
        return weights

    def collect(self, method, seed):
        prng = Random(seed)
        valid = life.legal(self.context.opening)
        purchases = []
        while True:
            alternatives = {key: self.compare(key) for key in valid}
            if self.spent >= self.cap or method == "passive":
                break
            for opts in self.inquiries:
                opts.cap = opts.spent + self.cap - self.spent
            choices = self.candidates(alternatives, method, self.context.baseline)
            if not choices or (method == "improvement" and not max(choices.values())):
                break
            if method == "random":
                action = prng.choice(sorted(choices))
            else:
                def order(p, choices=choices):
                    fee = self.fee(p)
                    gain = choices[p] if method == "frequency" else Fraction(choices[p]) / fee
                    return -gain, fee, p
                action = min(choices, key=order)
            stage, probe = action
            bought = self.inquiries[stage]
            bought.buy(probe)
            self.spent += self.fee(action)
            purchases.append(action)
            self.close()
        baseline = alternatives[self.context.initial]
        if not baseline.cost_known or baseline.lower != self.context.baseline or self.spent > self.cap:
            raise ValueError("Buying learning evidence changed the original deployed trace")
        return alternatives, self.spent, purchases
