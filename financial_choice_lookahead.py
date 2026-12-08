"""Bounded search over observable branches of a protected quote."""

from fractions import Fraction
from functools import cache

from financial_choice_proof import UNKNOWN, endpoints


class CertificateLookahead:
    """Rank affordable reads by positive certificates in their possible continuations."""

    def __init__(self, quote, actions, rates, index, *, depth=2, width=5):
        self.quote = quote
        self.actions = actions
        self.rates = rates
        self.index = index
        self.depth = depth
        self.width = width
        self.evaluations = 0

    def next_read(self, observation, roles, allowance):
        @cache
        def certified(state):
            self.evaluations += 1
            worst, best = endpoints(self.quote, state)
            ordered = sorted(best, key=best.__getitem__)
            first, second = ordered[:2]
            return any(worst[action] <= best[second if action == first else first] for action in self.actions)

        @cache
        def plan(state, remaining, balance, depth):
            if certified(state):
                return 1, 0, None
            if depth == 0:
                return 0, 0, None
            eligible = [role for role in remaining if self.rates[role] <= balance]
            value = (0, 0)
            winner = None
            for role in eligible[:self.width]:
                i = self.index[role]
                fee = self.rates[role]
                rest = tuple(entry for entry in remaining if entry != role)
                branches = [plan((*state[:i], bit, *state[i + 1:]), rest, balance - fee, depth - 1) for bit in (0, 1)]
                chance = Fraction(sum(branch[0] for branch in branches), 2)
                cost = fee + Fraction(sum(branch[1] for branch in branches), 2)
                score = chance, -cost
                if score > value:
                    winner, value = role, score
            return value[0], -value[1], winner

        candidates = tuple(role for role in roles if observation[self.index[role]] == UNKNOWN)
        return plan(tuple(observation), candidates, allowance, self.depth)[2]
