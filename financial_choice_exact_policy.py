"""Exact adaptive read policies with protected outcomes on finite compatible worlds."""

from functools import cache
from itertools import product

from financial_choice_proof import UNKNOWN


class ExactReads:
    """Optimize coverage under equally weighted worlds, breaking ties by read fees."""

    def __init__(self, quote, actions, rates, before, order):
        self.positions = {role: i for i, role in enumerate(quote.required)}
        self.actions = tuple(actions)
        self.licensed = tuple(self.positions[role] for role in order)
        self.rates = {self.positions[role]: fee for role, fee in rates.items()}
        self.worlds = tuple(product(*((0, 1) if bit == UNKNOWN else (bit,) for bit in before)))
        prices = tuple(quote.prices(world) for world in self.worlds)
        self.optimal = tuple(frozenset(a for a in self.actions if row[a] == min(row.values())) for row in prices)
        self.universe = (1 << len(self.worlds)) - 1
        by_bit = {
            (i, bit): sum(1 << j for j, world in enumerate(self.worlds) if world[i] == bit)
            for i in self.licensed for bit in (0, 1)
        }
        by_action = {action: sum(1 << j for j, best in enumerate(self.optimal) if action in best)
                     for action in self.actions}

        @cache
        def plan(world_mask, budget, required):
            for action, optimal in by_action.items():
                if world_mask & optimal == world_mask:
                    return world_mask, 0, action, None
            winner = None if required else (0, 0, None, None)
            for i in self.licensed:
                fee = self.rates[i]
                if fee > budget:
                    continue
                left = world_mask & by_bit[i, 0]
                right = world_mask & by_bit[i, 1]
                if not left or not right:
                    continue
                a = plan(left, budget - fee, required & left)
                b = plan(right, budget - fee, required & right)
                if a is None or b is None:
                    continue
                covered = a[0] | b[0]
                total = fee * world_mask.bit_count() + a[1] + b[1]
                if winner is None or (covered.bit_count(), -total) > (winner[0].bit_count(), -winner[1]):
                    winner = covered, total, None, i
            return winner

        self.plan = plan
        self.by_bit = by_bit

    def best(self, budget, required=0):
        return self.plan(self.universe, budget, required)

    def replay(self, world, budget):
        return self.execute(budget, world.__getitem__)

    def execute(self, budget, read, *, required=0):
        mask = self.universe
        total = 0
        while True:
            plan = self.plan(mask, budget, required & mask)
            if plan is None:
                raise ValueError("No adaptive evidence policy can preserve the requested worlds")
            _, _, action, index = plan
            if index is None:
                return action, total
            fee = self.rates[index]
            total += fee
            budget -= fee
            mask &= self.by_bit[index, read(index)]

    def leaves(self, budget):
        pending = [(self.universe, budget)]
        while pending:
            mask, remaining = pending.pop()
            _, _, action, read = self.plan(mask, remaining, 0)
            if read is None:
                yield mask, budget - remaining, action
            else:
                balance = remaining - self.rates[read]
                pending.extend((mask & self.by_bit[read, bit], balance) for bit in (0, 1))
