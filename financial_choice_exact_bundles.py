"""Finite adaptive acquisition with protected outcomes and priced observation bundles."""

from functools import cache
from itertools import product

from financial_choice_proof import UNKNOWN


class ExactBundles:
    """Optimize protected coverage with separate cash, ordinary and premium limits."""

    def __init__(self, quote, actions, observed, rates, products):
        self.worlds = tuple(product(*((0, 1) if bit == UNKNOWN else (bit,) for bit in observed)))
        all_worlds = (1 << len(self.worlds)) - 1
        positions = {role: i for i, role in enumerate(quote.required)}
        cheapest = tuple(quote.prices(world) for world in self.worlds)
        acceptable = {a: sum(1 << i for i, row in enumerate(cheapest) if row[a] == min(row.values())) for a in actions}
        choices = [("read", role, (role,), (rate, 0, 0)) for role, rate in rates.items()]
        choices += [(kind, name, roles, (fee, fee, fee)) for name, kind, roles, fee in products if kind == "aggregate"]
        partitions = []
        moves = []
        for kind, name, roles, fees in choices:
            indices = tuple(positions[role] for role in roles)
            cells = {}
            for i, world in enumerate(self.worlds):
                key = tuple(world[j] for j in indices)
                cells[key] = cells.get(key, 0) | (1 << i)
            if len(cells) > 1:
                moves.append((kind, name, roles, fees, cells))
                partitions.append((tuple(cells.values()), fees))

        @cache
        def optimal(worlds, caps, required):
            for action, action_mask in acceptable.items():
                if worlds & action_mask == worlds:
                    return worlds, 0, action, None
            winner = None if required else (0, 0, None, None)
            for i, (cells, prices) in enumerate(partitions):
                if any(fee > cap for fee, cap in zip(prices, caps, strict=True)):
                    continue
                cells = [mask for cell in cells if (mask := worlds & cell)]
                if len(cells) <= 1:
                    continue
                remaining = tuple(cap - fee for fee, cap in zip(prices, caps, strict=True))
                branches = [optimal(cell, remaining, required & cell) for cell in cells]
                if any(branch is None for branch in branches):
                    continue
                covered = sum(value[0] for value in branches)
                fees = prices[0] * worlds.bit_count() + sum(value[1] for value in branches)
                if winner is None or (covered.bit_count(), -fees) > (winner[0].bit_count(), -winner[1]):
                    winner = covered, fees, None, i
            return winner

        self.all_worlds = all_worlds
        self.optimal = optimal
        self.moves = moves

    def best(self, caps, required=0):
        plan = self.optimal(self.all_worlds, caps, required)
        return None if plan is None else plan[:2]

    def fixed_first(self, caps, kind, name, *, required=0):
        """Return the best attainable support and cost after a nominated first move."""
        for move_kind, move_name, _, fees, cells in self.moves:
            if (kind, name) != (move_kind, move_name):
                continue
            if any(fee > cap for fee, cap in zip(fees, caps, strict=True)):
                return None
            remaining = tuple(cap - fee for fee, cap in zip(fees, caps, strict=True))
            branches = [self.optimal(worlds, remaining, required & worlds) for worlds in cells.values()]
            if any(branch is None for branch in branches):
                return None
            return sum(branch[0] for branch in branches), (
                fees[0] * len(self.worlds) + sum(branch[1] for branch in branches)
            )
        return None

    def execute(self, caps, observe, *, required=0):
        worlds = self.all_worlds
        while True:
            plan = self.optimal(worlds, caps, required & worlds)
            if plan is None:
                raise ValueError("No policy protects the requested compatible worlds")
            _, _, action, index = plan
            if index is None:
                return action
            kind, name, roles, fees, cells = self.moves[index]
            facts = tuple(observe(kind, name, roles, fees[0]))
            if facts not in cells or not worlds & cells[facts]:
                raise ValueError("Paid evidence contradicted already observed facts")
            worlds &= cells[facts]
            caps = tuple(cap - fee for fee, cap in zip(fees, caps, strict=True))
