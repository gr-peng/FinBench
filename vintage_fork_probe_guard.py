"""Guard a paid probe menu with an executable upper bound on the remaining cost."""

from functools import cache

from vintage_fork_probe_policy import KINDS


class Guard:
    def __init__(self, belief, joint_fee):
        self.belief = belief
        self.joint_fee = joint_fee

    @cache
    def suffix_cost(self, survivors, anchors):
        """Price a sufficient suffix of direct checks, pairing them where cheaper."""
        first_scopes, first_lags = self.belief.patches[survivors[0]]
        scope_unknown = [0] * len(KINDS)
        timing_unknown = 0
        for index in survivors[1:]:
            scopes, lags = self.belief.patches[index]
            for kind, mask in enumerate(scopes):
                scope_unknown[kind] |= first_scopes[kind] ^ mask
            for channel, lagged in enumerate(lags):
                if first_lags[channel] != lagged:
                    timing_unknown |= 1 << channel
        fields = sum(mask.bit_count() for mask in scope_unknown)
        timers = timing_unknown.bit_count()
        new_anchors = sum(bool(mask and not anchors & (1 << kind)) for kind, mask in enumerate(scope_unknown))
        separate = 4 * (fields + new_anchors) + 2 * timers
        return separate - min(fields, timers) * max(0, 6 - self.joint_fee)

    def menu(self, survivors, options, anchors, budget):
        """Offer only informative purchases that preserve a completion path in every branch."""
        certified = {}
        for item in options:
            partitions = {}
            for index in survivors:
                value = self.belief.predictions[item.name][index]
                partitions.setdefault(value, []).append(index)
            if len(partitions) < 2:
                continue
            after = anchors | item.anchor
            price = item.cost(anchors)
            remaining = max(self.suffix_cost(tuple(cell), after) for cell in partitions.values())
            if price + remaining <= budget:
                certified[item.name] = price + remaining
        return certified


def worst_remaining(guard):
    """Spend as much certified slack as possible at each observed prefix."""
    def choose(current, options, ready, anchors, history, budget):
        certified = guard.menu(current, options, anchors, budget)
        if not certified:
            raise ValueError("The guarded planner lost its completion path")
        return min(certified, key=lambda name: (-certified[name], name)), False
    return choose
