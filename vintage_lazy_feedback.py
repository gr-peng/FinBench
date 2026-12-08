"""Replay a known snapshot acquisition without reading unused predecessor values."""

from collections.abc import Mapping

import vintage_active_feedback as audit
import vintage_delayed_feedback as delay


class CarriedSnapshot(Mapping):
    """The snapshot identifies its complete key set before any value is obtained for teaching."""

    def __init__(self, keys, recorded):
        self.keys_in_snapshot = keys
        self.recorded = recorded

    def __iter__(self):
        return iter(self.keys_in_snapshot)

    def __len__(self):
        return len(self.keys_in_snapshot)

    def __contains__(self, key):
        return key in self.keys_in_snapshot

    def __getitem__(self, key):
        if key not in self:
            raise KeyError(key)
        if key not in self.recorded:
            # An ordinary successor reads this value only after certifying old/new equality.
            raise audit.Unresolved(audit.Probe("current", key))
        return self.recorded[key]


class LazyInterview(delay.DelayedInterview):
    def compare(self, action):
        if action != 2:
            return super().compare(action)
        first, second = self.inquiries
        fee = first.phase.price
        carried = frozenset(first.new_keys)
        if not fee or any(not carried.issuperset(q.keys) for q in first.phase.requests):
            raise ValueError("Snapshot must be offered and cover all requested values")
        later = self.context.later_action(carried)
        if later == 2:
            second_fee = second.phase.price
            if not second_fee or any(not second.new_keys.issuperset(q.keys) for q in second.phase.requests):
                raise ValueError("Successor snapshot must be offered and cover all requested values")
            return delay.TwoReleaseCost(fee + second_fee, fee + second_fee)
        earlier = delay.archive(CarriedSnapshot(carried, second.previous))
        result = second.replay(later, earlier=earlier)
        return delay.TwoReleaseCost(fee + result.lower, fee + result.upper,
                                    (1, result.need) if result.need is not None else None)
