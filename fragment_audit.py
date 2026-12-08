"""Compose trusted, versioned observations of explicitly scoped state."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Fragment:
    epoch: int
    values: dict


@dataclass(frozen=True)
class Delta:
    before: int
    after: int
    covered: frozenset
    changed: frozenset

    def __post_init__(self):
        if self.before < 0 or self.after != self.before + 1:
            raise ValueError("A delta must link consecutive versions")

    def carries(self, field):
        return field in self.covered and field not in self.changed


def evidence(head, fragments, deltas, method="verified"):
    """Find values with an unbroken proof up to the head of one state lineage.

    The caller supplies authenticated records from that lineage. In particular,
    coverage is a certified assertion, including for deltas that report no writes.
    """
    by_link = {}
    for delta in deltas:
        by_link.setdefault(delta.before, []).append(delta)
    values, conflicts = {}, set()
    for fragment in sorted(fragments, key=lambda item: item.epoch):
        if not 0 <= fragment.epoch <= head:
            raise ValueError("A fragment is outside the observed version history")
        for field, value in fragment.values.items():
            if method == "unversioned":
                values[field] = value
                continue
            if method == "same_epoch" and fragment.epoch != head:
                continue
            for before in range(fragment.epoch, head):
                records = by_link.get(before, ())
                if not records or any(field in record.changed for record in records):
                    break
                if method != "open_delta" and not any(record.carries(field) for record in records):
                    break
            else:
                if field in values and values[field] != value:
                    conflicts.add(field)
                values[field] = value
    return values, conflicts


def classify(required, values, conflicts=()):
    if any(field in conflicts for field in required):
        return "hold"
    if any(values[field] != value for field, value in required.items() if field in values):
        return "deny"
    if required.keys() <= values.keys():
        return "approve"
    return "hold"


def commit_epoch(approved_epoch, current_epoch, action):
    """Compare the epoch at publication within the same commit boundary."""
    if action == "approve" and current_epoch != approved_epoch:
        return "hold"
    return action
