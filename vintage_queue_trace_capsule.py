"""Attested counts for a versioned observation likelihood and exact partial recovery."""

from collections import Counter
from dataclasses import asdict, dataclass
import hashlib
import hmac
import json


BASE = tuple(f"{label}/{risk}/{cache}" for label in ("stale", "positive")
             for risk in (0, 1) for cache in (0, 1))
POSITION = "first_field_positive"
CONTRACTS = {
    "receipt-counts/1": BASE,
    "receipt-counts/reordered": tuple(reversed(BASE)),
    "receipt-counts/position": (*BASE, POSITION),
}
MAX_SUPPORT = 100_000
MAX_CAPSULE_BYTES = 4_000_000


def encode(data):
    return json.dumps(data, separators=(",", ":"), sort_keys=True, allow_nan=False).encode()


def commitment(data):
    return hashlib.sha256(encode(data)).hexdigest()


@dataclass(frozen=True)
class Event:
    stream: str
    turn: int
    group: str
    receipt: str
    public_support: str


@dataclass(frozen=True)
class Receipt:
    event: Event
    contract: str
    before: Counter
    after: Counter


def cells(before, after):
    return [(*feature, before[feature], after[feature]) for feature in sorted(before)]


def counts(rows, size):
    if not rows or len(rows) > MAX_SUPPORT:
        raise ValueError("Invalid support size")
    before, after = Counter(), Counter()
    for row in rows:
        if (type(row) not in (tuple, list) or len(row) != size + 2
                or any(type(value) is not int or not 0 <= value <= MAX_SUPPORT for value in row)):
            raise ValueError("Invalid feature count")
        feature = tuple(row[:size])
        available, observed = row[-2:]
        if not available or observed > available or feature in before:
            raise ValueError("Receipt must contain unique cells and a subset of prior support")
        before[feature] = available
        if observed:
            after[feature] = observed
    if not after or before.total() > MAX_SUPPORT:
        raise ValueError("Empty observed support or oversized prior support")
    return before, after


def sign(key, body):
    return hmac.digest(key, encode(body), "sha256").hex()


def issue(key, receipt):
    if receipt.after - receipt.before:
        raise ValueError("The observation contains a cell outside the prior")
    rows = cells(receipt.before, receipt.after)
    counts(rows, len(CONTRACTS[receipt.contract]))
    body = [receipt.contract, asdict(receipt.event), rows]
    return encode([body, sign(key, body)])


class Ledger:
    """Admit one trusted observation per expected event into one learning run."""

    def __init__(self, key):
        self.key = key
        self._seen = set()

    def admit(self, wire, expected, contract):
        if len(wire) > MAX_CAPSULE_BYTES:
            raise ValueError("Oversized evidence capsule")
        envelope = json.loads(wire)
        if type(envelope) is not list or len(envelope) != 2:
            raise ValueError("Invalid evidence envelope")
        body, tag = envelope
        if type(tag) is not str or not hmac.compare_digest(sign(self.key, body), tag):
            raise ValueError("Invalid evidence attestation")
        if (type(body) is not list or len(body) != 3 or body[0] != contract
                or body[1] != asdict(expected) or contract not in CONTRACTS):
            raise ValueError("Unregistered evidence contract or unexpected event")
        identity = (expected.stream, expected.turn)
        if identity in self._seen:
            raise ValueError("Evidence event already admitted")
        before, after = counts(body[2], len(CONTRACTS[contract]))
        self._seen.add(identity)
        return Receipt(expected, contract, before, after)


def projection(source, target):
    origin, destination = CONTRACTS[source], CONTRACTS[target]
    if not set(destination) <= set(origin):
        raise ValueError("Target coordinates require additional evidence")
    return tuple(origin.index(label) for label in destination)


def project(counter, positions):
    projected = Counter()
    for feature, count in counter.items():
        projected[tuple(feature[i] for i in positions)] += count
    return projected


def migrate(evidence, target):
    positions = projection(evidence.contract, target)
    return Receipt(evidence.event, target, project(evidence.before, positions), project(evidence.after, positions))


def prior_snapshot(contract, before):
    return commitment([contract, cells(before, Counter())])


def refine(evidence, target, public_before):
    """Return the unique refined receipt, or an explicit feasible ambiguity witness.

    The full pre-action histogram is externally supplied and bound at issuance.
    Each coarse observed count constrains a disjoint set of integer allocations.
    """
    if prior_snapshot(target, public_before) != evidence.event.public_support:
        raise ValueError("Refinement uses a different pre-action support snapshot")
    positions = projection(target, evidence.contract)
    if project(public_before, positions) != evidence.before:
        raise ValueError("Public support and admitted counts disagree")
    groups = {}
    for feature, mass in sorted(public_before.items()):
        groups.setdefault(tuple(feature[i] for i in positions), []).append((feature, mass))
    lower = Counter()
    for coarse, subcells in groups.items():
        observed = evidence.after[coarse]
        available = evidence.before[coarse]
        for fine, capacity in subcells:
            left = max(0, observed - (available - capacity))
            right = min(observed, capacity)
            if left != right:
                return None, (fine, left, right)
            if left:
                lower[fine] = left
    return Receipt(evidence.event, target, Counter(public_before), lower), None
