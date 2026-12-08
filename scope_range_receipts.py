"""Check complete intervals of pinned filing data and reuse verified coverage."""

import bisect
import datetime as dt
import json
from dataclasses import dataclass
from hashlib import sha256


class ProofError(ValueError):
    pass


def wire(data):
    return json.dumps(data, separators=(",", ":"), ensure_ascii=True).encode()


def is_date(value):
    if not isinstance(value, str):
        return False
    try:
        return dt.date.fromisoformat(value).isoformat() == value
    except ValueError:
        return False


def checked_digest(value):
    if not isinstance(value, str) or len(value) != 64:
        raise ProofError("A proof digest must be a SHA-256 hex string")
    try:
        digest = bytes.fromhex(value)
    except ValueError as error:
        raise ProofError("Invalid proof digest") from error
    if len(digest) != 32 or value != digest.hex():
        raise ProofError("Noncanonical proof digest")
    return digest


@dataclass(frozen=True, order=True)
class Fact:
    end: str
    days: int
    tag: str
    amount: int

    def __post_init__(self):
        if (
            not is_date(self.end)
            or type(self.days) is not int
            or self.days < 0
            or not isinstance(self.tag, str)
            or not self.tag
            or type(self.amount) is not int
        ):
            raise ProofError("Invalid filing fact")

    @property
    def key(self):
        return self.end, self.days

    def document(self):
        return [self.end, self.days, self.tag, self.amount]

    @classmethod
    def from_document(cls, item):
        if not isinstance(item, list) or len(item) != 4:
            raise ProofError("Invalid fact representation")
        return cls(*item)


@dataclass(frozen=True)
class Scope:
    issuer: str
    accession: str
    end: str
    low: int
    high: int

    def __post_init__(self):
        if (
            not all(
                isinstance(value, str) and value
                for value in (self.issuer, self.accession)
            )
            or not is_date(self.end)
            or type(self.low) is not int
            or type(self.high) is not int
            or not 0 <= self.low <= self.high
        ):
            raise ProofError("Invalid requested scope")

    def contains(self, fact):
        return fact.end == self.end and self.low <= fact.days <= self.high

    def document(self):
        return [self.issuer, self.accession, self.end, self.low, self.high]

    @classmethod
    def from_document(cls, item):
        if not isinstance(item, list) or len(item) != 5:
            raise ProofError("Invalid scope representation")
        return cls(*item)


@dataclass(frozen=True)
class Header:
    issuer: str
    accession: str
    size: int
    root: str

    def __post_init__(self):
        if (
            not all(
                isinstance(value, str) and value
                for value in (self.issuer, self.accession)
            )
            or type(self.size) is not int
            or self.size < 0
        ):
            raise ProofError("Invalid filing header")
        checked_digest(self.root)

    def bind(self, scope):
        if (self.issuer, self.accession) != (scope.issuer, scope.accession):
            raise ProofError("The authority header belongs to another filing")

    def document(self):
        return [self.issuer, self.accession, self.size, self.root]

    @classmethod
    def from_document(cls, item):
        if not isinstance(item, list) or len(item) != 4:
            raise ProofError("Invalid filing header representation")
        return cls(*item)


def leaf(fact):
    return sha256(b"L" + wire(fact.document())).digest()


def branch(left, right):
    return sha256(b"B" + left + right).digest()


EMPTY = sha256(b"E").digest()


def build_nodes(facts):
    nodes = {}

    def build(left, right):
        if right - left <= 1:
            digest = EMPTY if left == right else leaf(facts[left])
        else:
            mid = (left + right) // 2
            digest = branch(build(left, mid), build(mid, right))
        nodes[left, right] = digest
        return digest

    build(0, len(facts))
    return nodes


class Ledger:
    """The offline authority builds the ordered index from the full pinned input."""

    def __init__(self, issuer, accession, facts):
        self.facts = tuple(sorted(set(facts)))
        self.keys = tuple(fact.key for fact in self.facts)
        self.nodes = build_nodes(self.facts)
        self.header = Header(
            issuer, accession, len(self.facts), self.nodes[0, len(self.facts)].hex()
        )

    def interval(self, scope):
        self.header.bind(scope)
        return (
            bisect.bisect_left(self.keys, (scope.end, scope.low)),
            bisect.bisect_right(self.keys, (scope.end, scope.high)),
        )

    def frontier(self, lo, hi):
        hashes = []

        def visit(left, right):
            if right <= lo or left >= hi:
                hashes.append(self.nodes[left, right].hex())
            elif right - left > 1:
                mid = (left + right) // 2
                visit(left, mid)
                visit(mid, right)

        if self.facts:
            visit(0, len(self.facts))
        return hashes

    def prove(self, scope):
        start, stop = self.interval(scope)
        left, right = max(0, start - 1), min(len(self.facts), stop + 1)
        return {
            "kind": "range",
            "start": start,
            "count": stop - start,
            "rows": [item.document() for item in self.facts[left:right]],
            "frontier": self.frontier(left, right),
        }

    def prove_many(self, scopes):
        scopes = ordered_scopes(self.header, scopes)
        spans = list(map(self.interval, scopes))
        positions = revealed_positions(self.header.size, spans)
        hashes = []

        def collect(left, right):
            hashes.append(self.nodes[left, right].hex())

        walk_proof(self.header.size, positions, lambda _: None, collect, lambda *_: None)
        return {
            "kind": "multi",
            "spans": [[start, stop - start] for start, stop in spans],
            "rows": [self.facts[i].document() for i in positions],
            "frontier": hashes,
        }

    def full(self):
        return {"kind": "full", "rows": [item.document() for item in self.facts]}

    def member(self, position):
        if type(position) is not int or not 0 <= position < len(self.facts):
            raise ProofError("Position outside filing")
        return {
            "kind": "member",
            "position": position,
            "row": self.facts[position].document(),
            "frontier": self.frontier(position, position + 1),
        }


def check_interval(header, left, rows, hashes):
    if not isinstance(hashes, list):
        raise ProofError("Missing proof frontier")
    right = left + len(rows)
    supplied = iter(hashes)

    def visit(first, last):
        if last <= left or first >= right:
            return checked_digest(next(supplied))
        if last - first == 1:
            return leaf(rows[first - left])
        mid = (first + last) // 2
        return branch(visit(first, mid), visit(mid, last))

    try:
        root = visit(0, header.size) if header.size else EMPTY
    except StopIteration as error:
        raise ProofError("Incomplete proof frontier") from error
    exhausted = object()
    if next(supplied, exhausted) is not exhausted or root.hex() != header.root:
        raise ProofError("Proof does not reconstruct the authority root")


def rows_from(document):
    if not isinstance(document, list):
        raise ProofError("Proof rows must be a list")
    rows = tuple(Fact.from_document(item) for item in document)
    if any(a >= b for a, b in zip(rows, rows[1:])):
        raise ProofError("Source rows are not in canonical order")
    return rows


def ordered_scopes(header, scopes):
    scopes = tuple(scopes)
    if not scopes or any(not isinstance(scope, Scope) for scope in scopes):
        raise ProofError("Expected at least one filing scope")
    for scope in scopes:
        header.bind(scope)
    if len(set(scopes)) != len(scopes):
        raise ProofError("Repeated proof scope")
    return tuple(sorted(scopes, key=lambda s: (s.end, s.low, s.high)))


def checked_span(size, start, count):
    if (
        type(start) is not int
        or type(count) is not int
        or not 0 <= start <= start + count <= size
    ):
        raise ProofError("Invalid proof positions")
    return start, start + count


def revealed_positions(size, spans):
    windows = sorted((max(0, start - 1), min(size, stop + 1)) for start, stop in spans)
    merged = []
    for left, right in windows:
        if merged and left <= merged[-1][1]:
            last_left, last_right = merged[-1]
            merged[-1] = last_left, max(last_right, right)
        else:
            merged.append((left, right))
    return [position for left, right in merged for position in range(left, right)]


def walk_proof(size, positions, visible, hidden, combine):
    """Visit visible leaves and opaque subtrees in canonical order."""
    def visit(left, right, lo, hi):
        if lo == hi:
            return hidden(left, right)
        if right - left == 1:
            return visible(left)
        mid = (left + right) // 2
        split = bisect.bisect_left(positions, mid, lo, hi)
        return combine(visit(left, mid, lo, split), visit(mid, right, split, hi))

    return visit(0, size, 0, len(positions)) if size else EMPTY


def verify_boundaries(scope, inside, predecessor, successor):
    if (
        (predecessor is not None and predecessor.key >= (scope.end, scope.low))
        or (successor is not None and successor.key <= (scope.end, scope.high))
        or any(not scope.contains(fact) for fact in inside)
    ):
        raise ProofError("The proven interval does not cover the requested predicate")


def verify_many(header, scopes, packet):
    scopes = ordered_scopes(header, scopes)
    if not isinstance(packet, dict) or set(packet) != {"kind", "spans", "rows", "frontier"}:
        raise ProofError("Invalid multi-range packet")
    if packet["kind"] != "multi" or not isinstance(packet["spans"], list):
        raise ProofError("Missing multi-range spans")
    if len(packet["spans"]) != len(scopes) or not isinstance(packet["frontier"], list):
        raise ProofError("Multi-range proof does not match requested scopes")
    spans = []
    for span in packet["spans"]:
        if not isinstance(span, list) or len(span) != 2:
            raise ProofError("Invalid multi-range span")
        spans.append(checked_span(header.size, *span))
    rows = rows_from(packet["rows"])
    # Each revealed position needs a row. Bound the sizes before expanding an
    # untrusted span, even when the authority declares a large tree.
    if any(stop - start > len(rows) for start, stop in spans):
        raise ProofError("Multi-range span lacks rows")
    positions = revealed_positions(header.size, spans)
    if len(positions) != len(rows):
        raise ProofError("Multi-range packet lacks its required rows")
    revealed = dict(zip(positions, rows))
    frontier = iter(packet["frontier"])
    try:
        root = walk_proof(
            header.size, positions, lambda i: leaf(revealed[i]),
            lambda *_: checked_digest(next(frontier)), branch
        )
    except StopIteration as error:
        raise ProofError("Incomplete multi-range frontier") from error
    exhausted = object()
    if next(frontier, exhausted) is not exhausted or root.hex() != header.root:
        raise ProofError("Multi-range frontier does not reconstruct the authority root")
    results = {}
    for scope, (start, stop) in zip(scopes, spans):
        inside = tuple(revealed[i] for i in range(start, stop))
        verify_boundaries(scope, inside, revealed.get(start - 1), revealed.get(stop))
        results[scope] = inside
    return results


def verify_packet(header, scope, packet):
    header.bind(scope)
    if not isinstance(packet, dict):
        raise ProofError("Invalid proof packet")
    if packet.get("kind") == "full" and set(packet) == {"kind", "rows"}:
        rows = rows_from(packet["rows"])
        if len(rows) != header.size:
            raise ProofError("Full snapshot has the wrong size")
        check_interval(header, 0, rows, [])
        return tuple(fact for fact in rows if scope.contains(fact))
    if packet.get("kind") != "range" or set(packet) != {
        "kind",
        "start",
        "count",
        "rows",
        "frontier",
    }:
        raise ProofError("Publication requires a complete interval or snapshot")
    start, stop = checked_span(header.size, packet["start"], packet["count"])
    left, right = max(0, start - 1), min(header.size, stop + 1)
    rows = rows_from(packet["rows"])
    if len(rows) != right - left:
        raise ProofError("Interval does not include its required boundaries")
    before = start - left
    inside = rows[before : before + stop - start]
    verify_boundaries(
        scope, inside, rows[0] if before else None, rows[-1] if stop < header.size else None
    )
    check_interval(header, left, rows, packet["frontier"])
    return inside


def verify_member(header, scope, packet):
    """Authenticate a leaf. This baseline deliberately makes no completeness claim."""
    header.bind(scope)
    if not isinstance(packet, dict) or packet.get("kind") != "member":
        raise ProofError("Invalid membership packet")
    if set(packet) != {"kind", "position", "row", "frontier"}:
        raise ProofError("Invalid membership representation")
    position = packet["position"]
    if type(position) is not int or not 0 <= position < header.size:
        raise ProofError("Invalid membership position")
    fact = Fact.from_document(packet["row"])
    if not scope.contains(fact):
        raise ProofError("The member is out of scope")
    check_interval(header, position, (fact,), packet["frontier"])
    return fact


def unique_amount(facts):
    amounts = {fact.amount for fact in facts}
    return next(iter(amounts)) if len(amounts) == 1 else None


def saved_scopes(row):
    if isinstance(row, dict) and set(row) == {"header", "scope", "packet"}:
        return (Scope.from_document(row["scope"]),)
    if isinstance(row, dict) and set(row) == {"header", "scopes", "packet"}:
        if isinstance(row["scopes"], list):
            return tuple(Scope.from_document(scope) for scope in row["scopes"])
    raise ProofError("Invalid cached receipt")


class CoverageCache:
    """Store validated evidence as packets, and rebuild coverage on restore."""

    def __init__(self):
        self._full = {}
        self._ranges = {}
        self._proofs = []

    def add(self, header, scope, packet):
        facts = verify_packet(header, scope, packet)
        if packet["kind"] == "full":
            self._full[header] = rows_from(packet["rows"])
        else:
            self._ranges.setdefault((header, scope.end), []).append((scope, facts))
        self._proofs.append(
            {"header": header.document(), "scope": scope.document(), "packet": packet}
        )
        return facts

    def add_many(self, header, scopes, packet):
        facts_by_scope = verify_many(header, scopes, packet)
        for scope, facts in facts_by_scope.items():
            self._ranges.setdefault((header, scope.end), []).append((scope, facts))
        self._proofs.append(
            {
                "header": header.document(),
                "scopes": [scope.document() for scope in facts_by_scope],
                "packet": packet,
            }
        )
        return facts_by_scope

    def missing(self, header, scope):
        header.bind(scope)
        if header in self._full:
            return ()
        remaining = []
        cursor = scope.low
        spans = sorted(
            (band.low, band.high)
            for band, _ in self._ranges.get((header, scope.end), ())
        )
        for low, high in spans:
            if high < cursor or low > scope.high:
                continue
            if low > cursor:
                remaining.append((cursor, low - 1))
            cursor = max(cursor, high + 1)
            if cursor > scope.high:
                break
        if cursor <= scope.high:
            remaining.append((cursor, scope.high))
        return tuple(
            Scope(scope.issuer, scope.accession, scope.end, low, high)
            for low, high in remaining
        )

    def read(self, header, scope):
        if self.missing(header, scope):
            return None
        if header in self._full:
            return tuple(fact for fact in self._full[header] if scope.contains(fact))
        return tuple(
            sorted(
                {
                    fact
                    for _, facts in self._ranges.get((header, scope.end), ())
                    for fact in facts
                    if scope.contains(fact)
                }
            )
        )

    def document(self):
        return {"version": 1, "proofs": self._proofs}

    @classmethod
    def restore(cls, document, trusted_headers):
        if (
            not isinstance(document, dict)
            or set(document) != {"version", "proofs"}
            or type(document["version"]) is not int
            or document["version"] != 1
            or not isinstance(document["proofs"], list)
        ):
            raise ProofError("Unsupported cached receipt format")
        cache = cls()
        for row in document["proofs"]:
            scopes = saved_scopes(row)
            header = Header.from_document(row["header"])
            trusted = trusted_headers.get((header.issuer, header.accession))
            if trusted != header:
                raise ProofError("Cached receipt does not match current authority")
            if "scopes" in row:
                cache.add_many(header, scopes, row["packet"])
            else:
                cache.add(header, scopes[0], row["packet"])
        return cache
