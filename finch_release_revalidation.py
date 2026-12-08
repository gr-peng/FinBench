"""Receipt-bound spreadsheet change propagation for distinct workbook generations."""

from collections import Counter
from dataclasses import dataclass
import datetime as dt
from hashlib import sha256
import hmac
import json
import math
from zipfile import ZipFile

from openpyxl import load_workbook
from openpyxl.utils.cell import coordinate_from_string

import finch_cell_formula as formula


def encoding(value):
    return json.dumps(value, separators=(",", ":"), sort_keys=True, allow_nan=False).encode()


def commitment(value):
    return sha256(encoding(value)).hexdigest()


def sign(key, body):
    return hmac.digest(key, encoding(body), "sha256").hex()


def verify(key, envelope, *prefix):
    body, tag = envelope
    if body[:len(prefix)] != prefix or not hmac.compare_digest(tag, sign(key, body)):
        raise ValueError("Evidence receipt does not match this workbook generation or operation")
    return body[len(prefix):]


@dataclass(frozen=True)
class Atom:
    kind: str
    content: object


BLANK = Atom("blank", None)


def safe_atom(cell):
    value = cell.value
    if type(value) in (str, int, float, bool, type(None)):
        return Atom(cell.data_type, value)
    if isinstance(value, (dt.date, dt.time)):
        return Atom("opaque", value.isoformat())
    if cell.data_type == "f" and hasattr(value, "__dict__"):
        return Atom("opaque_formula", vars(value))
    return Atom("opaque", str(value))


def read_workbook(path, maximum):
    with ZipFile(path) as archive:
        if sum(item.file_size for item in archive.infolist()) > 120_000_000:
            raise ValueError("Workbook expansion exceeds the registered reader limit")
    raw_book = load_workbook(path, read_only=False, data_only=False, keep_links=False)
    try:
        raw = {(sheet.title.casefold(), cell.coordinate): safe_atom(cell)
               for sheet in raw_book.worksheets for cell in sheet._cells.values() if cell.value is not None}
    finally:
        raw_book.close()
    if len(raw) > maximum:
        raise ValueError("Workbook cell count exceeds the registered reader limit")
    values_book = load_workbook(path, read_only=False, data_only=True, keep_links=False)
    try:
        values = {(sheet.title.casefold(), cell.coordinate): safe_atom(cell)
                  for sheet in values_book.worksheets for cell in sheet._cells.values() if cell.value is not None}
    finally:
        values_book.close()
    target = sorted(address for address, a in raw.items()
                    if a.kind in ("f", "opaque_formula") and address in values and values[address].kind in ("n", "s", "b"))
    return raw, values, target


def bucket(address, channel):
    sheet, coord = address
    if channel == "sheet":
        return (sheet,)
    if channel == "row16":
        return sheet, (coordinate_from_string(coord)[1] - 1) // 16
    if channel == "cell":
        return address
    raise ValueError("Unknown evidence manifest channel")


class Provider:
    """Simulator authority for a published scope transition and individually charged calls."""

    def __init__(self, key, case, old_raw, old_id, new_id, raw, settled):
        self._key, self.case = key, case
        self.old_id, self.new_id = old_id, new_id
        self._raw, self._settled = raw, settled
        self._changed = {a for a in old_raw.keys() | raw.keys()
                         if old_raw.get(a, BLANK) != raw.get(a, BLANK)}
        self.calls = Counter()

    def manifest(self, channel):
        scopes = tuple(sorted({bucket(address, channel) for address in self._changed}))
        self.calls.update(manifests=1, scopes=len(scopes))
        body = ("change", self.case, self.old_id, self.new_id, channel, scopes)
        return body, sign(self._key, body)

    def read(self, address, kind):
        if kind == "raw":
            atom = self._raw.get(address, BLANK)
        elif kind == "settled":
            atom = self._settled.get(address, BLANK)
        else:
            raise ValueError("Unregistered evidence tool")
        self.calls[kind] += 1
        body = (kind, self.case, self.new_id, address, atom.kind, atom.content)
        return body, sign(self._key, body)


@dataclass(frozen=True)
class Node:
    raw: Atom
    value: object
    used: tuple
    certified: bool
    exact_type: str | None = None


def agrees(left, right):
    if type(left) in (int, float) and type(right) in (int, float):
        return math.isclose(left, right, abs_tol=1e-9, rel_tol=1e-10)
    return type(left) is type(right) and left == right


class Session:
    """Rebuild on demand using authenticated raw cells and evaluated dependency proofs."""

    def __init__(self, provider, key, case, old_id, new_id, maximum, *, channel=None, old=None):
        self.provider, self.key, self.case = provider, key, case
        self.version, self.maximum = new_id, maximum
        if old and (old.version != old_id or old.case != case):
            raise ValueError("Cached evidence was bound to a different source generation")
        self.old = old
        self.channel, self.calls = channel, Counter()
        self.nodes, self.atoms, self.visiting = {}, {}, set()
        self.rejected = set()
        if channel is None:
            self.scopes = frozenset()
        else:
            scopes, = verify(key, provider.manifest(channel), "change", case, old_id, new_id, channel)
            self.scopes = frozenset(scopes)

    def dirty(self, address):
        return self.channel is None or bucket(address, self.channel) in self.scopes

    def read(self, address, kind):
        value = verify(self.key, self.provider.read(address, kind), kind, self.case, self.version, address)
        return Atom(*value)

    def raw(self, address):
        if address not in self.atoms:
            if self.old and address in self.old.atoms and not self.dirty(address):
                self.atoms[address] = self.old.atoms[address]
            else:
                self.atoms[address] = self.read(address, "raw")
        return self.atoms[address]

    def from_authority(self, address, raw=BLANK):
        atom = self.read(address, "settled")
        return Node(raw, atom.content, (), False, atom.kind)

    def result(self, address):
        address = address[0].casefold(), address[1]
        if address not in self.nodes:
            if address in self.visiting:
                raise formula.Unsupported("Circular formula dependency")
            self.visiting.add(address)
            try:
                self.nodes[address] = self.rebuild(address)
            finally:
                self.visiting.remove(address)
        return self.nodes[address]

    def rebuild(self, address):
        raw = self.raw(address)
        previous = self.old.nodes.get(address) if self.old else None
        if previous and previous.raw == raw and address in self.old.rejected:
            return self.from_authority(address, raw)
        if previous and previous.certified and previous.raw == raw:
            if all(self.result(dependency).value == prior_value and
                   type(self.nodes[dependency].value) is type(prior_value)
                   for dependency, prior_value in previous.used):
                if all(self.nodes[key].certified for key, _ in previous.used):
                    self.calls["reused"] += 1
                    return previous
        if raw.kind in ("n", "s", "b", "blank", "inlineStr"):
            return Node(raw, raw.content, (), True)
        if raw.kind != "f":
            return self.from_authority(address, raw)
        used = {}

        def get(dep):
            key = dep[0].casefold(), dep[1]
            node = self.result(key)
            if node.exact_type in ("e", "opaque"):
                raise formula.Unsupported("Unsupported dependent cell value")
            used[key] = node.value
            return node.value

        try:
            value = formula.scalar(formula.parse(raw.content), address[0], get, self.maximum)
        except (formula.Unsupported, RecursionError):
            self.calls["unsupported"] += 1
            return self.from_authority(address, raw)
        self.calls["computed"] += 1
        return Node(raw, value, tuple(used.items()), all(self.nodes[a].certified for a in used))


def dynamic_proof(session, address):
    stack, known = [address], set()
    while stack:
        key = stack.pop()
        if key in known:
            continue
        cell = session.nodes.get(key)
        if cell is None or not cell.certified:
            return None
        known.add(key)
        stack.extend(child for child, _ in cell.used)
    return frozenset(known)


def static_proof(session, address):
    stack, known = [address], set()
    while stack:
        key = stack.pop()
        if key in known:
            continue
        known.add(key)
        raw = session.raw(key)
        if raw.kind == "f":
            try:
                stack.extend((sheet.casefold(), coord) for sheet, coord in
                             formula.footprint(formula.parse(raw.content), key[0], session.maximum))
            except formula.Unsupported:
                return None
        elif raw.kind not in ("blank", "n", "s", "b", "inlineStr"):
            return None
    return frozenset(known)


class Recertify:
    """Check one manifest against old graph nodes once across the requested portfolio."""

    def __init__(self, old, current, static_edges=None):
        self.old, self.current, self.static_edges = old, current, static_edges
        self.memo = {}

    def edges(self, address):
        if self.static_edges is None:
            node = self.old.nodes.get(address)
            return tuple(key for key, _ in node.used) if node and node.certified else None
        if address not in self.static_edges:
            raw = self.old.raw(address)
            if raw.kind == "f":
                try:
                    self.static_edges[address] = tuple((sheet.casefold(), coord) for sheet, coord in
                                                       formula.footprint(formula.parse(raw.content), address[0],
                                                                         self.old.maximum))
                except formula.Unsupported:
                    self.static_edges[address] = None
            else:
                self.static_edges[address] = () if raw.kind in ("blank", "n", "s", "b", "inlineStr") else None
        return self.static_edges[address]

    def valid(self, address):
        if address in self.memo:
            return self.memo[address]
        stack = [(address, None)]
        active = set()
        while stack:
            key, children = stack.pop()
            if children is not None:
                self.memo[key] = all(self.memo.get(child, False) for child in children)
                active.remove(key)
            elif key in self.memo:
                continue
            elif self.current.dirty(key) or key in self.old.rejected:
                self.memo[key] = False
            else:
                deps = self.edges(key)
                if deps is None or key in active:
                    self.memo[key] = False
                elif not deps:
                    self.memo[key] = True
                else:
                    active.add(key)
                    stack.append((key, deps))
                    stack.extend((child, None) for child in deps)
        return self.memo[address]
