"""Build a receipt-bearing table index from original filing and investor HTML."""

import gzip
import json
import re
from dataclasses import dataclass
from decimal import Decimal
from hashlib import sha256
from urllib.parse import urlparse

from lxml import html

from build_data import DATA

SOURCE_DIR = DATA / "sec_html"
MANIFEST = SOURCE_DIR / "sources.json"
NUMBER = re.compile(r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d{1,3}(?: \d{3})+|\d+)(?:\.\d+)?")
DASH = frozenset(("-", "–", "—"))
LAYOUT = frozenset(("$", "%", "(", ")"))


def text(node):
    return " ".join(node.text_content().replace("\u2212", "-").split())


def digest(raw):
    return sha256(raw).hexdigest()


def number(token):
    token = token.strip().removeprefix("$").strip()
    if token in DASH:
        return Decimal(0)
    if token.startswith("("):
        token = "-" + token[1:].removesuffix(")").strip().removeprefix("$").strip()
    if NUMBER.fullmatch(token):
        return Decimal(token.replace(",", "").replace(" ", ""))
    return None


@dataclass(frozen=True)
class RawCell:
    start: int
    width: int
    offset: int
    line: int
    text: str


@dataclass(frozen=True)
class Entry:
    table: int
    row: int
    cell: int
    column: int
    line: int
    value: Decimal

    @property
    def handle(self):
        return f"{self.table}:{self.row}:{self.cell}"

    def wire(self):
        return {
            "handle": self.handle,
            "line": self.line,
            "column": self.column,
            "value": str(self.value),
        }


@dataclass(frozen=True)
class FinancialRow:
    table: int
    index: int
    label: str
    entries: tuple[Entry, ...]

    @property
    def handle(self):
        return f"{self.table}:{self.index}"

    @property
    def track(self):
        return tuple(c.column for c in self.entries)

    @property
    def values(self):
        return tuple(c.value for c in self.entries)

    def wire(self):
        return {
            "row": self.handle,
            "label": self.label,
            "values": [str(x) for x in self.values],
        }


@dataclass(frozen=True)
class FinancialTable:
    index: int
    context: str
    rows: tuple[FinancialRow, ...]
    years: tuple[tuple[int, tuple[RawCell, ...]], ...] = ()
    headings: tuple[str, ...] = ()
    headers: tuple[tuple[RawCell, ...], ...] = ()


def span(node, attr):
    value = node.get(attr, "1").strip()
    return max(1, min(1000, int(value))) if value.isdecimal() and len(value) <= 4 else 1


def logical_rows(node):
    pending = {}
    for row in node.xpath("./tr|./thead/tr|./tbody/tr|./tfoot/tr"):
        start = 0
        occupied = set(pending)
        fresh = {}
        cells = []
        for offset, cell in enumerate(row.xpath("./td|./th")):
            width = span(cell, "colspan")
            while any(i in occupied for i in range(start, start + width)):
                start += 1
            depth = span(cell, "rowspan") - 1
            if depth:
                fresh.update((i, depth) for i in range(start, start + width))
            cells.append(
                RawCell(start, width, offset, cell.sourceline or 0, text(cell))
            )
            start += width
        pending = {i: depth - 1 for i, depth in pending.items() if depth > 1} | fresh
        yield cells


def financial_row(tid, rid, cells):
    label = max(
        (
            cell.text
            for cell in cells
            if re.search(r"[A-Za-z]{2}", cell.text) and len(cell.text) <= 220
        ),
        key=len,
        default="",
    )
    if not label or label.upper() == "N/M":
        return None
    entries = []
    for i, cell in enumerate(cells):
        value = number(cell.text)
        if value is None:
            continue
        prior = cells[i - 1].text if i else ""
        after = cells[i + 1].text if i + 1 < len(cells) else ""
        if after == ")" or prior == "(":
            value = -abs(value)
        if after == "%":
            continue
        entries.append(Entry(tid, rid, cell.offset, cell.start, cell.line, value))
    if len(entries) < 2:
        return None
    return FinancialRow(tid, rid, label, tuple(entries))


class Exhibit:
    def __init__(self, raw, include_text=False, include_table_context=False):
        self.source = digest(raw)
        parser = html.HTMLParser(encoding="utf-8", recover=True, no_network=True)
        tree = html.fromstring(raw, parser=parser)
        self.title = " ".join(tree.xpath("string(//title)").split())
        self.body = (
            " ".join(
                " ".join(
                    tree.xpath("//text()[not(ancestor::script or ancestor::style)]")
                ).split()
            )
            if include_text
            else ""
        )
        self.table_count = 0
        self.tables = {}
        self.rows = {}
        self.entries = {}
        for tid, node in enumerate(tree.xpath("//table")):
            self.table_count += 1
            cells = list(logical_rows(node))
            rows = tuple(
                row
                for i, values in enumerate(cells)
                if (row := financial_row(tid, i, values)) is not None
            )
            if not rows:
                continue
            header = " | ".join(
                " ".join(
                    cell.text for cell in line if cell.text and cell.text not in LAYOUT
                )
                for line in cells[: rows[0].index + 1]
            )
            years = []
            for rid, line in enumerate(cells[: rows[0].index + 1]):
                marked = tuple(
                    cell for cell in line if re.fullmatch(r"(?:19|20)\d{2}", cell.text)
                )
                if len(marked) > 1:
                    years.append((rid, marked))
            headings = ()
            if include_table_context:
                parent = node.getparent()
                if parent is not None:
                    headings = tuple(
                        " ".join(" ".join(item.itertext()).split())[:240]
                        for item in reversed(
                            parent.xpath("preceding-sibling::*[position() <= 4]")
                        )
                    )
            self.tables[tid] = FinancialTable(
                tid,
                header[:650],
                rows,
                tuple(years),
                headings,
                tuple(tuple(line) for line in cells[: rows[0].index + 1])
                if include_table_context
                else (),
            )
            for row in rows:
                self.rows[row.handle] = row
                for entry in row.entries:
                    self.entries[entry.handle] = entry

    def receipt(self, entry):
        if self.entries.get(entry.handle) != entry:
            raise ValueError("Cell is not part of this document")
        body = {"source": self.source, **entry.wire()}
        return body | {"digest": digest(json.dumps(body, sort_keys=True).encode())}

    def verify(self, receipt):
        if not isinstance(receipt, dict):
            return False
        entry = (
            self.entries.get(receipt.get("handle", ""))
            if isinstance(receipt.get("handle"), str)
            else None
        )
        return entry is not None and receipt == self.receipt(entry)

    def quote(self, start, end):
        if not 0 <= start < end <= len(self.body):
            raise ValueError("Quote coordinates are outside the source document")
        return {
            "source": self.source,
            "start": start,
            "end": end,
            "text": self.body[start:end],
        }

    def verify_quote(self, receipt):
        if not isinstance(receipt, dict):
            return False
        start, end = receipt.get("start"), receipt.get("end")
        return (
            type(start) is int
            and type(end) is int
            and 0 <= start < end <= len(self.body)
            and receipt == self.quote(start, end)
        )

    def heading_receipt(self, table):
        return {
            "source": self.source,
            "table": table,
            "headings": list(self.tables[table].headings),
        }

    def header_receipt(self, table, index, cell):
        header = self.tables[table].headers[index][cell]
        return {
            "source": self.source,
            "table": table,
            "row": index,
            "cell": cell,
            "column": header.start,
            "span": header.width,
            "line": header.line,
            "text": header.text,
        }


def load_exhibits():
    specs = json.loads(MANIFEST.read_text())
    documents = {}
    for spec in specs:
        url = urlparse(spec["url"])
        filename = spec["file"]
        if (
            url.scheme != "https"
            or not url.hostname
            or "/" in filename
            or not filename.endswith(".htm.gz")
        ):
            raise ValueError("Invalid frozen exhibit source")
        data = gzip.decompress((SOURCE_DIR / filename).read_bytes())
        if digest(data) != spec["sha256"]:
            raise ValueError(f"Changed exhibit {filename}")
        key = spec["id"]
        if key in documents:
            raise ValueError("Duplicate exhibit identifier")
        documents[key] = (spec, Exhibit(data))
    return documents
