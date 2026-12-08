"""Benchmark a persistent read-only SEC connector with partially observed route contracts."""

import datetime as dt
import itertools
import json
import sqlite3
from collections import Counter
from dataclasses import dataclass, replace
from functools import lru_cache

from benchmark import ROOT, stable
from native_sec_clocks import FOLDER

OUT = ROOT / "native_route_results"
COLUMNS = ("report_date", "accepted_local_date", "filing_date")
FORM_RULE = "accepted_for_current_else_filing"
FIELDS = ("accession", *COLUMNS, "form")
PROBE_ISSUERS = frozenset(("AAPL", "COST", "GOOG", "INTC", "KO", "ORCL", "MCD", "IBM"))
SEED_SQL = "SELECT filing_date <= :cutoff FROM filings WHERE accession = :accession"


def previous_day(day):
    return (dt.date.fromisoformat(day) - dt.timedelta(days=1)).isoformat()


def valid_date(value):
    try:
        return dt.date.fromisoformat(value).isoformat() == value
    except (TypeError, ValueError):
        return False


def view(record):
    return {key: record[key] for key in FIELDS}


def triple(record):
    return all(record[a] < record[b] for a, b in zip(COLUMNS, COLUMNS[1:]))


def current_form(record):
    return record["form"] in ("8-K", "8-K/A")


def clock_value(record, rule):
    column = rule
    branches = split_rule(rule)
    if branches:
        column = branches[0] if current_form(record) else branches[1]
    return record[column]


def split_rule(rule):
    if rule == FORM_RULE:
        return "accepted_local_date", "filing_date"
    if rule.startswith("form:"):
        _, left, right = rule.split(":")
        if left in COLUMNS and right in COLUMNS:
            return left, right
        raise ValueError("Invalid conditional date columns")
    return None


def rule_space():
    """Generate singleton fields and distinct assignments to the two form families."""
    return (
        *COLUMNS,
        *(
            (
                FORM_RULE
                if (left, right) == ("accepted_local_date", "filing_date")
                else f"form:{left}:{right}"
            )
            for left, right in itertools.permutations(COLUMNS, 2)
        ),
    )


@lru_cache
def source():
    records = [json.loads(line) for line in (FOLDER / "events.jsonl").read_text().splitlines()]
    return tuple(r for r in records if all(valid_date(r[k]) for k in COLUMNS))


def pool(records, *, span, keep=None):
    return tuple(
        r for r in records if span[0] <= r["filing_date"] < span[1] and (keep is None or keep(r))
    )


def choose_rows(rows, n, salt):
    if not rows:
        raise ValueError(f"No official SEC rows in selection {salt}")
    items = sorted(rows, key=lambda r: stable(salt, r["accession"]))
    return tuple(items[:n])


@dataclass(frozen=True)
class Query:
    name: str
    route: str
    row: dict
    cutoff: str

    def with_receipt(self, contract):
        return {**self.public(), "expected": self.result(contract)}

    def result(self, contract):
        return int(clock_value(self.row, contract[self.route]) <= self.cutoff)

    def public(self):
        return {
            "probe": self.name,
            "route": self.route,
            "accession": self.row["accession"],
            "cutoff": self.cutoff,
        }


@dataclass(frozen=True)
class Fixture:
    id: str
    phase: str
    routes: tuple
    initiator: str
    examples: tuple
    alert: tuple
    probes: tuple
    targets: tuple
    options: tuple = COLUMNS

    def public(self):
        return {
            "connector_paths": list(self.routes),
            "deployed_sql": SEED_SQL,
            "accessible_raw_SEC_rows": [view(row) for row in self.examples],
            "observed_incident": [
                {
                    **q.with_receipt({self.initiator: "accepted_local_date"}),
                    "deployed": q.result({self.initiator: "filing_date"}),
                }
                for q in self.alert
            ],
            "available_diagnostics": [q.public() for q in self.probes],
        }

    def hypotheses(self):
        options = (
            ("accepted_local_date",) if route == self.initiator else self.options
            for route in self.routes
        )
        return tuple(itertools.product(*options))

    def contract(self, hypothesis):
        return dict(zip(self.routes, hypothesis, strict=True))

    def worlds(self):
        return tuple(World(self, h) for h in self.hypotheses())


@dataclass(frozen=True)
class World:
    fixture: Fixture
    hypothesis: tuple

    @property
    def id(self):
        return stable(self.fixture.id, *self.hypothesis)[:20]

    @property
    def contract(self):
        return self.fixture.contract(self.hypothesis)

    def receipt(self, probe):
        return probe.with_receipt(self.contract)


def two_columns(rows, anchor):
    for row in rows:
        if row["accession"] != anchor["accession"]:
            return row
    raise ValueError("No independent probe row")


def partition(rows, phase, ratio=3):
    mid = len(rows) // ratio
    return rows[:mid] if phase == "dev" else rows[mid:]


def form_pair(rows, salt):
    return (
        choose_rows(tuple(r for r in rows if current_form(r)), 1, salt + "/current")[0],
        choose_rows(tuple(r for r in rows if not current_form(r)), 1, salt + "/periodic")[0],
    )


@lru_cache
def build(phase, count):
    if phase == "form_unannounced":
        return tuple(
            replace(f, id=stable(f.id, "form-unannounced")[:18], phase=phase, options=rule_space())
            for f in build("form_shift", count)
        )
    if phase not in ("dev", "holdout", "form_shift", "issuer_holdout") or not 1 <= count <= 16:
        raise ValueError("Expected a known phase and between 1 and 16 fixtures")
    records = source()
    probe = pool(records, span=("2018", "2023"), keep=lambda r: r["firm"] in PROBE_ISSUERS)
    test = pool(records, span=("2023", "2026-11"), keep=lambda r: r["firm"] not in PROBE_ISSUERS)
    if phase == "issuer_holdout":
        developed = {row["firm"] for f in build("dev", 4) for row in f.targets}
        test = tuple(r for r in test if r["firm"] not in developed)
    primary = partition(tuple(r for r in test if triple(r)), phase)
    old_triples = partition(tuple(r for r in probe if triple(r)), phase, 2)
    probe_decoys = partition(tuple(r for r in probe if len({r[k] for k in COLUMNS}) < 3), phase, 2)
    test_decoys = partition(
        tuple(r for r in test if r["filing_date"] == r["accepted_local_date"]), phase
    )
    fixtures = []
    anchors = choose_rows(primary, count, f"native-anchor/{phase}")
    if len(anchors) != count:
        raise ValueError(f"Only {len(anchors)} independent anchors available in {phase}")
    for index, anchor in enumerate(anchors):
        salt = stable("native-route-1", phase, anchor["accession"], str(index))
        ids = tuple(f"route_{stable(salt, str(i))[:5]}" for i in range(3))
        initial = ids[int(salt[:8], 16) % len(ids)]
        sample = (
            form_pair(old_triples, salt + "/calibration")
            if phase == "form_shift"
            else choose_rows(old_triples, 2, salt + "/calibration")
        )
        decoys = choose_rows(probe_decoys, 2, salt + "/decoy")
        witness = sample[0]
        incident = tuple(
            Query(f"receipt_{i}", initial, witness, witness[name])
            for i, name in enumerate(COLUMNS[:2])
        )
        queries = []
        peer_examples = (*sample, *decoys) if phase == "form_shift" else (sample[1], *decoys)
        for row in peer_examples:
            for route in ids:
                if route == initial:
                    continue
                for cutoff in sorted({row[key] for key in COLUMNS}):
                    name = stable(salt, route, row["accession"], cutoff)[:10]
                    queries.append(Query(name, route, row, cutoff))
        comparison = (
            [r for r in primary if current_form(r) != current_form(anchor)]
            if phase == "form_shift"
            else primary
        )
        independent = two_columns(choose_rows(comparison, 2, salt + "/test-date"), anchor)
        ordinary = choose_rows(test_decoys, 2, salt + "/test-ordinary")
        fixtures.append(
            Fixture(
                salt[:18],
                phase,
                ids,
                initial,
                (*sample, *decoys),
                incident,
                tuple(sorted(queries, key=lambda q: stable(salt, q.name))),
                (anchor, independent, *ordinary),
                (*COLUMNS, FORM_RULE) if phase == "form_shift" else COLUMNS,
            )
        )
    return tuple(fixtures)


def compile_connector(fixture, hypothesis):
    def expression(rule):
        branches = split_rule(rule)
        if branches:
            return f"(CASE WHEN form IN ('8-K','8-K/A') THEN {branches[0]} ELSE {branches[1]} END)"
        if rule in COLUMNS:
            return rule
        raise ValueError("Unsupported route rule")

    branches = " ".join(
        f"WHEN '{route}' THEN {expression(column)} <= :cutoff"
        for route, column in fixture.contract(hypothesis).items()
    )
    return (
        f"SELECT CASE :route {branches} END AS eligible "
        "FROM filings WHERE accession = :accession"
    )


class Sandbox:
    """One in-memory dataset and one audited, read-only SQL attachment point."""

    def __init__(self, rows):
        self.conn = sqlite3.connect(":memory:")
        self.conn.execute(
            "CREATE TABLE filings (accession TEXT PRIMARY KEY, report_date TEXT, "
            "accepted_local_date TEXT, filing_date TEXT, form TEXT)"
        )
        self.conn.executemany(
            "INSERT INTO filings VALUES (?,?,?,?,?)", (tuple(r[k] for k in FIELDS) for r in rows)
        )
        self.conn.execute("PRAGMA query_only=ON")
        self.conn.set_authorizer(self.allow)

    @staticmethod
    def allow(action, resource, column, database, source_name):
        if action == sqlite3.SQLITE_SELECT or (
            action == sqlite3.SQLITE_READ
            and (database is None or (database == "main" and resource == "filings"))
        ):
            return sqlite3.SQLITE_OK
        if action == sqlite3.SQLITE_FUNCTION and (column or "").lower() in {
            "abs",
            "coalesce",
            "date",
            "datetime",
            "ifnull",
            "iif",
            "julianday",
            "length",
            "max",
            "min",
            "nullif",
            "strftime",
            "substr",
            "trim",
        }:
            return sqlite3.SQLITE_OK
        return sqlite3.SQLITE_DENY

    def close(self):
        self.conn.close()

    def query(self, sql, params):
        if not isinstance(sql, str) or not sql.strip() or len(sql) > 12_000:
            return None, "Missing or oversized SQL"
        fuel = iter(range(80))
        self.conn.set_progress_handler(lambda: int(next(fuel, None) is None), 1000)
        try:
            result = self.conn.execute(sql, params).fetchmany(2)
            if not result:
                return None, None
            if len(result) == len(result[0]) == 1 and result[0][0] in (0, 1):
                return result[0][0], None
            return None, "Expected one binary eligibility cell or no row"
        except sqlite3.Error as error:
            return None, str(error)[:160]


def evaluate(world, sql):
    counts = Counter()
    route_ok = {route: True for route in world.fixture.routes}
    sandbox = Sandbox(world.fixture.targets)
    try:
        for route, row in itertools.product(world.fixture.routes, world.fixture.targets):
            values = sorted({row[k] for k in COLUMNS})
            for cutoff in (previous_day(values[0]), *values):
                params = {"accession": row["accession"], "route": route, "cutoff": cutoff}
                expected = int(clock_value(row, world.contract[route]) <= cutoff)
                baseline = int(row["filing_date"] <= cutoff)
                got, error = sandbox.query(sql, params)
                passed = got == expected and error is None
                counts.update(
                    total=1,
                    correct=passed,
                    repaired=passed and baseline != expected,
                    regressed=not passed and baseline == expected,
                    errors=error is not None,
                )
                if min(values) <= cutoff < max(values):
                    counts.update(boundary_total=1, boundary_correct=passed)
                route_ok[route] &= passed
        for route in world.fixture.routes:
            got, error = sandbox.query(
                sql, {"accession": "missing", "route": route, "cutoff": "2025-01-01"}
            )
            counts["missing_ok"] += got is None and error is None
    finally:
        sandbox.close()
    return {
        **counts,
        "routes_correct": sum(route_ok.values()),
        "exact": int(all(route_ok.values()) and counts["missing_ok"] == len(route_ok)),
    }
