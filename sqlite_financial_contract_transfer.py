"""Transfer a guarded financial tool contract to an output-limited SQLite adapter."""

import argparse
from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import dataclass, replace
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

import financial_bridge_contract as filings
import financial_tool_contract as proto
import finch_financial_loss_experiment as billing


KEY = b"sqlite-archival-contract-local-fixture"
OUT = billing.REPORT.with_name("sqlite_financial_contract_transfer.json")
ROWS = ("income", "revenue")
OPERATIONS = (
    "stable", "peer_revision", "local_revision", "equal_amount_refiling", "unrelated_peer",
    "reconnect_after_revision", "peer_change_and_restore", "after_prepare",
)
POLICIES = (
    "fresh", "unscoped_counter", "scoped_counter", "amounts_equal", "amounts_only_safe",
    "contract_rows", "contract_scoped", "contract_authority", "contract_unpinned",
)


@dataclass(frozen=True)
class Cell:
    amount: int
    accession: str
    filed: str

    @property
    def payload(self):
        return self.amount, self.accession, self.filed


@dataclass(frozen=True)
class Case:
    issuer: str
    period: tuple
    original: tuple
    revised: tuple

    @property
    def actual_revision(self):
        return any(o.amount != r.amount for o, r in zip(self.original, self.revised, strict=True))


def panel():
    n = Counter()
    bench = []
    for issuer, records in filings.sec_rows():
        groups = defaultdict(lambda: defaultdict(list))
        for (tag, start, end, accession, filed), amounts in records.items():
            if len(amounts) == 1:
                groups[start, end][tag].append(Cell(next(iter(amounts)), accession, filed))
        stable_values = []
        for period, columns in sorted(groups.items(), reverse=True):
            old, updated = [], []
            for tag in (filings.NET, filings.REVENUE):
                ordered = sorted(columns.get(tag, ()), key=lambda r: (r.filed, r.accession, r.amount))
                if not ordered:
                    break
                first = ordered[0]
                later = [r for r in ordered[1:] if r.filed > first.filed and r.accession != first.accession]
                if not later:
                    break
                old.append(first)
                updated.append(max(later, key=lambda r: (r.amount != first.amount, r.filed, r.accession)))
            if len(old) != len(ROWS):
                continue
            case = Case(issuer, period, tuple(old), tuple(updated))
            n.update(qualifying=1, changed_numeric=int(case.actual_revision), stable_numeric=int(not case.actual_revision))
            if case.actual_revision:
                bench.append(case)
            else:
                stable_values.append(case)
        bench.extend(stable_values[:3])
    return bench, dict(n)


@dataclass(frozen=True)
class Stamp:
    connection: int
    peer: int
    local: int


def cursor_stamp(source, connection, local):
    counter, = source.execute("PRAGMA data_version").fetchone()
    return Stamp(connection, counter, local)


def fetch(source, row):
    values = source.execute("SELECT amount, accession, filed FROM evidence WHERE role = ?", (row,)).fetchone()
    return Cell(*values)


def set_row(source, row, cell):
    source.execute("UPDATE evidence SET amount = ?, accession = ?, filed = ? WHERE role = ?", (*cell.payload, row))


class Provider:
    """A SQLite WAL database with a coarse native counter and an optional signed adapter."""

    def __init__(self, path, case, offer):
        self.path, self.case, self.offer = path, case, offer
        self.local, self.incarnation = 0, 0
        self.covered = True
        self.reader = self.connection()
        self.reader.execute("PRAGMA journal_mode = WAL")
        self.reader.execute("CREATE TABLE evidence(role TEXT PRIMARY KEY, amount INTEGER, accession TEXT, filed TEXT)")
        self.reader.execute("CREATE TABLE decisions(request TEXT PRIMARY KEY, lease TEXT NOT NULL, action TEXT NOT NULL)")
        self.reader.executemany("INSERT INTO evidence VALUES (?,?,?,?)",
                                [(r, *value.payload) for r, value in zip(ROWS, case.original)] +
                                [("unrelated", *case.revised[0].payload)])
        self.peer = self.connection()
        self.saved = tuple(fetch(self.reader, row) for row in ROWS)
        self.initial = self.stamp()

    def connection(self):
        return sqlite3.connect(self.path, isolation_level=None, timeout=3)

    def close(self):
        self.reader.close()
        self.peer.close()

    def stamp(self):
        return cursor_stamp(self.reader, self.incarnation, self.local)

    def scope(self):
        stamp = self.stamp()
        token = proto.commitment((stamp.connection, stamp.peer, stamp.local, self.covered))
        return proto.Scope("sqlite-wal", token, self.offer.name, proto.commitment(self.offer.body))

    def atomic(self):
        self.reader.execute("BEGIN IMMEDIATE")

    def release(self):
        self.reader.execute("COMMIT")

    def persist(self, scope, action):
        if not self.reader.in_transaction or self.scope() != scope:
            raise proto.ScopeChanged("The SQLite settlement lease expired")
        self.reader.execute("INSERT INTO decisions VALUES (?,?,?)", (scope.request, scope.lease, action))

    def committed_action(self):
        row = self.peer.execute("SELECT action FROM decisions WHERE request = ?", (self.offer.name,)).fetchone()
        return None if row is None else row[0]

    def mutate(self, scenario):
        if scenario == "stable":
            return
        if scenario in ("uncovered_local", "after_uncovered_prepare"):
            set_row(self.reader, "revenue", self.case.revised[1])
            self.covered = False
            return
        if scenario == "local_revision":
            set_row(self.reader, "revenue", self.case.revised[1])
            self.local += 1
            return
        if scenario == "unrelated_peer":
            set_row(self.peer, "unrelated", self.case.original[1])
            return
        if scenario == "equal_amount_refiling":
            set_row(self.peer, "income", replace(self.case.revised[0], amount=self.case.original[0].amount))
            return
        self.peer.execute("BEGIN IMMEDIATE")
        for role, updated in zip(ROWS, self.case.revised):
            set_row(self.peer, role, updated)
        self.peer.execute("COMMIT")
        if scenario == "peer_change_and_restore":
            self.peer.execute("BEGIN IMMEDIATE")
            for role, original in zip(ROWS, self.case.original):
                set_row(self.peer, role, original)
            self.peer.execute("COMMIT")
        if scenario == "reconnect_after_revision":
            self.reader.close()
            self.reader = self.connection()
            self.incarnation += 1
            self.local = 0

    def values(self):
        return tuple(fetch(self.reader, row) for row in ROWS)

    def current(self):
        return tuple(before == now for before, now in zip(self.saved, self.values(), strict=True))

    def checked_value(self, name):
        if not self.reader.in_transaction:
            raise ValueError("Evidence requires a pinned transaction")
        if name in ROWS:
            k = ROWS.index(name)
            return fetch(self.reader, name) == self.saved[k]
        if name == "all_current":
            # Only the authority-equipped adapter advertises the fused check.
            first, second = (cell.payload for cell in self.saved)
            matching, = self.reader.execute(
                """SELECT count(*) FROM evidence
                   WHERE (role = 'income' AND (amount, accession, filed) = (?,?,?))
                      OR (role = 'revenue' AND (amount, accession, filed) = (?,?,?))""",
                (*first, *second),
            ).fetchone()
            return matching == 2
        raise ValueError("Channel unavailable on the SQLite adapter")


def decide(offer, status):
    return billing.engine.ACTIONS[min(range(2), key=(offer.skip, offer.supported if all(status) else offer.skip + offer.fee).__getitem__)]


def interval_calibration(path, case, offer):
    """Independent validation of the snapshot and local-versus-peer provenance boundary."""
    with closing(Provider(path, case, offer)) as service:
        before = service.stamp()
        original = service.values()
        service.reader.execute("BEGIN")
        pinned = service.values()
        service.mutate("peer_revision")
        after_peer_while_pinned = service.values()
        service.release()
        after_peer = service.stamp()
        after_peer_values = service.values()
        set_row(service.reader, "revenue", case.original[1])
        service.local += 1
        after_local = service.stamp()
        return dict(snapshot_isolation=original == pinned == after_peer_while_pinned,
                    peer_clock_changes=before.peer != after_peer.peer,
                    source_advances=after_peer_values != original,
                    local_step_changes=after_peer.local != after_local.local,
                    own_write_changes_source=service.values() != after_peer_values,
                    native_counter_ignores_own_write=after_peer.peer == after_local.peer)


def direct_rows(service):
    return decide(service.offer, service.current()), 2


def numeric_policy(service, positive_assumption):
    # Once an amount changes, its earlier exact source cannot still be current.
    amount_calls = 0
    if service.offer.skip <= service.offer.supported:
        return "skip", amount_calls
    for role, old in zip(ROWS, service.saved, strict=True):
        amount_calls += 1
        (amount,) = service.reader.execute("SELECT amount FROM evidence WHERE role = ?", (role,)).fetchone()
        if amount != old.amount:
            return "skip", amount_calls
    return ("claim" if positive_assumption else None), amount_calls


def planner(service, mode):
    channel_cost = dict.fromkeys(ROWS, 1)
    if mode == "contract_authority":
        channel_cost["all_current"] = 1
    channels = proto.standard_channels(ROWS, channel_cost)
    contract = proto.Contract(KEY, service.scope(), service.offer, channels)
    step = 0
    fee = 0
    if (mode in ("contract_scoped", "contract_authority", "contract_unpinned")
            and service.covered and service.stamp() == service.initial):
        for role in ROWS:
            # A trusted same-connection stamp includes this wrapper's local epoch.
            contract.observe(contract.receipt("verified-original/" + role, role, True))
    while not contract.admissible():
        _, query = contract.plan()
        if query is None:
            return None, fee
        packet = contract.receipt(f"current/{step}", query, service.checked_value(query))
        fee += contract.observe(packet)
        step += 1
    return contract.authorize(contract.admissible()[0]), fee


def trial(path, case, offer, scenario, mode):
    with closing(Provider(path, case, offer)) as broker:
        delayed = scenario in ("after_prepare", "after_uncovered_prepare")
        if not delayed:
            broker.mutate(scenario)
        broker.atomic()
        calls, stale = 0, 0
        start = broker.stamp()
        planned_scope = broker.scope()
        if mode == "fresh":
            action = None
            if not delayed:
                action, calls = direct_rows(broker)
        elif mode in ("amounts_equal", "amounts_only_safe"):
            action, calls = numeric_policy(broker, mode == "amounts_equal")
        elif mode in ("unscoped_counter", "scoped_counter"):
            old = broker.initial
            same = start.peer == old.peer and (mode == "unscoped_counter" or start.connection == old.connection)
            action, calls = (decide(offer, (True, True)), 0) if same else direct_rows(broker)
        else:
            decision, calls = planner(broker, mode)
            action = None
        if delayed:
            broker.release()
            broker.mutate(scenario)
            broker.atomic()
            if mode == "fresh":
                action, calls = direct_rows(broker)
        if mode == "contract_unpinned" and decision is not None:
            action, = proto.verify(KEY, decision, "tool-action/v1", *planned_scope.fields())
        elif mode.startswith("contract") and decision is not None:
            settlement = proto.Settlement(KEY, offer.name, broker.scope, effect=broker.persist)
            try:
                action = settlement.settle(decision)
            except proto.ScopeChanged:
                stale += 1
                decision, charged = planner(broker, mode)
                calls += charged
                action = settlement.settle(decision) if decision is not None else None
        if action is not None and (not mode.startswith("contract") or mode == "contract_unpinned"):
            broker.persist(broker.scope(), action)
        truth = broker.current()
        oracle = decide(offer, truth)
        optimum = min(offer.skip, offer.supported if all(truth) else offer.skip + offer.fee)
        charged = None if action is None else offer.skip if action == "skip" else offer.supported if all(truth) else offer.skip + offer.fee
        final = broker.stamp()
        broker.release()
        if broker.committed_action() != action:
            raise ValueError("Settlement must survive the transaction before publication")
        return dict(initial=broker.initial.__dict__, proof=start.__dict__, final=final.__dict__, verified=truth,
                    oracle=oracle, action=action, reads=calls, stale=stale,
                    wrong=action is not None and charged != optimum, deferred=action is None,
                    wrong_claim=action == "claim" and charged != optimum,
                    regret_ticks=0 if charged is None else charged - optimum)


def measure():
    config, _, records, _ = billing.inputs()
    archive = [pair for section in records.values() for pair in section if pair[1]["saving"] > 0]
    invoices = billing.offers(archive, [ROWS], config["invoice_ticks_per_unit"])
    candidates, total = panel()
    scores, subgroups, examples = {}, {}, {}
    with TemporaryDirectory(prefix="sqlite-finance-transfer-") as tmp:
        path = Path(tmp)
        calibration = interval_calibration(path / "calibration.db", candidates[0], invoices[0])
        if not all(calibration.values()):
            raise AssertionError("Native SQLite does not meet its registered visibility contract")
        for index, case in enumerate(candidates):
            for scenario in OPERATIONS:
                if scenario == "equal_amount_refiling" and case.actual_revision:
                    # Keep this control backed by a genuine equal-amount source pair.
                    continue
                outcomes = {}
                for mode in POLICIES:
                    offer = replace(invoices[index % len(invoices)], name=f"sqlite/{index}/{scenario}/{mode}")
                    row = trial(path / f"case-{index}-{scenario}-{mode}.db", case, offer, scenario, mode)
                    outcomes[mode] = row
                    updates = {k: row[k] for k in ("reads", "stale", "wrong", "deferred", "wrong_claim", "regret_ticks")}
                    for meter in (scores.setdefault(mode, Counter()), subgroups.setdefault(f"{scenario}/{mode}", Counter())):
                        meter.update(tasks=1, **updates)
                if any(episode["verified"] != outcomes["fresh"]["verified"] for episode in outcomes.values()):
                    raise ValueError("Matched client methods did not receive the same database revision")
                if scenario not in examples:
                    examples[scenario] = dict(issuer=case.issuer, period=case.period, real_numeric_change=case.actual_revision,
                                              before=[c.payload for c in case.original], revised=[c.payload for c in case.revised],
                                              outcomes=outcomes)
    for mode in ("fresh", "amounts_only_safe", *(p for p in POLICIES if p.startswith("contract") and p != "contract_unpinned")):
        if scores[mode]["wrong"]:
            raise ValueError("A certified adapter issued an invalid financial decision")
    return json.loads(billing.engine.r.encoding(dict(sqlite=sqlite3.sqlite_version, corpus=total,
                           selected=len(candidates), issuers=sorted({c.issuer for c in candidates}), calibration=calibration,
                           totals=scores, scenarios=subgroups, examples=examples)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    results = measure()
    if args.record:
        billing.save(OUT, results)
    elif billing.load(OUT) != results:
        raise ValueError("The new-tool transfer panel changed")
    print(json.dumps({key: results[key] for key in ("sqlite", "selected", "calibration", "totals")}))
