"""A financial action contract spanning a durable SQLite queue and worker."""

import sqlite3
from contextlib import closing, contextmanager
from dataclasses import dataclass
from secrets import token_hex

from financial_tool_contract import (
    ACTIONS,
    Contract,
    Scope,
    commitment,
    sign,
    standard_channels,
    verify,
)

POLICIES = ("queue_only", "enqueue_snapshot", "worker_snapshot", "worker_action_full", "worker_action")
RECEIPT = "sqlite-async-result/v1"
TOOL = "sqlite-async/v1"
STATUSES = {"queued", "stale_at_enqueue", "stale_at_commit", "action_changed", "evidence_incomplete",
            "committed", "superseded"}


class WorkerInterrupted(RuntimeError):
    """The worker failed before atomically recording an effect and its result."""


@dataclass(frozen=True)
class Attempt:
    identity: str
    ticket: tuple

    @property
    def digest(self):
        return commitment((self.identity, self.ticket))


class Provider:
    """The receipt authority, evidence writer and worker share a WAL file."""

    actions = ACTIONS

    def __init__(self, path, offer, key, policy, *, intent_dedup=True):
        if policy not in POLICIES:
            raise ValueError("Unknown provider contract")
        self.path, self.offer, self.key, self.policy = path, offer, key, policy
        self.intent_dedup = intent_dedup
        self.quote = commitment(offer.body)

    def initialize(self, original, unrelated, *, deployment=None):
        with closing(self.connect()) as db:
            db.execute("PRAGMA journal_mode = WAL")
            db.executescript("""
                CREATE TABLE contract (intent TEXT PRIMARY KEY, quote TEXT NOT NULL, deployment TEXT NOT NULL);
                CREATE TABLE evidence (
                    role TEXT PRIMARY KEY, expected TEXT NOT NULL,
                    observed TEXT NOT NULL, generation INTEGER NOT NULL
                );
                CREATE TABLE jobs (
                    attempt TEXT PRIMARY KEY, digest TEXT NOT NULL, snapshot TEXT NOT NULL,
                    action TEXT NOT NULL, status TEXT NOT NULL, winner TEXT, checks INTEGER NOT NULL
                );
                CREATE TABLE effects (
                    attempt TEXT PRIMARY KEY REFERENCES jobs(attempt), action TEXT NOT NULL
                );
            """)
            with self.write(db):
                db.execute("INSERT INTO contract VALUES (?,?,?)",
                           (self.offer.name, self.quote, deployment or token_hex(16)))
                targets = tuple(zip(self.offer.required, original, strict=True)) + (("unrelated", unrelated),)
                db.executemany("INSERT INTO evidence VALUES (?,?,?,0)",
                               [(role, commitment(cell), commitment(cell)) for role, cell in targets])

    def connect(self):
        db = sqlite3.connect(self.path, isolation_level=None, timeout=5)
        db.execute("PRAGMA foreign_keys = ON")
        return db

    @contextmanager
    def write(self, db):
        db.execute("BEGIN IMMEDIATE")
        try:
            yield
            db.execute("COMMIT")
        except BaseException:
            if db.in_transaction:
                db.execute("ROLLBACK")
            raise

    def assert_lineage(self, db):
        intent, quote, deployment = db.execute("SELECT intent, quote, deployment FROM contract").fetchone()
        if (intent, quote) != (self.offer.name, self.quote):
            raise ValueError("The offer no longer matches this job ledger")
        return deployment

    def publish(self, updates):
        with closing(self.connect()) as db, self.write(db):
            for role, cell in updates.items():
                changed = db.execute("""
                    UPDATE evidence SET observed = ?, generation = generation + 1 WHERE role = ?
                """, (commitment(cell), role))
                if changed.rowcount != 1:
                    raise ValueError("Unknown evidence role")

    def snapshot(self, db):
        generations = tuple(db.execute("SELECT generation FROM evidence WHERE role = ?", (role,)).fetchone()[0]
                            for role in self.offer.required)
        return commitment((self.offer.required, generations))

    def action_allowed(self, db, action, *, short_circuit):
        """Evaluate the quoted Boolean decision using only authoritative rows."""
        current_ok = self.offer.supported <= self.offer.skip if action == "claim" else self.offer.skip <= self.offer.supported
        stale_ok = self.offer.fee == 0 if action == "claim" else True
        if current_ok == stale_ok:
            return current_ok, 0
        checks, current = 0, True
        for role in self.offer.required:
            checks += 1
            matches = self.read_matches(db, role)
            current = current and matches
            if not current and short_circuit:
                break
        return (current_ok if current else stale_ok), checks

    def request(self, identity, deployment):
        return commitment((deployment, self.offer.name, identity))

    def prepare(self, identity):
        if not identity:
            raise ValueError("An attempt requires an identity")
        with closing(self.connect()) as db, self.write(db):
            deployment = self.assert_lineage(db)
            scope = Scope(TOOL, self.snapshot(db), self.request(identity, deployment), self.quote)
            return Attempt(identity, self.authorize(db, scope))

    def authorize(self, db, scope):
        current = all(self.read_matches(db, role) for role in self.offer.required)
        channels = standard_channels(self.offer.required, {"all_current": 1})
        contract = Contract(self.key, scope, self.offer, channels)
        contract.observe(contract.receipt("paired-source-state", "all_current", current))
        prefer = "claim" if current and self.offer.supported < self.offer.skip else "skip"
        return contract.authorize(prefer)

    @staticmethod
    def read_matches(db, role):
        return bool(db.execute("SELECT observed = expected FROM evidence WHERE role = ?", (role,)).fetchone()[0])

    def decode_authorization(self, ticket):
        snapshot, request, quote, action = verify(self.key, ticket, "tool-action/v1", TOOL)
        return snapshot, request, quote, action, (action,)

    def store_authorization(self, db, identity, choices):
        if len(choices) != 1:
            raise ValueError("This provider accepts only a fixed action")

    def submit(self, attempt):
        with closing(self.connect()) as db, self.write(db):
            deployment = self.assert_lineage(db)
            snapshot, request, quote, action, choices = self.decode_authorization(attempt.ticket)
            if request != self.request(attempt.identity, deployment) or quote != self.quote or action not in self.actions:
                raise ValueError("Authorization does not match this attempt and quote")
            prior = self.read_job(db, attempt.identity)
            if prior is None:
                status, checks = "queued", 0
                if self.policy == "enqueue_snapshot":
                    checks = len(self.offer.required)
                    if snapshot != self.snapshot(db):
                        status = "stale_at_enqueue"
                db.execute("INSERT INTO jobs VALUES (?,?,?,?,?,?,?)",
                           (attempt.identity, attempt.digest, snapshot, action, status, None, checks))
                self.store_authorization(db, attempt.identity, choices)
                prior = self.read_job(db, attempt.identity)
            if prior[0] != attempt.digest:
                raise ValueError("Attempt identity is committed to a different payload")
            return self.receipt(attempt.identity, prior)

    @staticmethod
    def read_job(db, identity):
        return db.execute("SELECT digest, snapshot, action, status, winner, checks FROM jobs WHERE attempt = ?",
                          (identity,)).fetchone()

    def receipt(self, identity, job):
        digest, _, action, status, winner, checks = job
        body = (RECEIPT, self.offer.name, self.quote, identity, digest, status, action, winner, checks)
        return body, sign(self.key, body)

    def inspect(self, attempt, envelope):
        status, action, winner, checks = verify(self.key, envelope, RECEIPT, self.offer.name, self.quote,
                                                attempt.identity, attempt.digest)
        if status not in STATUSES:
            raise ValueError("Unknown result status")
        return status, action, winner, checks

    def poll(self, identity):
        with closing(self.connect()) as db:
            self.assert_lineage(db)
            job = self.read_job(db, identity)
            return None if job is None else self.receipt(identity, job)

    def execute(self, identity, *, interrupt=False):
        """Run in a worker connection. Publish the result only after COMMIT."""
        with closing(self.connect()) as db, self.write(db):
            self.assert_lineage(db)
            job = self.read_job(db, identity)
            if job is None:
                raise ValueError("No job was enqueued")
            _, snapshot, action, status, winner, checks = job
            selected = action
            if status != "queued":
                return self.receipt(identity, job)
            first = db.execute("SELECT attempt FROM effects ORDER BY rowid LIMIT 1").fetchone()
            if self.intent_dedup and first is not None:
                status, winner = "superseded", first[0]
            elif self.policy == "worker_snapshot" and snapshot != self.snapshot(db):
                status, checks = "stale_at_commit", checks + len(self.offer.required)
            elif self.policy.startswith("worker_action"):
                valid, selected, worker_checks = self.evaluate_action(db, identity, action)
                checks += worker_checks
                if valid is None:
                    status = "evidence_incomplete"
                else:
                    status = "committed" if valid else "action_changed"
            else:
                status = "committed"
                if self.policy == "worker_snapshot":
                    checks += len(self.offer.required)
            if status == "committed":
                if selected not in self.actions:
                    raise ValueError("The effect is outside the provider's quoted actions")
                db.execute("INSERT INTO effects VALUES (?,?)", (identity, selected))
                winner = identity
                self.after_effect(interrupt)
            db.execute("UPDATE jobs SET status = ?, winner = ?, checks = ? WHERE attempt = ?",
                       (status, winner, checks, identity))
            result = self.receipt(identity, self.read_job(db, identity))
        return result

    def evaluate_action(self, db, identity, action):
        permitted, checks = self.action_allowed(db, action, short_circuit=self.policy == "worker_action")
        return permitted, action, checks

    def after_effect(self, interrupt):
        if interrupt:
            raise WorkerInterrupted("Worker interrupted between writing effect and result")

    def effects(self):
        with closing(self.connect()) as db:
            return dict(db.execute("SELECT attempt, action FROM effects ORDER BY rowid"))
