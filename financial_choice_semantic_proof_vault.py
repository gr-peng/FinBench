"""An authority-local cache of committed semantic proofs addressed by digest."""

import json
import re
import sqlite3
import sys
from contextlib import closing
from hashlib import sha256

from finch_release_revalidation import encoding, sign, verify

REFERENCE = "semantic-proof-ref/v1"
RETENTION_POLICIES = ("fifo", "lru", "verified")


def is_reference(value):
    return (type(value) is tuple and len(value) == 2 and type(value[0]) is tuple
            and len(value[0]) == 3 and value[0][0] == REFERENCE)


class ProofVault:
    """Cache receipts after their effect transaction commits. A lost cache entry is recoverable."""

    def __init__(self, path, key, entries=None, policy="fifo"):
        if entries is not None and entries < 1:
            raise ValueError("Reference vault retention must be positive")
        if policy not in RETENTION_POLICIES:
            raise ValueError("Unknown proof retention policy")
        self.path, self.key, self.entries = path.resolve(), key, min(entries, sys.maxsize) if entries is not None else None
        self.policy = policy if entries is not None else "fifo"
        self.ready = False

    def reference(self, receipt, raw=None):
        body = REFERENCE, sha256(encoding(receipt) if raw is None else raw).hexdigest(), _tuples(receipt[0][-1])
        return body, sign(self.key, body)

    def prepare(self, db):
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("BEGIN IMMEDIATE")
        if not self.ready:
            db.execute("CREATE TABLE IF NOT EXISTS proof_objects (address TEXT PRIMARY KEY, body BLOB NOT NULL)")
            if self.policy != "fifo":
                db.execute("""CREATE TABLE IF NOT EXISTS proof_touches (
                    address TEXT PRIMARY KEY REFERENCES proof_objects(address) ON DELETE CASCADE,
                    step INTEGER NOT NULL
                )""")

    def touch(self, db, addresses):
        if self.policy == "fifo" or not addresses:
            return
        step, = db.execute("SELECT COALESCE(MAX(step), 0) FROM proof_touches").fetchone()
        recent = reversed(dict.fromkeys(reversed(addresses)))
        db.executemany("""INSERT INTO proof_touches
            SELECT address, ? FROM proof_objects WHERE address=?
            ON CONFLICT(address) DO UPDATE SET step=excluded.step""",
                       ((step + i, address) for i, address in enumerate(recent, 1)))

    def observe(self, addresses):
        if self.policy == "fifo" or not addresses:
            return
        try:
            with closing(sqlite3.connect(self.path, timeout=0.1)) as db, db:
                self.prepare(db)
                self.touch(db, addresses)
            self.ready = True
        except sqlite3.Error:
            self.ready = False

    def publish(self, receipt, *, addresses=()):
        raw = encoding(receipt)
        reference = self.reference(receipt, raw)
        address = reference[0][1]
        try:
            with closing(sqlite3.connect(self.path, timeout=0.1)) as db, db:
                self.prepare(db)
                self.touch(db, addresses)
                stored = db.execute("INSERT OR IGNORE INTO proof_objects VALUES (?,?)", (address, raw))
                if stored.rowcount and self.entries is not None:
                    self.touch(db, (address,))
                    if self.policy == "fifo":
                        db.execute("""DELETE FROM proof_objects WHERE rowid IN (
                            SELECT rowid FROM proof_objects ORDER BY rowid DESC LIMIT -1 OFFSET ?
                        )""", (self.entries,))
                    else:
                        db.execute("""DELETE FROM proof_objects WHERE rowid IN (
                            SELECT o.rowid FROM proof_objects o LEFT JOIN proof_touches t USING(address)
                            ORDER BY COALESCE(t.step, 0) DESC, o.rowid DESC LIMIT -1 OFFSET ?
                        )""", (self.entries,))
            self.ready = True
        except sqlite3.Error:
            self.ready = False
            return None
        return reference

    def resolve(self, reference, remaining):
        """Verify the handle before reading a size-bounded object from the local cache."""
        try:
            address, _ = verify(self.key, reference, REFERENCE)
        except (TypeError, ValueError):
            return "invalid", None, 0
        if type(address) is not str or re.fullmatch(r"[0-9a-f]{64}", address) is None:
            return "invalid", None, 0
        try:
            with closing(sqlite3.connect(f"{self.path.as_uri()}?mode=ro", uri=True, timeout=0.1)) as db:
                row = db.execute("""SELECT length(body), CASE WHEN length(body) <= ? THEN body END
                    FROM proof_objects WHERE address=?""", (min(remaining, sys.maxsize), address)).fetchone()
        except sqlite3.Error:
            return "missing", None, 0
        if row is None:
            return "missing", None, 0
        size, raw = row
        if raw is None:
            return "limit", None, 0
        if sha256(raw).hexdigest() != address:
            return "invalid", None, size
        try:
            receipt = json.loads(raw)
        except (TypeError, ValueError):
            return "invalid", None, size
        return "found", _tuples(receipt), size


def _tuples(value):
    return tuple(_tuples(item) for item in value) if isinstance(value, list) else value
