"""Signed, budgeted reads of a release before its retention decision closes."""

import sqlite3
from contextlib import closing

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from finch_release_revalidation import commitment, encoding

OFFER = "financial-release-check-offer/v1"
READ = "financial-release-check-read/v1"


def checked_body(key, envelope):
    try:
        body, signature = envelope
        key.verify(bytes.fromhex(signature), encoding(body))
    except (InvalidSignature, ValueError, TypeError) as error:
        raise ValueError("Invalid announcement check signature") from error
    return body


def authenticated_price(key, offer, choices):
    kind, _, scope, fee = checked_body(key, offer)
    if kind != OFFER or scope != commitment(tuple(choices)) or type(fee) is not int or fee < 0:
        raise ValueError("Announcement check offer does not quote these branches")
    return fee


def authenticated_branch(key, receipt, offer):
    expected = checked_body(key, offer)
    kind, _, _, fee = expected
    body = checked_body(key, receipt)
    if (kind != OFFER or len(body) != 4 or tuple(body[:3]) != (READ, commitment(expected), fee)
            or type(body[3]) is not int or body[3] not in (0, 1)):
        raise ValueError("Announcement check receipt disagrees with its offer")
    return body[3]


class CheckMarket:
    """An independent tariff wallet per policy, with a one-time charge per forecast."""

    def __init__(self, path, budget, *, signing_key=None):
        self.path = path
        self.key = signing_key if signing_key is not None else Ed25519PrivateKey.generate()
        self.public = self.key.public_key()
        if type(budget) is not int or budget < 0:
            raise ValueError("Expected a nonnegative check budget in ticks")
        with closing(sqlite3.connect(path)) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS check_budget (
                singleton INTEGER PRIMARY KEY CHECK(singleton = 1), cap INTEGER NOT NULL
            )""")
            db.execute("INSERT OR IGNORE INTO check_budget VALUES (1, ?)", (budget,))
            if db.execute("SELECT cap FROM check_budget").fetchone() != (budget,):
                raise ValueError("Check ledger budget changed after opening")
            db.execute("""CREATE TABLE IF NOT EXISTS release_checks (
                id TEXT PRIMARY KEY, wallet TEXT NOT NULL, scope TEXT NOT NULL, fee INTEGER NOT NULL,
                branch INTEGER NOT NULL, bought INTEGER NOT NULL DEFAULT 0, closed INTEGER NOT NULL DEFAULT 0
            )""")

    def signed(self, body):
        return body, self.key.sign(encoding(body)).hex()

    def offer(self, identity, wallet, choices, actual, fee):
        if (len(choices) != 2 or choices[0] == choices[1] or type(actual) is not int or actual not in (0, 1)
                or type(fee) is not int or fee < 0):
            raise ValueError("Invalid pre-release check")
        scope = commitment(tuple(choices))
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("INSERT INTO release_checks(id, wallet, scope, fee, branch) VALUES (?, ?, ?, ?, ?)",
                       (identity, wallet, scope, fee, actual))
        return self.signed((OFFER, identity, scope, fee))

    def record(self, db, offer):
        kind, identity, scope, fee = checked_body(self.public, offer)
        row = db.execute("""SELECT wallet, scope, fee, branch, bought, closed
                         FROM release_checks WHERE id = ?""", (identity,)).fetchone()
        if kind != OFFER or row is None or (scope, fee) != row[1:3]:
            raise ValueError("The announcement check was not registered")
        return identity, row

    def buy(self, offer):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            identity, (wallet, _, fee, branch, bought, closed) = self.record(db, offer)
            if not bought:
                if closed:
                    raise ValueError("The retention decision already closed")
                cap, = db.execute("SELECT cap FROM check_budget").fetchone()
                spent, = db.execute("SELECT COALESCE(SUM(fee), 0) FROM release_checks WHERE wallet=? AND bought=1",
                                    (wallet,)).fetchone()
                if spent + fee > cap:
                    raise ValueError("Announcement check exceeded its wallet cap")
                db.execute("UPDATE release_checks SET bought = 1 WHERE id = ?", (identity,))
            return self.signed((READ, commitment(offer[0]), fee, branch))

    def close(self, offer):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            identity, _ = self.record(db, offer)
            db.execute("UPDATE release_checks SET closed=1 WHERE id=?", (identity,))

