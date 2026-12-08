"""Measure crash ambiguity when the settlement ledger is outside the worker transaction."""

import json
import sqlite3
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

WORLDS = ("interrupted_before_remote", "interrupted_after_remote")
ACTIONS = ("return_unknown", "retry_same_intent")
OUT = Path(__file__).resolve().parent / "native_route_results" / "financial_async_commit_split.json"


class NoReply(RuntimeError):
    """The caller timed out without a terminal receipt."""


class RemoteLedger:
    """One independent durable effect authority with an optional business key."""

    def __init__(self, path, intent_dedup):
        self.path, self.intent_dedup = path, intent_dedup

    def initialize(self):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("CREATE TABLE ledger (intent TEXT NOT NULL, fingerprint TEXT NOT NULL, action TEXT NOT NULL)")
            if self.intent_dedup:
                db.execute("CREATE UNIQUE INDEX once_per_intent ON ledger(intent)")

    def execute(self, intent, fingerprint, action):
        with closing(sqlite3.connect(self.path, isolation_level=None)) as db:
            db.execute("BEGIN IMMEDIATE")
            if self.intent_dedup:
                prior = db.execute("SELECT fingerprint, action FROM ledger WHERE intent = ?", (intent,)).fetchone()
                if prior is not None:
                    if prior != (fingerprint, action):
                        raise ValueError("Intent is bound to a different effect")
                    return prior[1]
            db.execute("INSERT INTO ledger VALUES (?,?,?)", (intent, fingerprint, action))
            db.execute("COMMIT")
        return action

    def effects(self):
        with closing(sqlite3.connect(self.path)) as db:
            return db.execute("SELECT count(*) FROM ledger").fetchone()[0]


def forward(journal_path, remote, request, interruption):
    """The local transaction cannot cover the separate provider's durable write."""
    with closing(sqlite3.connect(journal_path)) as local, local:
        local.execute("UPDATE requests SET status='started' WHERE intent = ?", (request[0],))
        if interruption == "interrupted_before_remote":
            raise NoReply
        action = remote.execute(*request)
        if interruption == "interrupted_after_remote":
            raise NoReply
        local.execute("UPDATE requests SET status=? WHERE intent = ?", (action, request[0]))


def run_trial(root, worker, world, retry, dedup):
    local, remote_path = root.with_suffix(".local"), root.with_suffix(".remote")
    request = ("intent-1", "immutable-action-digest", "claim")
    remote = RemoteLedger(remote_path, dedup)
    remote.initialize()
    with closing(sqlite3.connect(local)) as db, db:
        db.execute("CREATE TABLE requests (intent TEXT PRIMARY KEY, status TEXT NOT NULL)")
        db.execute("INSERT INTO requests VALUES (?, 'queued')", (request[0],))
    try:
        worker.submit(forward, local, remote, request, world).result()
    except NoReply:
        with closing(sqlite3.connect(local)) as db:
            status = db.execute("SELECT status FROM requests WHERE intent=?", (request[0],)).fetchone()[0]
    if retry:
        worker.submit(forward, local, RemoteLedger(remote_path, dedup), request, None).result()
    effects = remote.effects()
    return {"client_observation": (status, "timeout"), "effects": effects, "incomplete": int(effects == 0),
                "duplicate": int(effects > 1), "confirmed": int(retry)}


def measure():
    examples = {}
    totals = {}
    with TemporaryDirectory(prefix="split-financial-ledger-") as tmp, ThreadPoolExecutor(max_workers=1) as worker:
        for dedup in (False, True):
            for action in ACTIONS:
                counter = Counter()
                for world in WORLDS:
                    name = f"{dedup}-{action}-{world}"
                    result = run_trial(Path(tmp) / name, worker, world, action == "retry_same_intent", dedup)
                    examples[name] = result
                    counter.update(cases=1, **{key: value for key, value in result.items() if type(value) is int})
                totals[f"{dedup}/{action}"] = dict(counter)
    return json.loads(json.dumps({"totals": totals, "paired": examples}))


if __name__ == "__main__":
    report = measure()
    if OUT.exists():
        if json.loads(OUT.read_text()) != report:
            raise ValueError("Independent settlement replay changed")
    else:
        OUT.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["totals"]))
