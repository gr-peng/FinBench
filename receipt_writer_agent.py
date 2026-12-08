"""Compile a pair of SQL programs that write and use two words of durable evidence."""

import argparse
import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor

import quantlib_calendar_data as files
import rank_transfer_data as data
import rank_minimal_witness as witness
from native_route_bench import OUT as RESULTS
from notice_scope_evolution import decode

ROOT = data.ROOT.parent / "receipt_design"
PROTOCOL = ROOT / "protocol.json"
RESPONSES = RESULTS / "receipt_writer_responses.jsonl"
FROZEN = RESULTS / "receipt_writer_policies.json"
RANKS = (1, 2, 3, 5, 8)
TASK = (
    "Design the two SQLite SELECT programs of a persistent financial-agent harness. The old answer is known "
    "correct. Scores are signed integers, larger sorts first, with ties favoring the larger integer id. "
    "A later data release may update scores, insert or remove records. At write time you only see old_rows(id,score), "
    ":pivot (the cached kth id), :old_score, :old_size, :k and :value_required (0 asks for the identity alone, "
    "1 requires identity and the same displayed score). The writer returns one row with exactly TWO nullable "
    "signed integer fields. They become :w0 and :w1. At read time you can also use :new_score (current score of the "
    "pivot, NULL if removed) and edits(id,old_value,new_value), which is the COMPLETE edit feed. NULL means the row "
    "is absent on that side. No unchanged rows can be read at this stage. Return one scalar 1 for guaranteed reuse, "
    "0 for guaranteed refresh, NULL to buy one definitive further read if needed. First avoid incorrect assertions, "
    "then minimize further reads on new problems; never use a probability as proof. There is no future data at "
    "write time. You may use CTEs, aggregates, windows, ORDER BY or numeric operations. Return only a JSON object "
    "with two SQLite strings, write_sql and read_sql. Each must be a single read-only SELECT. No explanation."
)
FUNCTIONS = {
    "abs",
    "avg",
    "cast",
    "coalesce",
    "count",
    "dense_rank",
    "floor",
    "ceil",
    "ifnull",
    "iif",
    "likely",
    "max",
    "min",
    "nullif",
    "rank",
    "round",
    "row_number",
    "sum",
    "total",
    "typeof",
    "unlikely",
    "lag",
    "lead",
}


class Runner:
    def __init__(self, window):
        self.db = sqlite3.connect(":memory:", cached_statements=0)
        self.db.executescript(
            "CREATE TABLE old_rows(id INTEGER PRIMARY KEY,score INTEGER NOT NULL);"
            "CREATE INDEX ranked ON old_rows(score DESC,id DESC);"
            "CREATE TABLE edits(id INTEGER PRIMARY KEY,old_value INTEGER,new_value INTEGER);"
        )
        self.db.executemany("INSERT INTO old_rows VALUES (?,?)", window.before.items())
        self.db.executemany("INSERT INTO edits VALUES (?,?,?)", window.changes())
        self.db.execute("PRAGMA query_only=ON")
        self.table = None
        self.db.set_authorizer(self.authorize)

    def authorize(self, action, first, second, database, context):
        if action == sqlite3.SQLITE_SELECT:
            return sqlite3.SQLITE_OK
        if action == sqlite3.SQLITE_FUNCTION and (second or "").lower() in FUNCTIONS:
            return sqlite3.SQLITE_OK
        if action == sqlite3.SQLITE_READ:
            if first in ("old_rows", "edits"):
                return sqlite3.SQLITE_OK if first == self.table else sqlite3.SQLITE_DENY
            if database is None:
                return sqlite3.SQLITE_OK
        return sqlite3.SQLITE_DENY

    def call(self, sql, params, table, columns):
        if not isinstance(sql, str) or not 0 < len(sql) <= 16000:
            return None, "Missing SQL"
        self.table = table
        ticks = 0

        def budget():
            nonlocal ticks
            ticks += 1
            return int(ticks > 1000)

        self.db.set_progress_handler(budget, 100)
        try:
            rows = self.db.execute(sql, params).fetchmany(2)
            if (
                len(rows) != 1
                or len(rows[0]) != columns
                or any(v is not None and type(v) is not int for v in rows[0])
            ):
                raise ValueError(
                    "Expected one row with the specified nullable integer fields"
                )
            return rows[0], None
        except (sqlite3.Error, ValueError, OverflowError) as exc:
            return None, str(exc)[:220]
        finally:
            self.db.set_progress_handler(None, 0)

    def execute(self, program, p, old_size):
        public = {k: v for k, v in p.items() if k != "new_score"} | {
            "old_size": old_size
        }
        words, error = self.call(program.get("write_sql"), public, "old_rows", 2)
        if error:
            return None, None, "writer: " + error
        answer, error = self.call(
            program.get("read_sql"),
            public | {"new_score": p["new_score"], "w0": words[0], "w1": words[1]},
            "edits",
            1,
        )
        if error or answer[0] not in (None, 0, 1):
            return words, None, "reader: " + (error or "expected 1, 0 or NULL")
        return words, (None if answer[0] is None else bool(answer[0])), None

    def close(self):
        self.db.close()


def alternate(window, p):
    record = witness.construct(window, p)
    if record is None:
        return None
    amended = {v["id"]: v["alternative"] for v in record["replacements"]}
    return data.Window(
        window.release,
        window.width,
        window.skip,
        window.scope,
        window.precision,
        window.before | amended,
        window.after | amended,
    )


def development():
    from gdp_vintage import VintageArchive

    pairs = list(data.windows(VintageArchive(), 2013, 2018))
    # Small executable boundary cases keep removal, equal scores and local rank movement available.
    tiny = [
        ({1: 2, 2: 5, 3: 8, 4: 1}, {1: 2, 2: 3, 3: 8, 4: 1}),
        ({1: 3, 2: 5, 3: 8, 4: 2}, {1: 3, 2: 3, 3: 8, 4: 2}),
        ({1: 1, 2: 2, 3: -1, 4: 0}, {1: 1, 2: 2, 3: -1, 4: 5}),
    ]
    return pairs + [
        data.Window("small-" + str(i), len(a), 0, "fixed", "integer", a, b)
        for i, (a, b) in enumerate(tiny)
    ]


def diagnose(program):
    from receipt_rank import Feed, old_order

    best = None
    priority = 4
    for w in development():
        run = Runner(w)
        try:
            for k in RANKS:
                if k > len(w.before):
                    continue
                for require in (False, True):
                    p = data.request(w, k, require)
                    words, act, err = run.execute(program, p, len(w.before))
                    if err:
                        return {"error": err, "case": w.key()}
                    want = data.correct(w, p)
                    twin = alternate(w, p) if not require else None
                    other = None
                    if twin:
                        check = Runner(twin)
                        try:
                            tw, ta, te = check.execute(program, p, len(twin.before))
                        finally:
                            check.close()
                        other = {
                            "old_rows": sorted(twin.before.items()),
                            "words": tw,
                            "action": ta,
                            "error": te,
                            "correct_reuse": data.correct(twin, p),
                        }
                    order = old_order(w.before, p["pivot"])
                    anchors = [
                        (j, order[j - 1]) for j in (k - 1, k) if 1 <= j <= len(order)
                    ]
                    reference = Feed.derive(w.changes(), len(w.before), p).decide(
                        anchors
                    )
                    level = (
                        0
                        if other and words == other["words"] and act is not None
                        else 1
                        if act is not None and act is not want
                        else 2
                        if other and act is None and reference is not None
                        else 3
                        if act is None and reference is not None
                        else 4
                    )
                    if level >= priority:
                        continue
                    best = {
                        "case": w.key(),
                        "parameters": p | {"old_size": len(w.before)},
                        "edits": w.changes(),
                        "original": {
                            "old_rows": sorted(w.before.items()),
                            "words": words,
                            "action": act,
                            "correct_reuse": want,
                        },
                    }
                    if other:
                        best["alternative"] = other
                    priority = level
                    if priority == 0:
                        return best
        finally:
            run.close()
    return best


def freeze(live=False):
    from campus_api import Campus, FLASH
    from scope_experiment import FlashBank

    bank = FlashBank(
        Campus(FLASH, flash_output_cap=2048) if live else None,
        cache_path=RESPONSES,
        label="receipt_writer_agent",
        ordinary_limit=2048,
    )

    def submit(prompt):
        w = data.Window(
            "syntax",
            4,
            0,
            "fixed",
            "integer",
            {1: 1, 2: 4, 3: 4, 4: 7},
            {1: 1, 2: 3, 3: 5, 4: 7},
        )
        run = Runner(w)
        attempts = []
        try:
            for retry in range(2):
                reply = bank.get(prompt)
                obj = decode(reply)
                program = {key: obj.get(key) for key in ("write_sql", "read_sql")}
                error = run.execute(program, data.request(w, 2, False), len(w.before))[
                    2
                ]
                attempts.append(
                    {"key": reply["key"], "usage": reply["usage"], "error": error}
                )
                if not error:
                    break
                if not retry:
                    prompt += (
                        "\nEarlier reply:\n"
                        + str(reply["text"])
                        + "\nSQL or schema check: "
                        + error
                    )
        finally:
            run.close()
        return program | {"attempts": attempts}

    root = submit(TASK)
    feedback = diagnose(root)

    def revise(name):
        prompt = (
            TASK
            + "\nReview and revise your prior pair of programs:\n"
            + json.dumps({k: root[k] for k in ("write_sql", "read_sql")})
        )
        if name != "review" and feedback:
            show = (
                feedback
                if name == "paired"
                else {k: v for k, v in feedback.items() if k != "alternative"}
            )
            prompt += "\nDevelopment execution feedback:\n" + json.dumps(show)
        return name, submit(prompt)

    with ThreadPoolExecutor(max_workers=3) as pool:
        arms = dict(pool.map(revise, ("review", "one_world", "paired")))
    files.save(
        FROZEN,
        {
            "programs": {"initial": root, **arms},
            "feedback": feedback,
            "protocol_sha256": files.sha(PROTOCOL.read_bytes()),
        },
    )
    print(
        "Frozen receipt writers",
        {
            k: [x["error"] for x in v["attempts"]]
            for k, v in ({"initial": root} | arms).items()
        },
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live-campus", action="store_true")
    freeze(parser.parse_args().live_campus)
