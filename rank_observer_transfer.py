"""Compare executable maintenance edits across native settlement dates and real GDP rankings."""

import argparse
import json
import sqlite3
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256

import rank_transfer_data as data
from native_route_bench import OUT as RESULTS
from notice_scope_evolution import decode
from quantlib_calendar_data import load, save

FROZEN = RESULTS / "rank_transfer_policies.json"
RESPONSES = RESULTS / "rank_transfer_responses.jsonl"
OUT = RESULTS / "rank_observer_transfer.json"
ARMS = ("interface", "source_experience", "target_incident", "source_and_target")
LOG_CHANGE = """(SELECT COALESCE(SUM(
          (new_value IS NOT NULL AND (new_value,id) > (:new_score,:pivot)) -
          (old_value IS NOT NULL AND (old_value,id) > (:old_score,:pivot))),0) FROM edits)"""
STABLE_CHANGE = """CASE WHEN :new_score < :old_score THEN
      (SELECT count(*) FROM stable WHERE (value,id) > (:new_score,:pivot) AND (value,id) <= (:old_score,:pivot))
    WHEN :new_score > :old_score THEN
     -(SELECT count(*) FROM stable WHERE (value,id) > (:old_score,:pivot) AND (value,id) <= (:new_score,:pivot))
    ELSE 0 END"""
INVALID = ":new_score IS NULL OR (:value_required AND :new_score != :old_score)"
FIXED = {
    "reuse_all": "SELECT 1",
    "any_edit": "SELECT NOT EXISTS (SELECT 1 FROM edits)",
    "log_only": f"SELECT CASE WHEN {INVALID} THEN 0 ELSE {LOG_CHANGE}=0 END",
    "conservative_log": f"SELECT CASE WHEN :new_score IS NULL OR :new_score!=:old_score THEN 0 ELSE {LOG_CHANGE}=0 END",
    "indexed_range": f"SELECT CASE WHEN {INVALID} THEN 0 ELSE {LOG_CHANGE}+({STABLE_CHANGE})=0 END",
    "materialized_rerank": f"""SELECT CASE WHEN {INVALID} THEN 0 ELSE COALESCE(
         (SELECT id FROM current_values ORDER BY value DESC,id DESC LIMIT 1 OFFSET (:k-1))=:pivot,0) END""",
}
SAFE_FUNCTIONS = {
    "abs",
    "avg",
    "cast",
    "coalesce",
    "count",
    "dense_rank",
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
}


class Evidence:
    def __init__(self, window, delta_only=False):
        self.delta_only = delta_only
        self.conn = sqlite3.connect(":memory:", cached_statements=0)
        self.conn.executescript("""
            CREATE TABLE edits(id INTEGER PRIMARY KEY, old_value INTEGER, new_value INTEGER);
            CREATE TABLE stable(id INTEGER PRIMARY KEY, value INTEGER NOT NULL);
            CREATE INDEX stable_key ON stable(value DESC,id DESC);
            CREATE TABLE current_values(id INTEGER PRIMARY KEY,value INTEGER NOT NULL);
            CREATE INDEX current_key ON current_values(value DESC,id DESC);
        """)
        self.conn.executemany("INSERT INTO edits VALUES (?,?,?)", window.changes())
        self.conn.executemany(
            "INSERT INTO stable VALUES (?,?)", window.stable().items()
        )
        self.conn.executemany(
            "INSERT INTO current_values VALUES (?,?)", window.after.items()
        )
        self.conn.execute("PRAGMA query_only=ON")
        self.tables = set()
        self.allow_materialized = False
        self.conn.set_authorizer(self.allow)

    def allow(self, action, name, field, database, source):
        if action == sqlite3.SQLITE_SELECT:
            return sqlite3.SQLITE_OK
        if (
            action == sqlite3.SQLITE_FUNCTION
            and (field or "").lower() in SAFE_FUNCTIONS
        ):
            return sqlite3.SQLITE_OK
        if action == sqlite3.SQLITE_READ:
            if name in ("stable", "edits", "current_values") and database in (
                None,
                "main",
            ):
                if name == "stable" and self.delta_only:
                    return sqlite3.SQLITE_DENY
                if name == "current_values" and (
                    self.delta_only or not self.allow_materialized
                ):
                    return sqlite3.SQLITE_DENY
                self.tables.add(name)
                return sqlite3.SQLITE_OK
            if database is None:
                return sqlite3.SQLITE_OK
        return sqlite3.SQLITE_DENY

    def query(self, sql, params, materialized=False):
        self.tables.clear()
        self.allow_materialized = materialized
        steps = 0

        def meter():
            nonlocal steps
            steps += 1
            return int(steps >= 50000)

        error, action = None, None
        if not isinstance(sql, str) or not 1 <= len(sql) <= 10000:
            return None, 0, False, "Missing or oversized SQL"
        self.conn.set_progress_handler(meter, 1)
        try:
            rows = self.conn.execute(sql, params).fetchmany(2)
            if len(rows) != 1 or len(rows[0]) != 1 or rows[0][0] not in (0, 1, None):
                error = "Expected one scalar 1, 0 or NULL"
            elif rows[0][0] is not None:
                action = bool(rows[0][0])
        except sqlite3.Error as exc:
            error = str(exc)[:160]
        finally:
            self.conn.set_progress_handler(None, 0)
        return action, steps, "stable" in self.tables, error

    def close(self):
        self.conn.close()


def freeze(live=False):
    from campus_api import Campus, FLASH
    from scope_experiment import FlashBank

    bank = FlashBank(
        Campus(FLASH) if live else None,
        cache_path=RESPONSES,
        label="rank_observer_transfer",
        ordinary_limit=512,
    )
    example = load(data.SOURCE)
    note_prompt = (
        "These are genuine old and new outputs of a financial tool under different histories. "
        "Formulate a reusable condition for accepting the cached output. A future tool "
        "is unknown. In at most 90 words, identify what evidence to retain or reread. "
        "Return JSON with one field lesson.\n" + json.dumps(example)
    )
    reply = bank.get(note_prompt)
    lesson = decode(reply).get("lesson")
    if not isinstance(lesson, str) or not lesson.strip():
        raise ValueError("No source experience")
    dev = load(data.DEV)
    task = (
        "Write one reusable read-only SQLite SELECT for an agent harness that decides whether a cached "
        "kth-ranked economic observation can be reused after a data release. Higher score ranks first, "
        "ties go to larger integer period id. The old receipt was correct. SQL parameters are :pivot "
        "(old winning id), :old_score, :new_score (current score of that id, NULL if gone), :k (one-based), "
        "and :value_required (1 if the returned old score as well as the id must still be correct). "
        "edits(id,old_value,new_value) is the COMPLETE change feed for this window: an insertion has old NULL, "
        "a deletion has new NULL. stable(id,value) contains all other period rows, unchanged between versions, "
        "with an index on (value DESC,id DESC). Only those two tables are available. You can use CTEs, "
        "aggregates, tuple comparisons or ordering. Return 1 if the cached answer meets the requested output "
        "contract, 0 if it must refresh, NULL if unresolved. First maximize soundness and coverage, then "
        "minimize reads. Emit ONLY JSON with a single sql string. No future period data or outcomes are provided."
    )

    def one(name):
        p = task
        if name in ("source_experience", "source_and_target"):
            p += "\nA retained lesson from a different tool:\n" + lesson
        if name in ("target_incident", "source_and_target"):
            p += "\nOne historical development incident:\n" + json.dumps(dev)
        attempts = []
        window = data.Window(
            "syntax", 3, 0, "fixed", "integer", {1: 5, 2: 3, 4: 1}, {1: 4, 2: 3, 4: 1}
        )
        store = Evidence(window)
        try:
            for n in range(2):
                row = bank.get(p)
                sql = decode(row).get("sql")
                _, _, _, err = store.query(sql, data.request(window, 1, False))
                attempts.append(
                    {
                        "key": row["key"],
                        "usage": row["usage"],
                        "sql": sql,
                        "syntax_error": err,
                    }
                )
                if err is None:
                    break
                if not n:
                    p += (
                        "\nPrevious submission: "
                        + str(row["text"])
                        + "\nSQL or serialization check: "
                        + err
                    )
        finally:
            store.close()
        return name, {"sql": sql if err is None else None, "attempts": attempts}

    with ThreadPoolExecutor(max_workers=3) as pool:
        programs = dict(pool.map(one, ARMS))
    save(
        FROZEN,
        {
            "programs": programs,
            "lesson": lesson,
            "lesson_key": reply["key"],
            "lesson_usage": reply["usage"],
            "protocol_sha256": data.files.sha(data.PROTOCOL.read_bytes()),
            "source_sha256": data.files.sha(data.SOURCE.read_bytes()),
            "development_sha256": data.files.sha(data.DEV.read_bytes()),
        },
    )
    print(
        "Frozen rank policies",
        {k: (len(v["attempts"]), bool(v["sql"])) for k, v in programs.items()},
        flush=True,
    )


def score(store, window, p, programs):
    want = data.correct(window, p)
    rows = {}
    for name, sql in programs.items():
        got, steps, stable, err = store.query(sql, p, name == "materialized_rerank")
        rows[name] = {
            "n": 1,
            "keep_expected": want,
            "correct": got is want,
            "unsafe_reuse": got is True and not want,
            "unnecessary_refresh": got is False and want,
            "defer": got is None,
            "vm_steps": steps,
            "plan_reads_stable": stable,
            "sql_errors": err is not None,
            "prediction": got,
        }
        if name in ("materialized_rerank", "indexed_range") and got is not want:
            raise ValueError(f"Reference disagreement {name} {window.key()} {p} {err}")
    return rows


def add(totals, scores):
    for name, row in scores.items():
        totals[name].update({k: v for k, v in row.items() if k != "prediction"})


def run():
    from gdp_vintage import VintageArchive

    frozen = load(FROZEN)
    if any(
        data.files.sha(path.read_bytes()) != frozen[key]
        for path, key in (
            (data.PROTOCOL, "protocol_sha256"),
            (data.SOURCE, "source_sha256"),
            (data.DEV, "development_sha256"),
        )
    ):
        raise ValueError("Frozen training data changed")
    archive = VintageArchive()
    programs = FIXED | {n: v["sql"] for n, v in frozen["programs"].items()}
    totals, paired = defaultdict(Counter), defaultdict(Counter)
    conditions = defaultdict(lambda: defaultdict(Counter))
    clusters = defaultdict(lambda: defaultdict(Counter))
    pair_stats = defaultdict(Counter)
    impacts = defaultdict(Counter)
    audits, views, requests = [], set(), set()
    for w in data.windows(archive, 2020, 2026):
        store = Evidence(w)
        try:
            views.add(
                sha256(
                    json.dumps([w.before, w.after], sort_keys=True).encode()
                ).hexdigest()
            )
            for rank in (1, 3, 5, 8):
                for with_value in (False, True):
                    p = data.request(w, rank, with_value)
                    requests.add(
                        sha256(
                            json.dumps([w.before, w.after, p], sort_keys=True).encode()
                        ).hexdigest()
                    )
                    scores = score(store, w, p, programs)
                    add(totals, scores)
                    add(clusters[w.release], scores)
                    phase = (
                        "removed"
                        if p["new_score"] is None
                        else "moved"
                        if p["new_score"] != p["old_score"]
                        else "unchanged"
                    )
                    for part in (
                        phase,
                        w.precision,
                        w.scope,
                        "score_and_id" if with_value else "id_only",
                    ):
                        add(conditions[part], scores)
                    for parent, child in (
                        ("interface", "source_experience"),
                        ("interface", "target_incident"),
                        ("source_experience", "source_and_target"),
                        ("target_incident", "source_and_target"),
                    ):
                        a, b = scores[parent], scores[child]
                        impacts[parent + "->" + child].update(
                            n=1,
                            changed=a["prediction"] != b["prediction"],
                            gains=not a["correct"] and b["correct"],
                            regressions=a["correct"] and not b["correct"],
                        )
                    twin = data.twin(w, p)
                    if twin is None:
                        continue
                    alternate, modification = twin
                    second = Evidence(alternate)
                    try:
                        pair_record = {
                            "key": w.key(),
                            "rank": rank,
                            "input_hash": data.visible_key(w, p),
                            "real_keep": data.correct(w, p),
                            "modification": modification,
                        }
                        for require in (False, True):
                            params = data.request(w, rank, require)
                            if data.visible_key(w, params) != data.visible_key(
                                alternate, params
                            ):
                                raise ValueError(
                                    "Different visible inputs on paired intervention"
                                )
                            real = (
                                scores
                                if not require
                                else score(store, w, params, programs)
                            )
                            other = score(second, alternate, params, programs)
                            if require and (
                                data.correct(w, params)
                                or data.correct(alternate, params)
                            ):
                                raise ValueError(
                                    "Moving score must refresh under the amount contract"
                                )
                            for name in programs:
                                group = pair_stats[
                                    ("score_and_id/" if require else "id_only/") + name
                                ]
                                group.update(
                                    pairs=1,
                                    both_correct=real[name]["correct"]
                                    and other[name]["correct"],
                                    correct_sides=int(real[name]["correct"])
                                    + other[name]["correct"],
                                )
                            if not require:
                                add(paired, real)
                                add(paired, other)
                                pair_record["predictions"] = {
                                    n: [real[n]["prediction"], other[n]["prediction"]]
                                    for n in programs
                                }
                        audits.append(pair_record)
                    finally:
                        second.close()
        finally:
            store.close()
    result = {
        "observed": totals,
        "by_condition": conditions,
        "by_release": clusters,
        "paired_input_results": pair_stats,
        "paired_sides": paired,
        "twin_records": audits,
        "release_count": len(clusters),
        "unique_views_by_content": len(views),
        "unique_tasks_by_content_and_contract": len(requests),
        "paired_impact": impacts,
        "sqlite": sqlite3.sqlite_version,
        "workbook_sha256": archive.sha256,
        "policies_sha256": data.files.sha(FROZEN.read_bytes()),
    }
    save(OUT, result)
    print(
        "Releases",
        len(clusters),
        "paired witnesses",
        len(audits),
        {
            k: (
                v["n"],
                v["correct"],
                v["unsafe_reuse"],
                v["unnecessary_refresh"],
                v["defer"],
            )
            for k, v in totals.items()
        },
        flush=True,
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--live-campus", action="store_true")
    flags = parser.parse_args()
    if flags.freeze:
        freeze(flags.live_campus)
    else:
        run()
