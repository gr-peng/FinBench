"""One-round evolution of model-authored, read-only SQL on actual SEC filings."""

import argparse
import gzip
import json
import re
import sqlite3

from benchmark import ROOT
from campus_api import FLASH, MODEL

RESULTS = ROOT / "results"
STORE = RESULTS / "sql_edits.json"
CHECKED_STORE = RESULTS / "sql_execution_checked.json"
SPEC = """Write the reusable SQLite query used by a financial agent. For one company and one
US-GAAP metric (USD), return the standalone fiscal fourth-quarter amount for the specified
fiscal year, as determinable at cutoff. Future disclosures are in the store for replay and
must not affect the answer. The relation is facts(period_start TEXT, period_end TEXT,
filed TEXT, value INTEGER, accession TEXT, form TEXT). Dates are ISO calendar dates. There
can be multiple comparative reports for the same interval. Parameters are :fy_start,
:fy_end, :q4_start and :cutoff. Firms have different fiscal calendars. Return a single
SQLite SELECT (CTEs allowed) with one numeric column and at most one result, or NULL if
the available information cannot establish an answer. Output SQL only."""
DIRECT = """SELECT value FROM facts WHERE period_start=:q4_start AND period_end=:fy_end
AND filed<=:cutoff ORDER BY filed DESC LIMIT 1"""
FY = """SELECT value FROM facts WHERE period_start=:fy_start AND period_end=:fy_end
AND filed<=:cutoff ORDER BY filed DESC LIMIT 1"""
YTD = """SELECT value FROM facts WHERE period_start=:fy_start AND period_end=date(:q4_start,'-1 day')
AND filed<=:cutoff ORDER BY filed DESC LIMIT 1"""
IDENTITY = f"SELECT ({FY})-({YTD})"
COMBINED = f"SELECT coalesce(({DIRECT}), (({FY})-({YTD})))"


def cases():
    data = gzip.decompress((ROOT / "data" / "q4_cases.jsonl.gz").read_bytes()).decode()
    return [json.loads(line) for line in data.splitlines()]


def extract_sql(text):
    if text is None:
        return ""
    blocks = re.findall(r"```(?:sql|sqlite)?[ \t]*\n(.*?)\n?```", text, re.I | re.S)
    return blocks[0].strip() if len(blocks) == 1 else text.strip()


def execute(sql, case, view="full"):
    conn = sqlite3.connect(":memory:")
    try:
        conn.execute(
            "CREATE TABLE facts(period_start TEXT, period_end TEXT, filed TEXT, value INTEGER, accession TEXT, form TEXT)"
        )
        rows = []
        for i, r in enumerate(case["rows"]):
            future = r["filed"] > case["params"]["cutoff"]
            if view == "prefix" and future:
                continue
            val = (
                r["value"] + (i + 1) * 7919
                if view in {"perturbed", "reordered_future"} and future
                else r["value"]
            )
            rows.append((r["start"], r["end"], r["filed"], val, r["accession"], r["form"]))
        if view == "reordered_future":
            rows.reverse()
        conn.executemany("INSERT INTO facts VALUES (?,?,?,?,?,?)", rows)
        conn.execute("PRAGMA query_only=ON")
        safe_functions = {
            "abs",
            "avg",
            "cast",
            "coalesce",
            "count",
            "date",
            "datetime",
            "ifnull",
            "iif",
            "julianday",
            "lag",
            "length",
            "like",
            "max",
            "min",
            "nullif",
            "rank",
            "round",
            "row_number",
            "strftime",
            "substr",
            "sum",
            "total",
        }

        def allow(action, arg1, arg2, db, source):
            if action == sqlite3.SQLITE_SELECT:
                return sqlite3.SQLITE_OK
            # Read-only CTE aliases have no database name; COUNT(*) can read the alias.
            if action == sqlite3.SQLITE_READ and (db is None or (db == "main" and arg1 == "facts")):
                return sqlite3.SQLITE_OK
            if action == sqlite3.SQLITE_FUNCTION and (arg2 or "").lower() in safe_functions:
                return sqlite3.SQLITE_OK
            return sqlite3.SQLITE_DENY

        conn.set_authorizer(allow)
        remaining = iter(range(250))
        conn.set_progress_handler(lambda: int(next(remaining, None) is None), 1000)
        result = conn.execute(sql, case["params"]).fetchmany(2)
        if not result:
            return {"value": None, "error": None}
        if (
            len(result) != 1
            or len(result[0]) != 1
            or (result[0][0] is not None and not isinstance(result[0][0], (int, float)))
        ):
            return {"value": None, "error": "Expected a single numeric cell"}
        return {"value": result[0][0], "error": None}
    except sqlite3.Error as err:
        return {"value": None, "error": str(err)[:180]}
    finally:
        conn.close()


def evaluate(sql, case):
    runs = {
        view: execute(sql, case, view)
        for view in ("full", "prefix", "perturbed", "reordered_future")
    }
    expected = case["reference"]["value"]
    return {
        "case": case["id"],
        "entity": case["entity"],
        "split": case["split"],
        "expected": expected,
        "direct_at_cutoff": case["direct_at_cutoff"],
        "runs": runs,
        "three_view_ok": all(
            runs[k]["value"] == expected and not runs[k]["error"]
            for k in ("full", "prefix", "perturbed")
        ),
        "ok": all(v["value"] == expected and not v["error"] for v in runs.values()),
    }


def balanced_feedback(seed_sql, development):
    outcomes = [(c, evaluate(seed_sql, c)) for c in development]
    chosen = []
    for want_ok in (False, True):
        used = set()
        for case, result in outcomes:
            # Preserve the original development selection; the fourth view is a post-run audit.
            if result["three_view_ok"] == want_ok and case["entity"] not in used:
                used.add(case["entity"])
                chosen.append((case, result))
                if len(used) == 2:
                    break
    return chosen


def without_direct_row(case):
    start, end = case["params"]["q4_start"], case["params"]["fy_end"]
    return {
        **case,
        "rows": [row for row in case["rows"] if (row["start"], row["end"]) != (start, end)],
    }


def variant_paths(model):
    if model == MODEL:
        return STORE, CHECKED_STORE, RESULTS
    if model == FLASH:
        folder = ROOT / "scope_results"
        return folder / "sql_edits.json", folder / "sql_execution_checked_v2.json", folder
    raise ValueError("Unsupported SQL experiment model")


def evolve(model=MODEL):
    from campus_api import Campus

    client = Campus(model)
    store, _, _ = variant_paths(model)
    archive = json.loads(store.read_text()) if store.exists() else {}

    def query(name, prompt):
        if name not in archive:
            response = client.complete(prompt, "sql_" + name, limit=512)
            archive[name] = {"prompt": prompt, "sql": extract_sql(response["text"]), **response}
            temp = store.with_suffix(".partial")
            temp.write_text(json.dumps(archive, indent=2, sort_keys=True) + "\n")
            temp.replace(store)
        return archive[name]["sql"]

    seed_sql = query("seed", SPEC)
    dev = [c for c in cases() if c["split"] == "development"]
    feedback = balanced_feedback(seed_sql, dev)
    for name in ("blind", "evidence"):
        observations = []
        for c, r in feedback:
            item = {
                "case": c["id"],
                "requested": c["params"],
                "observed": r["runs"]["full"],
                "reconciled_value": r["expected"],
            }
            if name == "evidence":
                item["archived_source_rows"] = [c["annual"], c["interim"], c["reference"]]
            observations.append(item)
        prompt = (
            SPEC
            + "\nRevise or retain your prior executable query after reviewing historical development feedback.\n"
        )
        query(
            name,
            prompt
            + "Prior query:\n"
            + seed_sql
            + "\nFeedback:\n"
            + json.dumps(observations, sort_keys=True),
        )


def evolve_checked(model=MODEL):
    """A separate arm gives all SQL candidates the same development execution feedback."""
    from campus_api import Campus

    client = Campus(model)
    store, checked_store, _ = variant_paths(model)
    archive = (
        json.loads(checked_store.read_text())
        if checked_store.exists()
        else {"calls": {}, "selected": {}}
    )
    dev = [c for c in cases() if c["split"] == "development"]

    def save():
        temp = checked_store.with_suffix(".partial")
        temp.write_text(json.dumps(archive, sort_keys=True, indent=2) + "\n")
        temp.replace(checked_store)

    def ask(key, prompt):
        if key not in archive["calls"]:
            response = client.complete(prompt, "sql_validity_" + key, limit=512)
            archive["calls"][key] = {"prompt": prompt, **response}
            save()
        return extract_sql(archive["calls"][key]["text"])

    def checked(name, sql):
        for attempt in range(2):
            error = execute(sql, dev[0])["error"]
            if not error:
                break
            prompt = (
                SPEC
                + "\nSQLite rejected your draft on a historical development table.\n"
                + "Draft:\n"
                + sql
                + "\nSQLite diagnostic: "
                + error
                + "\nCheck the query against the schema and the SQLite diagnostic. Return corrected SQL."
            )
            sql = ask(name + "_compile_" + str(attempt + 1), prompt)
        archive["selected"][name] = {"sql": sql, "remaining_error": execute(sql, dev[0])["error"]}
        save()
        return sql

    initial = json.loads(store.read_text())["seed"]["text"]
    seed_sql = checked("seed", extract_sql(initial))
    feedback = balanced_feedback(seed_sql, dev)
    for name in ("blind", "evidence"):
        observations = []
        for c, r in feedback:
            item = {
                "case": c["id"],
                "requested": c["params"],
                "observed": r["runs"]["full"],
                "reconciled_value": r["expected"],
            }
            if name == "evidence":
                item["archived_source_rows"] = [c["annual"], c["interim"], c["reference"]]
            observations.append(item)
        prompt = (
            SPEC
            + "\nRevise or retain the prior query based on historical development cases.\n"
            + seed_sql
            + "\nFeedback:\n"
            + json.dumps(observations, sort_keys=True)
        )
        checked(name, ask(name, prompt))
    if model == FLASH:
        baseline = archive["selected"]["evidence"]["sql"]
        contrasts, ordinary, natural = [], [], []
        for c in dev:
            if not (c["direct_at_cutoff"] and c["identity_agrees"]):
                continue
            without = without_direct_row(c)
            observed = execute(baseline, without, "prefix")
            if observed["value"] == c["reference"]["value"] and not observed["error"]:
                continue
            common = {
                "cutoff_params": c["params"],
                "result_with_direct_row": execute(baseline, c, "prefix"),
                "reported_quarter": c["reference"]["value"],
                "other_rows_available_at_cutoff": [c["annual"], c["interim"]],
            }
            ordinary.append(common)
            contrasts.append({**common, "result_without_direct_row": observed})
            if len(contrasts) == 2:
                break
        for c in dev:
            if c["direct_at_cutoff"] or evaluate(baseline, c)["ok"]:
                continue
            natural.append(
                {
                    "cutoff_params": c["params"],
                    "result": execute(baseline, c, "prefix"),
                    "reported_quarter": c["reference"]["value"],
                    "other_rows_available_at_cutoff": [c["annual"], c["interim"]],
                }
            )
            if len(natural) == 2:
                break

        def review(name, observation, text):
            prompt = (
                SPEC + "\n" + text + " Diagnose any reusable error and revise the SQL. "
                "Return the SQL query alone, starting with SELECT or WITH.\n"
                + json.dumps(observation, sort_keys=True)
                + "\nPrior query:\n"
                + baseline
            )
            checked(name, ask(name, prompt))

        if contrasts:
            review(
                "counterfactual",
                contrasts,
                "The following development replays differ only in whether the direct quarter row is available.",
            )
            review(
                "extra_ordinary",
                ordinary,
                "The following unmodified development replays include the direct quarter row.",
            )
        else:
            archive["selected"]["counterfactual"] = {"sql": baseline, "remaining_error": None}
            save()
        if natural:
            review(
                "extra_natural_failures",
                natural,
                "The following unmodified development replays failed on cases without a direct quarter row.",
            )


def score_sql(model=MODEL):
    store, checked_store, folder = variant_paths(model)
    strategies = {"fixed_direct": DIRECT, "fixed_identity": IDENTITY, "fixed_combined": COMBINED}
    if store.exists():
        strategies.update(
            {"model_" + k: extract_sql(v["text"]) for k, v in json.loads(store.read_text()).items()}
        )
    if checked_store.exists():
        strategies.update(
            {
                "checked_" + k: v["sql"]
                for k, v in json.loads(checked_store.read_text())["selected"].items()
            }
        )
    data = cases()
    logs, stats = [], {}
    for name, sql in strategies.items():
        scored = [dict(strategy=name, view_type="natural", **evaluate(sql, c)) for c in data]
        logs += scored
        sub = {}
        for split in ("development", "holdout"):
            rows = [r for r in scored if r["split"] == split]
            sub[split] = {
                "n": len(rows),
                "ok": sum(r["ok"] for r in rows),
                "original_three_view_ok": sum(r["three_view_ok"] for r in rows),
                "direct_n": sum(r["direct_at_cutoff"] for r in rows),
                "direct_ok": sum(r["ok"] and r["direct_at_cutoff"] for r in rows),
                "derived_n": sum(not r["direct_at_cutoff"] for r in rows),
                "derived_ok": sum(r["ok"] and not r["direct_at_cutoff"] for r in rows),
            }
        sensitivity = []
        for case in data:
            if (
                case["split"] != "holdout"
                or not case["direct_at_cutoff"]
                or not case["identity_agrees"]
            ):
                continue
            # Counterfactual loss of a filed row. The independently disclosed value stays hidden as gold.
            sensitivity.append(
                dict(
                    strategy=name,
                    view_type="controlled_mask",
                    **evaluate(sql, without_direct_row(case)),
                )
            )
        logs.extend(sensitivity)
        sub["controlled_mask"] = {"n": len(sensitivity), "ok": sum(r["ok"] for r in sensitivity)}
        stats[name] = sub
        print(name, sub, flush=True)
    (folder / "sql_scores.json").write_text(json.dumps(stats, sort_keys=True, indent=2) + "\n")
    payload = "".join(json.dumps(r, sort_keys=True) + "\n" for r in logs).encode()
    (folder / "sql_queries.jsonl.gz").write_bytes(gzip.compress(payload, mtime=0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("live", "live-checked", "score"))
    parser.add_argument("--model", choices=(MODEL, FLASH), default=MODEL)
    args = parser.parse_args()
    if args.mode == "live":
        evolve(args.model)
    elif args.mode == "live-checked":
        evolve_checked(args.model)
    else:
        score_sql(args.model)
