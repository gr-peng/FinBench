"""Evaluate and repair model-written snapshot purchase rules on historical order-book events."""

import argparse
import csv
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import gzip
from itertools import product
import json
import sqlite3

from notice_scope_evolution import decode
import market_receipt_bench as bench
import market_receipt_data as data
import quantlib_calendar_data as files
from receipt_interface_repair import scalar

RESPONSES = data.RESULTS / "market_receipt_agent_responses.jsonl"
FROZEN = data.RESULTS / "market_receipt_agent_policies.json"
OUT = data.RESULTS / "market_receipt_agent_benchmark.json"
REVISIONS = ("blind", "chronological", "targeted")
TASK_TEXT = {
    "spread": (
        "The current quoted spread is the best ask price minus the best bid price after this message.",
        "Report how far the cheapest displayed sell quote is above the most expensive displayed buy quote after the event, in integer price units.",
    ),
    "weighted": (
        "Compute the queue-weighted midpoint after the event, (bestAskPrice*bestBidSize + bestBidPrice*bestAskSize)/(bestBidSize+bestAskSize).",
        "The quote estimator weights the best sell price by the best buy queue and the best buy price by the best sell queue, then divides their sum by combined top queue size. Use the post-message state.",
    ),
    "depth": (
        "Compute the sum of displayed shares at the best and second-best distinct occupied prices on the affected side after the message.",
        "Report total size in the leading two nonempty price levels on the message's resting side in the resulting book. A hole is not a level.",
    ),
    "flow": (
        "Compute Cont, Kukanov and Stoikov's single-event order-flow imbalance. With b and a the bid/ask prices, B and A their sizes, primes after the event, it is B' times [b'>=b] minus B times [b'<=b] minus A' times [a'<=a] plus A times [a'>=a].",
        "Return the signed best-quote supply-demand increment from before to after. At the bid, a price improvement contributes the new size, an unchanged price the size change, and a worse price minus the old size. Apply the analogous improvement, equality and deterioration rule on the ask and subtract that ask-side contribution.",
    ),
}
CONTRACT = (
    "Write a persistent decision rule for an agent maintaining a compressed Nasdaq limit order book. "
    "Return only JSON with one field buy, a SQLite scalar-expression STRING of at most 1500 characters. "
    "1 means pay for the true post-event answer; 0 means use a fixed numerical engine which fills unobserved price levels with 100 shares spaced one cent apart. "
    "Aim for no incorrect answers under any compatible hidden book, and buy only when necessary. "
    "You decide whether to trust the engine for this query. Do not compute or return a price. "
    "The pre-event receipt contains the top :k=1,2,3 occupied prices and total shares on the affected side, best first "
    "as :p1,:q1,:p2,:q2,:p3,:q3. Missing fields are zero. :other_price and :other_qty are the opposite best. "
    ":side=1 means a resting bid, -1 a resting ask. :kind=1 adds :qty at :price, types 2/3/4 remove :qty displayed shares at :price, "
    "type 5 is a hidden execution with no displayed change. A deletion removes an order but multiple orders can share its price. "
    "Every displayed event is at or better than the worst retained price, including previously empty prices; hidden levels lie strictly worse and have arbitrary positive sizes. "
    "Only the affected side can change. There are further occupied prices on both sides and the spread is positive. "
    "Use :parameter names exactly. Allowed integer expressions include CASE WHEN ... THEN ... ELSE ... END, AND, OR, NOT, IN, comparisons, arithmetic, abs, min, max and coalesce. No SELECT, statements, tables or user-defined functions. "
)
PARAMS = {":" + k for k in bench.FIELDS}


def db_open():
    audit = files.load(bench.AUDIT)
    if audit["cases_sha256"] != files.sha(bench.CASES.read_bytes()):
        raise ValueError("Changed market receipt table")
    db = sqlite3.connect(":memory:")
    db.row_factory = sqlite3.Row
    strings = {
        "ticker",
        "split",
        *(f"{a}_{t}" for t in bench.TASKS for a in ("imputed", "actual")),
    }
    schema = ",".join(
        f'"{c}" {"TEXT" if c in strings else "INTEGER"}' for c in bench.COLUMNS
    )
    db.execute(f"CREATE TABLE quotes({schema})")
    with gzip.open(bench.CASES, "rt", encoding="utf8", newline="") as stream:
        rows = csv.reader(stream)
        if tuple(next(rows)) != bench.COLUMNS:
            raise ValueError("Unexpected market schema")
        db.executemany(
            "INSERT INTO quotes VALUES (" + ",".join("?" for _ in bench.COLUMNS) + ")",
            rows,
        )
    return db


def compile_rule(db, source, params=PARAMS, key="buy"):
    if not isinstance(source, dict) or set(source) != {key}:
        return "NULL", f"Expected a JSON object carrying only the {key} rule"
    try:
        parts = scalar(source[key], params)
        query = (
            "(" + "".join('"' + t[1:] + '"' if t in params else t for t in parts) + ")"
        )
        db.execute("SELECT " + query + " FROM quotes LIMIT 1").fetchone()
    except (ValueError, sqlite3.Error) as exc:
        return "NULL", str(exc)
    return query, None


def shape(row):
    price = row["price"]
    position = row["side"] * (price - row["p1"])
    removed = row["kind"] in (2, 3, 4) and any(
        row[f"p{j}"] == price and row[f"q{j}"] == row["qty"]
        for j in range(1, row["k"] + 1)
    )
    return row["k"], row["kind"], (position > 0) - (position < 0), removed


def receipt_id(row):
    return row["ticker"], row["row_id"], row["k"]


def audit_pool(db):
    rows = [
        dict(r)
        for r in db.execute(
            "SELECT * FROM quotes WHERE split='development' ORDER BY time_ns,row_id,k"
        )
    ]
    shapes = {}
    for r in rows:
        shapes.setdefault(shape(r), r)
    chosen = {receipt_id(r) for r in list(shapes.values())[:96]}
    rest = [r for r in rows if receipt_id(r) not in chosen]
    limit = min(96 - len(chosen), len(rest))
    for i in range(limit):
        chosen.add(receipt_id(rest[i * len(rest) // limit]))
    return [r for r in rows if receipt_id(r) in chosen]


def audit_votes(db, pool, task, source):
    _, error = compile_rule(db, source)
    # A separate single-row binding limits the auditable evidence to the shared pool.
    safe = (
        "SELECT (" + "".join(scalar(source["buy"], PARAMS)) + ")" if not error else None
    )
    cases = []
    for row in pool:
        try:
            value = db.execute(safe, row).fetchone()[0] if safe is not None else None
        except sqlite3.Error:
            value = None
        valid = type(value) is int and value in (0, 1)
        buy = bool(value) if valid else True
        different = row["imputed_" + task] != row["actual_" + task]
        rank = 0 if different and not buy else (1 if buy and not different else 2)
        cases.append(
            (
                rank,
                shape(row),
                dict(
                    row_id=row["row_id"],
                    fields={k: row[k] for k in bench.FIELDS},
                    parent_action="invalid; paid"
                    if not valid
                    else ("paid" if buy else "direct"),
                    imputed=row["imputed_" + task],
                    purchased_actual=row["actual_" + task],
                ),
            )
        )
    return cases


def select(cases, arm):
    if arm == "blind":
        return []
    ordered = sorted(cases, key=lambda r: r[0]) if arm == "targeted" else cases
    picked = []
    seen = set()
    for _, s, receipt in ordered:
        if s not in seen:
            picked.append(receipt)
            seen.add(s)
            if len(picked) == 6:
                break
    return picked


def ask(bank, task, v, arm, parent=None, examples=()):
    prompt = CONTRACT + " Business query: " + TASK_TEXT[task][v]
    if arm != "initial":
        prompt += (
            " Review and, when justified, replace your current decision program: "
            + json.dumps(parent, sort_keys=True)
        )
        if examples:
            prompt += (
                " Historical audited calls. Exact rational numbers may be numerator/denominator. Matching the imputation once is only an observation. "
                + json.dumps(examples, sort_keys=True, separators=(",", ":"))
            )
    answer = bank.get(prompt)
    return dict(
        source=decode(answer),
        key=answer["key"],
        usage=answer["usage"],
        finish_reason=answer["finish_reason"],
        examples=examples,
    )


def freeze(live=False):
    from campus_api import Campus, FLASH
    from scope_experiment import FlashBank

    bank = FlashBank(
        Campus(FLASH, flash_output_cap=1200) if live else None,
        cache_path=RESPONSES,
        ordinary_limit=1200,
        label="market_receipt_gate",
    )
    db = db_open()
    try:
        candidates = {}
        case_args = []
        sampled = audit_pool(db)
        with ThreadPoolExecutor(max_workers=3 if live else 1) as pool:
            settings = list(product(bench.TASKS, (0, 1)))
            roots = pool.map(lambda cell: ask(bank, *cell, "initial"), settings)
            for (task, v), row in zip(settings, roots, strict=True):
                candidates[f"{task}/{v}/initial"] = row
                obs = audit_votes(db, sampled, task, row["source"])
                for arm in REVISIONS:
                    case_args.append((task, v, arm, row["source"], select(obs, arm)))
            edits = pool.map(lambda args: ask(bank, *args), case_args)
            for (task, v, arm, _, _), row in zip(case_args, edits, strict=True):
                candidates[f"{task}/{v}/{arm}"] = row
    finally:
        db.close()
    files.save(
        FROZEN,
        dict(
            candidates=candidates,
            audit_pool=[receipt_id(r) for r in sampled],
            unique_audited_messages=len({(r["ticker"], r["row_id"]) for r in sampled}),
            protocol_sha256=files.sha(data.PROTOCOL.read_bytes()),
            audit_sha256=files.sha(bench.AUDIT.read_bytes()),
        ),
    )
    print("Frozen market policies", len(candidates), flush=True)


def scores(db, task, expr):
    if task not in bench.TASKS:
        raise ValueError("Unknown market query")
    # Freeze the returned action before applying fallback and computing any evaluator metric.
    rows = db.execute(f"""WITH choices AS MATERIALIZED
        (SELECT ticker,split,k,need_{task} AS needed,imputed_{task}!=actual_{task} AS miss,{expr} AS action FROM quotes),
        executed AS (SELECT *,CASE WHEN typeof(action)='integer' AND action IN (0,1) THEN action ELSE 1 END AS buy,
        CASE WHEN typeof(action)='integer' AND action IN (0,1) THEN 0 ELSE 1 END AS bad FROM choices)
        SELECT ticker,split,k,count(*) AS queries,sum(buy) AS reads,sum(bad) AS invalid,
        sum((1-buy)*miss) AS wrong,sum((1-buy)*needed) AS unsafe_direct,sum(buy*(1-needed)) AS unnecessary_reads,
        sum(needed) AS necessary,sum((1-buy)*needed*(1-miss)) AS lucky_direct
        FROM executed GROUP BY ticker,split,k ORDER BY ticker,split,k""")
    return {
        f"{r['ticker']}/{r['split']}/{r['k']}": {
            k: r[k] for k in r.keys() if k not in ("ticker", "split", "k")
        }
        for r in rows
    }


def evaluate(db, task, source):
    expr, error = compile_rule(db, source)
    try:
        table = scores(db, task, expr)
    except sqlite3.OperationalError:
        # Preserve rows on which the submitted expression succeeds.
        params = ",".join(bench.FIELDS)
        statement = "SELECT (" + "".join(scalar(source["buy"], PARAMS)) + ")"
        inner = sqlite3.connect(":memory:")

        def individual(*values):
            try:
                return inner.execute(
                    statement, dict(zip(bench.FIELDS, values, strict=True))
                ).fetchone()[0]
            except sqlite3.Error:
                return None

        try:
            db.create_function("isolated_receipt", len(bench.FIELDS), individual)
            table = scores(db, task, "isolated_receipt(" + params + ")")
        finally:
            inner.close()
            db.create_function("isolated_receipt", len(bench.FIELDS), None)
    return dict(error=error, by_group=table)


def total(groups, split, ticker=None):
    summed = Counter()
    for k, values in groups.items():
        symbol, when, _ = k.split("/")
        if when == split and (ticker is None or symbol == ticker):
            summed.update(values)
    return summed


def action_trace(db, source):
    expr, error = compile_rule(db, source)
    try:
        rows = db.execute(f"SELECT split,{expr} AS action FROM quotes ORDER BY rowid")
        result = {}
        for split, action in rows:
            result.setdefault(split, bytearray()).append(
                type(action) is int and action == 0
            )
        return result
    except sqlite3.Error:
        # A runtime error in one receipt does not change the decisions on later receipts.
        statement = (
            "SELECT (" + "".join(scalar(source["buy"], PARAMS)) + ")"
            if not error
            else None
        )
        inner = sqlite3.connect(":memory:")
        result = {}
        try:
            for r in db.execute("SELECT * FROM quotes ORDER BY rowid"):
                try:
                    action = (
                        inner.execute(statement, dict(r)).fetchone()[0]
                        if statement
                        else None
                    )
                except sqlite3.Error:
                    action = None
                result.setdefault(r["split"], bytearray()).append(
                    type(action) is int and action == 0
                )
        finally:
            inner.close()
        return result


def run():
    frozen = files.load(FROZEN)
    if frozen["protocol_sha256"] != files.sha(data.PROTOCOL.read_bytes()) or frozen[
        "audit_sha256"
    ] != files.sha(bench.AUDIT.read_bytes()):
        raise ValueError("Market inputs changed after model freeze")
    db = db_open()
    trials, baselines, gated, changes = {}, {}, {}, {}
    try:
        for task in bench.TASKS:
            for name, sql in (
                ("never", "0"),
                ("always", "1"),
                ("level_removed", "lost"),
                ("necessary", "need_" + task),
            ):
                baselines[f"{task}/{name}"] = scores(db, task, sql)
        for k, model in frozen["candidates"].items():
            trials[k] = evaluate(db, k.split("/")[0], model["source"])
        traces = {}
        for k, model in frozen["candidates"].items():
            identity = json.dumps(model["source"], sort_keys=True)
            if identity not in traces:
                traces[identity] = action_trace(db, model["source"])
        for task, v, arm in product(bench.TASKS, (0, 1), REVISIONS):
            key = f"{task}/{v}/{arm}"
            parent = f"{task}/{v}/initial"

            def rank(i):
                r = total(trials[i]["by_group"], "validation")
                return r["wrong"], r["reads"], r["invalid"]

            gated[key] = key if rank(key) < rank(parent) else parent
            a, b = (
                json.dumps(frozen["candidates"][i]["source"], sort_keys=True)
                for i in (parent, key)
            )
            changes[key] = dict(
                source_changed=a != b,
                by_split={
                    split: sum(
                        x != y for x, y in zip(sequence, traces[b][split], strict=True)
                    )
                    for split, sequence in traces[a].items()
                },
            )
    finally:
        db.close()
    files.save(
        OUT,
        dict(
            baselines=baselines,
            trials=trials,
            validation_selected=gated,
            posthoc_changed_decisions=changes,
            policies_sha256=files.sha(FROZEN.read_bytes()),
        ),
    )
    print(
        "Verified market agent policies",
        len(trials),
        "validation-selected changes",
        sum(k == v for k, v in gated.items()),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--live-campus", action="store_true")
    g.add_argument("--freeze", action="store_true")
    args = p.parse_args()
    freeze(args.live_campus) if args.live_campus or args.freeze else run()
