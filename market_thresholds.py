"""Query-dependent counterfactuals and direct gates for numerical financial limits."""

import argparse
import csv
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import gzip
from itertools import product
import json
import sqlite3

from notice_scope_evolution import decode
import market_counterfactual as cf
import market_receipt_agent as agent
import market_receipt_bench as bench
import market_receipt_data as data
import quantlib_calendar_data as files
from receipt_interface_repair import scalar

PROTOCOL = data.BASE / "threshold_protocol.json"
RESPONSES = data.RESULTS / "market_threshold_responses.jsonl"
FROZEN = data.RESULTS / "market_threshold_policies.json"
OUT = data.RESULTS / "market_threshold_benchmark.json"
LOW = (1, 1)
HIGH = (100, 10000)
NAMES = {1: "spread", 2: "depth", 3: "flow"}
LIMITS = {
    1: ((1, 2, 5, 10, 20), (25, 50, 100)),
    2: ((50, 100, 250, 500, 1000), (1500, 5000, 10000)),
    3: ((50, 100, 250, 500, 1000), (1500, 5000, 10000)),
}
FIELDS = (*bench.FIELDS, "task", "limit", "flag")
PARAMS = frozenset(":" + k for k in FIELDS)
EXTRA = (
    "ticker",
    "split",
    "row_id",
    "time_ns",
    "novelty",
    "low_flag",
    "high_flag",
    "actual_flag",
    "needed",
)
COLUMNS = (*FIELDS, *EXTRA)
REVISIONS = ("blind", "real", "paired")


def cent_rows():
    allowed = {}
    for ticker in data.TICKERS:
        for row, _, _, before, after in data.observations(ticker):
            if (row // 19) % 11 or any(p % 100 for p in (*before[::2], *after[::2])):
                continue
            allowed[ticker, row] = sum(p > 30000 for p in before[2:12:4])
    return allowed


def numeric(receipt, pair):
    spread, _, depth, flow = cf.simulate(receipt, pair)
    if spread % 100:
        raise ValueError("Fractional cent result in the integer-cent receiver")
    return (spread // 100, depth, abs(flow))


def need(task, limit, fields, receipt):
    _, _, known, _ = receipt
    if task == 1:
        return (
            not known and limit > abs(fields["other_price"] - fields["p1"]) // 100 + 1
        )
    if task == 2:
        smallest = sum(q for _, q in known[:2]) + max(0, 2 - len(known))
        return len(known) < 2 and limit > smallest
    return False


def eligible_receipts(coverage):
    allowed = cent_rows()
    with gzip.open(bench.CASES, "rt", encoding="utf8", newline="") as stream:
        for row in csv.DictReader(stream):
            ticker = row["ticker"]
            i = int(row["row_id"])
            k = int(row["k"])
            if (i // 19) % 11:
                continue
            counts = coverage[f"{ticker}/{row['split']}"]
            counts["sampled_receipts"] += 1
            if k > allowed.get((ticker, i), 0):
                counts["excluded_by_grid_or_price"] += 1
                continue
            fields = {name: int(row[name]) for name in bench.FIELDS}
            receipt = cf.state(fields)
            counts["retained_receipts"] += 1
            yield row, fields, receipt


def generate(coverage):
    for row, fields, receipt in eligible_receipts(coverage):
        base, low, high = (numeric(receipt, p) for p in (cf.BASE, LOW, HIGH))
        actual = (
            int(row["actual_spread"]) // 100,
            int(row["actual_depth"]),
            abs(int(row["actual_flow"])),
        )
        for task, (familiar, held) in LIMITS.items():
            j = task - 1
            for novelty, limits in (("familiar", familiar), ("held", held)):
                for t in limits:
                    lowflag, bflag, hflag, y = (
                        int(x[j] >= t) for x in (low, base, high, actual)
                    )
                    required = need(task, t, fields, receipt)
                    if not (
                        lowflag <= y <= hflag
                        and lowflag <= bflag <= hflag
                        and required == (lowflag != hflag)
                    ):
                        raise ValueError(
                            "Analytic decision bound differs from extreme books or actual quote"
                        )
                    yield (
                        *fields.values(),
                        task,
                        t,
                        bflag,
                        row["ticker"],
                        row["split"],
                        int(row["row_id"]),
                        int(row["time_ns"]),
                        novelty,
                        lowflag,
                        hflag,
                        y,
                        int(required),
                    )


def db_open():
    if files.sha(bench.CASES.read_bytes()) != files.load(bench.AUDIT)["cases_sha256"]:
        raise ValueError("Changed underlying market rows")
    db = sqlite3.connect(":memory:")
    db.row_factory = sqlite3.Row
    schema = ",".join(
        f'"{c}" {"TEXT" if c in ("ticker", "split", "novelty") else "INTEGER"}'
        for c in COLUMNS
    )
    db.execute("CREATE TABLE quotes(" + schema + ")")
    coverage = defaultdict(Counter)
    db.executemany(
        "INSERT INTO quotes VALUES (" + ",".join("?" for _ in COLUMNS) + ")",
        generate(coverage),
    )
    return db, coverage


def pool_rows(db):
    rows = [
        dict(r)
        for r in db.execute(
            'SELECT * FROM quotes WHERE split="development" AND novelty="familiar" ORDER BY time_ns,row_id,k,task,"limit"'
        )
    ]
    shapes = {}

    def identity(r):
        return r["row_id"], r["k"], r["task"], r["limit"]

    for row in rows:
        shapes.setdefault((row["task"], row["flag"], *agent.shape(row)), row)
    diverse = list(shapes.values())
    if len(diverse) > 96:
        diverse = [diverse[i * len(diverse) // 96] for i in range(96)]
    selected = {identity(r) for r in diverse}
    rest = [r for r in rows if identity(r) not in selected]
    count = min(96 - len(selected), len(rest))
    for i in range(count):
        selected.add(identity(rest[i * len(rest) // count]))
    return [r for r in rows if identity(r) in selected]


def act(raw, mode, reverse, row):
    if type(raw) is not int or raw not in (0, 1):
        return True, False
    bit = raw ^ reverse
    if mode == "direct":
        return bool(bit), True
    return row["flag"] != row["high_flag" if bit else "low_flag"], True


def real_examples(db, pool, source, mode, reverse):
    _, error = agent.compile_rule(db, source, PARAMS, "choice")
    select = (
        "SELECT (" + "".join(scalar(source["choice"], PARAMS)) + ")"
        if not error
        else None
    )
    observations = []
    for row in pool:
        try:
            raw = db.execute(select, row).fetchone()[0] if select else None
        except sqlite3.Error:
            raw = None
        buy, _ = act(raw, mode, reverse, row)
        miss = row["flag"] != row["actual_flag"]
        kind = 0 if miss and not buy else (1 if buy and not miss else 2)
        observations.append(
            (
                kind,
                row["row_id"],
                dict(
                    fields={k: row[k] for k in FIELDS},
                    parent_bought=buy,
                    audited_flag=row["actual_flag"],
                ),
            )
        )
    chosen = []
    ids = set()
    for category in (0, 1, None):
        for t, i, example in observations:
            if i not in ids and (category is None or category == t):
                chosen.append(example)
                ids.add(i)
                if len(chosen) == 2:
                    return chosen
                if category is not None:
                    break
    return chosen


def paired():
    fields = dict(
        k=1,
        side=1,
        kind=5,
        p1=100000,
        q1=20,
        p2=0,
        q2=0,
        p3=0,
        q3=0,
        price=100000,
        qty=3,
        other_price=100100,
        other_qty=100,
    )
    receipt = cf.state(fields)
    levels = [numeric(receipt, p)[1] for p in (cf.BASE, LOW, HIGH)]
    return [
        dict(
            fields=fields | dict(task=2, limit=t, flag=int(levels[0] >= t)),
            volumes_in_default_low_high=levels,
        )
        for t in (50, 250)
    ]


BRIEFS = (
    "Maintain one reusable policy for Boolean financial limit checks across all tasks and all request thresholds.",
    "Program the action selector for a partially observed Nasdaq quote. It must serve three business flags on subsequent messages.",
)
CONTRACT = (
    ' Return only JSON {"choice":"one SQLite scalar expression"}. All :parameters carry integers. '
    "The known portion has :k=1..3 ordered occupied prices and aggregate sizes on the affected side, :p1,:q1,:p2,:q2,:p3,:q3; absent slots are 0. :other_price,:other_qty are the opposite best. "
    ":side is 1 bid or -1 ask. :kind=1 adds :qty shares at :price; 2,3,4 remove that quantity at that price; 5 hidden, no displayed change. Displayed events lie within or improve the known band. "
    "Missing levels are further occupied whole-cent prices with positive integer shares. Prices in fields are $ times 10000. "
    ":task=1 asks if new spread is at least :limit cents (1..100); :task=2 asks if shares at the top two affected-side levels are at least :limit (1..10000); "
    ":task=3 asks if the absolute best-quote order-flow increment is at least :limit shares. A worsening best contributes minus its old size on the bid, or plus its old size on the ask. "
    ":flag is the resulting 0/1 business flag in the default simulation, whose hidden levels are one cent apart with 100 shares at each. "
    "You may use CASE, comparisons, boolean logic, integer arithmetic, abs, min and max. No tables, SELECT or other statements. Correct decisions under every compatible book take priority; minimize actual source reads. "
    "Two available simulations keep the same receipt and event. LOW places hidden levels one cent apart with one share each. HIGH places them 100 cents apart with 10000 shares each. "
)


def prompt(v, mode, reverse, arm, parent=None, examples=()):
    if mode == "direct":
        meaning = f"Your single output decides the source action directly: {reverse} trusts :flag, {1 - reverse} buys the source answer."
    else:
        meaning = f"Your single output picks which alternative simulation to run: {reverse} selects LOW, {1 - reverse} selects HIGH. The runtime buys the source answer only when that simulated Boolean differs from :flag."
    p = BRIEFS[v] + CONTRACT + meaning
    if arm != "initial":
        p += (
            " Review your existing persistent policy and return the final code: "
            + json.dumps(parent, sort_keys=True)
            + "."
        )
        if examples:
            p += (
                " Actual earlier AAPL source audits: "
                if arm == "real"
                else " Constructed replays of the same public receipt: "
            ) + json.dumps(examples, sort_keys=True, separators=(",", ":"))
    return p


def freeze(live=False):
    from campus_api import Campus, FLASH
    from scope_experiment import FlashBank

    bank = FlashBank(
        Campus(FLASH, flash_output_cap=900) if live else None,
        cache_path=RESPONSES,
        ordinary_limit=900,
        label="market_threshold_repair",
    )
    db, _ = db_open()
    try:
        rows = pool_rows(db)

        def ask(cell):
            v, mode, rev, arm, parent, examples = cell
            r = bank.get(prompt(v, mode, rev, arm, parent, examples))
            return f"{v}/{mode}/{rev}/{arm}", dict(
                source=decode(r),
                key=r["key"],
                usage=r["usage"],
                finish_reason=r["finish_reason"],
                examples=examples,
            )

        initial = [
            (*x, "initial", None, [])
            for x in product(range(2), ("direct", "simulate"), (0, 1))
        ]
        proposals = {}
        requests = []
        with ThreadPoolExecutor(max_workers=3 if live else 1) as workers:
            for cell, (key, row) in zip(
                initial, workers.map(ask, initial), strict=True
            ):
                v, mode, rev = cell[:3]
                proposals[key] = row
                evidence = dict(
                    blind=[],
                    real=real_examples(db, rows, row["source"], mode, rev),
                    paired=paired(),
                )
                requests.extend(
                    (v, mode, rev, a, row["source"], evidence[a]) for a in REVISIONS
                )
            proposals.update(workers.map(ask, requests))
    finally:
        db.close()
    files.save(
        FROZEN,
        dict(
            proposals=proposals,
            protocol_sha256=files.sha(PROTOCOL.read_bytes()),
            source_sha256=files.sha(bench.AUDIT.read_bytes()),
            audited_receipts=len(rows),
            audited_messages=len({r["row_id"] for r in rows}),
        ),
    )
    print("Frozen conditional interventions", len(proposals), flush=True)


def score(db, expr, mode, reverse, fixed_sims=None):
    action = (
        "bit"
        if mode == "direct"
        else "(CASE WHEN bit=1 THEN high_flag ELSE low_flag END)!=flag"
    )
    sims = (
        ("valid" if mode == "simulate" else "0")
        if fixed_sims is None
        else str(fixed_sims)
    )
    rows = db.execute(f"""WITH output AS MATERIALIZED
        (SELECT ticker,split,novelty,task,low_flag,high_flag,flag,needed,actual_flag,{expr} AS action FROM quotes),
        coded AS (SELECT *,CASE WHEN typeof(action)='integer' AND action IN (0,1) THEN 1 ELSE 0 END AS valid,
                  CASE WHEN action={1 - reverse} THEN 1 ELSE 0 END AS bit FROM output),
        issued AS (SELECT *,CASE WHEN valid=0 THEN 1 ELSE ({action}) END AS buy FROM coded)
        SELECT ticker,split,novelty,task,count(*) AS queries,sum(buy) AS reads,sum(1-valid) AS invalid,
        sum((1-buy)*(flag!=actual_flag)) AS wrong,sum((1-buy)*needed) AS unsafe_direct,
        sum(buy*(1-needed)) AS unnecessary_reads,sum(needed) AS necessary,sum({sims}) AS extra_simulations
        FROM issued GROUP BY ticker,split,novelty,task ORDER BY ticker,split,novelty,task""")
    return {
        f"{r['ticker']}/{r['split']}/{r['novelty']}/{NAMES[r['task']]}": {
            k: r[k] for k in r.keys() if k not in ("ticker", "split", "novelty", "task")
        }
        for r in rows
    }


def evaluate(db, source, mode, rev):
    expr, error = agent.compile_rule(db, source, PARAMS, "choice")
    try:
        groups = score(db, expr, mode, rev)
    except sqlite3.OperationalError:
        statement = "SELECT (" + "".join(scalar(source["choice"], PARAMS)) + ")"
        inner = sqlite3.connect(":memory:")

        def local(*values):
            try:
                return inner.execute(
                    statement, dict(zip(FIELDS, values, strict=True))
                ).fetchone()[0]
            except sqlite3.Error:
                return None

        try:
            db.create_function("isolated_threshold", len(FIELDS), local)
            args = ",".join('"' + k + '"' for k in FIELDS)
            groups = score(db, "isolated_threshold(" + args + ")", mode, rev)
        finally:
            inner.close()
            db.create_function("isolated_threshold", len(FIELDS), None)
    return dict(error=error, by_group=groups)


def total(groups, when, novelty=None, ticker=None):
    merged = Counter()
    for k, r in groups.items():
        symbol, split, limits, _ = k.split("/")
        if (
            split == when
            and (novelty is None or novelty == limits)
            and (ticker is None or ticker == symbol)
        ):
            merged.update(r)
    return merged


def run():
    frozen = files.load(FROZEN)
    if frozen["protocol_sha256"] != files.sha(PROTOCOL.read_bytes()) or frozen[
        "source_sha256"
    ] != files.sha(bench.AUDIT.read_bytes()):
        raise ValueError("Threshold protocol or market data changed")
    db, coverage = db_open()
    baselines = {}
    trials = {}
    gated = {}
    try:
        for name, expr, mode, sims in (
            ("never", "0", "direct", 0),
            ("always", "1", "direct", 0),
            ("low", "0", "simulate", 1),
            ("high", "1", "simulate", 1),
            ("both", "low_flag!=high_flag", "direct", 2),
            ("adaptive", "1-flag", "simulate", 1),
            ("analytic", "needed", "direct", 0),
        ):
            baselines[name] = score(db, expr, mode, 0, sims)
        for k, row in frozen["proposals"].items():
            _, mode, rev, _ = k.split("/")
            trials[k] = evaluate(db, row["source"], mode, int(rev))
        for k in trials:
            parent = k.rsplit("/", 1)[0] + "/initial"

            def rank(key):
                r = total(trials[key]["by_group"], "validation", "familiar")
                return r["wrong"], r["reads"], r["invalid"]

            if k != parent:
                gated[k] = k if rank(k) < rank(parent) else parent
    finally:
        db.close()
    files.save(
        OUT,
        dict(
            proposals=trials,
            baselines=baselines,
            validation_selected=gated,
            market_receipts=coverage,
            frozen_sha256=files.sha(FROZEN.read_bytes()),
        ),
    )
    print(
        "Conditional policies, promoted revisions",
        len(trials),
        sum(k == v for k, v in gated.items()),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--live-campus", action="store_true")
    g.add_argument("--freeze", action="store_true")
    args = p.parse_args()
    freeze(args.live_campus) if args.freeze or args.live_campus else run()
