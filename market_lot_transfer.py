"""Deploy frozen quote verifiers across an exchange's historical minimum-quantity change."""

from collections import Counter
import sqlite3

import market_indexed_upgrade as upgrade
import market_lot_data as feed
from receipt_interface_repair import scalar

OUT = feed.data.RESULTS / "market_lot_transfer_benchmark.json"
CENTERS = (1000, 1001, 10000, 10001, 100000, 100001, 1000000, 1000001)
WIDTHS = (0, 5, 125)


def bounds(known, n, lo, hi, unit):
    # Anchor at the visible quantity so that even a counterfactual unit leaves already seen queues intact.
    lower = (lo - known + unit - 1) // unit
    upper = (hi - known) // unit
    return n > 0 and max(n, lower) <= upper


def cases(day, coverage, examples, observe=None):
    true_unit = feed.unit(day)
    last = None
    previous = None
    for minute, stamp, quantities in feed.minutes(day, coverage):
        if observe is not None:
            observe(minute, stamp, quantities[0][0], quantities[1][0])
        for side, levels in enumerate(quantities):
            for k in (1, 2):
                known = sum(levels[:k])
                for depth in (2, 3, 4):
                    missing = depth - k
                    actual = sum(levels[:depth])
                    requests = [("fixed", c) for c in CENTERS]
                    if last == minute - 1:
                        requests.append(("lagged", sum(previous[side][k:depth])))
                    for family, center in requests:
                        for w in WIDTHS:
                            lo = known + max(0, center - w)
                            hi = known + center + w
                            default = int(lo <= known + 100 * missing <= hi)
                            truth = int(lo <= actual <= hi)
                            needed = bounds(known, missing, lo, hi, true_unit)
                            if not needed and default != truth:
                                raise ValueError(
                                    "Source answer violates the announced exchange quantity lattice"
                                )
                            raw_needs = bounds(known, missing, lo, hi, 1)
                            coarse_needs = bounds(known, missing, lo, hi, 100)
                            label = None
                            if not needed and raw_needs:
                                label = f"{day}/{family}/raw_redundant"
                            if needed and not coarse_needs and truth != default:
                                label = f"{day}/{family}/coarse_error"
                            if label is not None and label not in examples:
                                examples[label] = dict(
                                    day=day,
                                    local_microseconds=stamp,
                                    minute=minute,
                                    side=("bid", "ask")[side],
                                    published_levels=levels,
                                    k=k,
                                    depth=depth,
                                    lower=lo,
                                    upper=hi,
                                    actual=actual,
                                    default=known + 100 * missing,
                                    exchange_lot=true_unit,
                                )
                            yield (
                                family + "/" + str(depth),
                                known,
                                missing,
                                lo,
                                hi,
                                default,
                                truth,
                                int(needed),
                                int(actual < lo),
                                int(actual > hi),
                            )
        last = minute
        previous = quantities


def normalized(db, unit):
    db.execute("DROP TABLE IF EXISTS normal")
    db.execute(f"""CREATE TEMP TABLE normal AS SELECT grp,k/{unit} AS b,n,
        k/{unit}+(lo-k+{unit}-1)/{unit} AS l,k/{unit}+(hi-k)/{unit} AS h,
        k/{unit}+{100 // unit}*n AS d,flag,truth,needed,below,above FROM raw""")


def score(db, source, control, assumed, actual_unit):
    error = None
    try:
        _, design = upgrade.compiler(db, source, control)
        allowed = upgrade.PARAMS | ({":i"} if design == "indexed" else set())
        parts = scalar(source["shares"], allowed)
        mapped = {
            ":known": "b",
            ":missing": "n",
            ":lo": "l",
            ":hi": "h",
            ":default_depth": "d",
            ":flag": "flag",
        }

        def expr(i):
            return "".join(
                str(i) if token == ":i" else mapped.get(token, token) for token in parts
            )

        # Infer the hidden vector in units of the submitted simulator. No oracle feeds the submitted code.
        expressions = ",".join(
            f"CASE WHEN l<=h AND n>={i} THEN ({expr(i)}) ELSE 0 END AS s{i}"
            for i in (1, 2, 3)
        )
    except (sqlite3.Error, ValueError) as exc:
        error = str(exc)
        expressions = "0 AS s1,0 AS s2,0 AS s3"
    checks = " AND ".join(
        f"(n<{i} OR (typeof(s{i})='integer' AND s{i}>0))" for i in (1, 2, 3)
    )
    zeros = " AND ".join(f"(typeof(s{i})='integer' AND s{i}=0)" for i in (1, 2, 3))
    incompatible = " OR ".join(f"s{i}*{assumed}%{actual_unit}!=0" for i in (1, 2, 3))
    invalid = (
        "(l<=h)" if error else f"(l<=h AND n>0 AND NOT ({zeros}) AND NOT ({checks}))"
    )
    sql = f"""WITH submitted AS MATERIALIZED (SELECT *,{expressions} FROM normal),
        checked AS MATERIALIZED (SELECT *,{invalid} AS invalid,({zeros}) AS skip FROM submitted),
        run AS (SELECT *, (l<=h AND n>0 AND NOT invalid AND NOT skip) AS sim,
        ((b+s1+s2+s3 BETWEEN l AND h)!=flag) AS diff,({incompatible}) AS illegal FROM checked),
        decision AS (SELECT *, (invalid OR (sim AND diff)) AS buy FROM run)
        SELECT grp,count(*) AS queries,sum(needed) AS necessary,sum(truth) AS true_answers,
        sum(buy) AS reads,sum(NOT buy AND truth!=flag) AS wrong,sum(NOT buy AND needed) AS unsafe_direct,
        sum(buy AND NOT needed) AS unnecessary_reads,sum(invalid) AS invalid,sum(sim) AS extra_simulations,
        sum(sim AND illegal) AS physically_illegal_proposals,sum(buy AND sim AND illegal) AS reads_with_illegal_witness,
        sum(l>h) AS empty_normalized_intervals,sum(d<l) AS default_below_band,
        sum(d>h) AS default_above_band,sum(flag) AS default_inside_band,
        sum(below) AS actual_below_band,sum(above) AS actual_above_band FROM decision GROUP BY grp"""
    return dict(
        error=error,
        by_group={
            r["grp"]: {c: r[c] for c in r.keys() if c != "grp"} for r in db.execute(sql)
        },
    )


def catalog():
    candidates = {
        "old": (upgrade.OLD, "shared"),
        "reference": (upgrade.REFERENCE, "indexed"),
    }
    for key, row in feed.files.load(upgrade.FROZEN)["proposals"].items():
        candidates[key] = (row["source"], key.split("/")[1])
    # Collapse equal executable programs, after enforcing the registered design capabilities.
    db = sqlite3.connect(":memory:")
    ids = {}
    aliases = {}
    programs = {}
    try:
        for name, (source, control) in candidates.items():
            try:
                sql, design = upgrade.compiler(db, source, control)
                signature = (sql, design)
            except (sqlite3.Error, ValueError):
                signature = ("invalid",)
            if signature not in ids:
                ident = f"program_{len(ids)}"
                ids[signature] = ident
                programs[ident] = (source, control)
            aliases[name] = ids[signature]
    finally:
        db.close()
    return programs, aliases


def evaluate(programs, reference=None, verbose=False):
    scores = {}
    coverage = {}
    examples = {}
    for day in feed.DATES:
        db = sqlite3.connect(":memory:")
        db.row_factory = sqlite3.Row
        counter = Counter()
        try:
            db.execute("PRAGMA temp_store=MEMORY")
            db.execute(
                "CREATE TABLE raw(grp TEXT,k INTEGER,n INTEGER,lo INTEGER,hi INTEGER,flag INTEGER,truth INTEGER,needed INTEGER,below INTEGER,above INTEGER)"
            )
            db.executemany(
                "INSERT INTO raw VALUES(?,?,?,?,?,?,?,?,?,?)",
                cases(day, counter, examples),
            )
            if not counter["sampled_minutes"]:
                raise ValueError("No eligible market snapshots")
            for unit in (1, 100):
                normalized(db, unit)
                for ident, (source, control) in programs.items():
                    result = score(db, source, control, unit, feed.unit(day))
                    scores[f"{day}/{unit}/{ident}"] = result
                    if unit == feed.unit(day) and ident == reference:
                        if any(
                            v["wrong"]
                            or v["unsafe_direct"]
                            or v["unnecessary_reads"]
                            or v["physically_illegal_proposals"]
                            for v in result["by_group"].values()
                        ):
                            raise ValueError(
                                "Adapted indexed verifier and legal lattice disagree"
                            )
            coverage[day] = dict(counter)
            if verbose:
                print(day, counter["sampled_minutes"], "minutes", flush=True)
        finally:
            db.close()
    return dict(coverage=coverage, scores=scores, examples=examples)


def run():
    programs, names = catalog()
    result = evaluate(programs, names["reference"], verbose=True)
    feed.files.save(
        OUT,
        dict(
            **result,
            programs=programs,
            aliases=names,
            protocol_sha256=feed.files.sha(feed.PROTOCOL.read_bytes()),
            source_manifest_sha256=feed.files.sha(feed.SOURCES.read_bytes()),
            model_programs_sha256=feed.files.sha(upgrade.FROZEN.read_bytes()),
        ),
    )


if __name__ == "__main__":
    run()
