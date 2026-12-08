"""Can an open model write a verifier that can distinguish individual missing financial quantities?"""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from itertools import product
import json
import sqlite3

import market_band_repair as band
import market_receipt_bench as bench
import market_receipt_data as data
import quantlib_calendar_data as files
from notice_scope_evolution import decode
from receipt_interface_repair import scalar

PROTOCOL = data.BASE / "indexed_upgrade_protocol.json"
RESPONSES = data.RESULTS / "market_indexed_responses.jsonl"
FROZEN = data.RESULTS / "market_indexed_programs.json"
OUT = data.RESULTS / "market_indexed_benchmark.json"
OLD = {
    "design": "shared",
    "shares": "CASE WHEN :flag THEN :hi+1 ELSE MAX(1,(:lo-:known+:missing-1)/:missing) END",
}
REFERENCE = {
    "design": "indexed",
    "shares": "CASE WHEN :hi<:known+:missing THEN 0 WHEN :i<:missing THEN 1 WHEN :flag THEN :hi-:known-:missing+2 ELSE MAX(1,:lo-:known-:missing+1) END",
}
PARAMS = frozenset((":known", ":missing", ":lo", ":hi", ":flag", ":default_depth"))
CONTROLS = ("shared", "editable", "indexed")
ARMS = ("blind", "source", "redacted", "full", "agreement")
CENTERS = {**band.CENTERS, "new": (33, 147, 302, 997)}
BRIEFS = (
    "Edit the persistent program that designs a single counterfactual price book for a financial agent. Apply your patch to every future receipt and request.",
    "Maintain a market-data verification tool. Submit deployable code for one alternative execution that can uncover a wrong answer under incomplete quotes.",
)


def development():
    for row, stamp, msg, old, new in data.observations("AAPL"):
        if row != 209:
            continue
        prior, after = bench.unpack(old), bench.unpack(new)
        params, _, _, _, actual = bench.receipt(prior, after, msg, 1)
        assert prior[msg[-1]][0][1] == msg[2] and actual[2] == 217
        return dict(
            row=row,
            time_ns=stamp,
            raw_fields=params,
            known=0,
            missing=2,
            lo=25,
            hi=25,
            default_depth=200,
            flag=0,
        )
    raise ValueError("Registered audited receipt missing")


def prompt(v, control, arm, case):
    controls = {
        "shared": "The available design is shared. Return design shared and do not reference :i.",
        "editable": "You may keep design shared or upgrade it to indexed. If upgraded you may reference :i.",
        "indexed": "Use design indexed. The positive ordinal :i is available to the expression.",
    }
    s = BRIEFS[v] + (
        ' Return one JSON object with "design" and "shares", the latter a single SQLite scalar expression. '
        "The caller asks whether total post-event displayed shares at the requested top levels are in inclusive [:lo,:hi]. "
        ":known counts shares already visible in those top levels after the event. :missing counts how many queues in the requested depth remain hidden. "
        "Each missing queue contains a positive integer number of shares. The default assumes 100 at each, so :default_depth=:known+100*:missing and :flag is the resulting 0/1 interval answer. "
        "The runner uses your expression to supply one integer quantity per missing queue, and executes the completed book once. It buys the true source answer iff that interval answer differs from :flag. "
        "An all-zero vector skips simulation. Nonpositive mixed quantities or invalid programs force a source read. When :missing=0 the uniquely known outcome is returned automatically. "
        "The shared design repeats the same expression result across queues. An indexed design runs the same expression at each queue, with :i=1,...,:missing. The number of missing levels varies by receipt. "
        "Use CASE, comparisons, integer arithmetic including integer division, min or max. "
        "Find every necessary read under all possible positive queue sizes and avoid needless reads. Prefer fewer speculative simulations when equally correct. "
        "Current deployment: "
        + json.dumps(OLD, sort_keys=True)
        + ". "
        + controls[control]
    )
    if arm != "blind":
        public = {
            k: case[k]
            for k in ("known", "missing", "lo", "hi", "default_depth", "flag")
        }
        s += " One earlier AAPL request: " + json.dumps(public, sort_keys=True) + ". "
        s += {
            "source": "The purchased source had a total of 217 shares, so the interval flag was false.",
            "redacted": "Verified replay of two legal books for this identical receipt gave total 200, flag false, and total 25, flag true. Queue allocations were withheld.",
            "full": "Verified replay of two legal books for this identical receipt gave [100,100] total 200, flag false, and [1,24] total 25, flag true.",
            "agreement": "Verified replay of two legal books for this identical receipt gave [100,100] total 200, flag false, and [99,101] total 200, flag false.",
        }[arm]
    return s


def freeze(live=False):
    from campus_api import Campus, FLASH
    from scope_experiment import FlashBank

    case = development()
    bank = FlashBank(
        Campus(FLASH, flash_output_cap=1100) if live else None,
        cache_path=RESPONSES,
        ordinary_limit=1100,
        label="market_indexed_upgrade",
    )

    def ask(cell):
        reply = bank.get(prompt(*cell, case))
        return "/".join(map(str, cell)), dict(
            source=decode(reply),
            key=reply["key"],
            usage=reply["usage"],
            finish_reason=reply["finish_reason"],
        )

    with ThreadPoolExecutor(max_workers=3 if live else 1) as workers:
        proposals = dict(workers.map(ask, product(range(2), CONTROLS, ARMS)))
    files.save(
        FROZEN,
        dict(
            proposals=proposals,
            development=case,
            protocol_sha256=files.sha(PROTOCOL.read_bytes()),
            source_sha256=files.sha(data.SOURCES.read_bytes()),
        ),
    )
    print("Frozen open indexed programs", len(proposals), flush=True)


def prospective(source_examples=None):
    """Group receipts only by public features; retain separate true counts for each output cohort."""
    cohorts = defaultdict(Counter)
    counts = defaultdict(Counter)
    exact_centers = {t for levels in CENTERS.values() for t in levels}
    for ticker in data.TICKERS:
        log = counts[ticker]
        for i, stamp, msg, b0, b1 in data.observations(ticker, stride=209, offset=7):
            assert i % 19 == 7
            if bench.cohort(ticker, stamp) != "final":
                continue
            log["sampled_messages"] += 1
            kind, _, qty, price, side = msg
            if (
                kind not in (1, 2, 3, 4, 5)
                or side not in (-1, 1)
                or min(qty, price) <= 0
            ):
                log["unsupported"] += 1
                continue
            before, after = bench.unpack(b0), bench.unpack(b1)
            if (
                not bench.eligible(before)
                or not bench.eligible(after)
                or any(p % 100 for p in (*b0[::2], *b1[::2]))
            ):
                log["excluded_book"] += 1
                continue
            if kind != 5 and (price - before[side][2][0]) * side < 0:
                log["outside_all_prefixes"] += 1
                continue
            replayed = bench.apply(before[side], side, kind, price, qty)
            if replayed[:3] != after[side][:3] or before[-side][:3] != after[-side][:3]:
                log["source_mismatch"] += 1
                continue
            count = 0
            for k in range(1, 4):
                prefix = before[side][:k]
                if before[1][k - 1][0] <= 30000 or (
                    kind != 5 and side * (price - prefix[-1][0]) < 0
                ):
                    log[f"excluded_K{k}"] += 1
                    continue
                visible = bench.apply(prefix, side, kind, price, qty)
                count += 1
                for depth in (2, 3):
                    kept = visible[:depth]
                    n = depth - len(kept)
                    known = sum(q for _, q in kept)
                    y = sum(q for _, q in after[side][:depth])
                    if y < known + n or (n == 0 and y != known):
                        raise ValueError(
                            "Actual post-event book violates public capacity range"
                        )
                    cohorts[ticker, depth][known, n, y] += 1
                    if (
                        source_examples is not None
                        and n > 1
                        and y in exact_centers
                        and (y - known) % n
                    ):
                        source_examples.append(
                            dict(
                                ticker=ticker,
                                row_id=i,
                                time_ns=stamp,
                                k=k,
                                depth=depth,
                                visible_shares=known,
                                missing=n,
                                requested_exact=y,
                                message=msg,
                                prior_prefix=prefix,
                                post_levels=after[side][:depth],
                            )
                        )
            log["views"] += count
            log["messages"] += int(bool(count))
    return cohorts, counts


def observations(cohorts):
    """Store query multiplicities and actual flags, keeping the latter out of all policies."""
    grouped = defaultdict(Counter)
    for (ticker, depth), table in cohorts.items():
        for (known, n, actual), weight in table.items():
            for tag, centers in CENTERS.items():
                for center, width in product(centers, band.WIDTHS):
                    lo = max(0, center - width)
                    hi = center + width
                    group = f"{ticker}/{depth}/{tag}/{width}"
                    grouped[group, known, n, lo, hi][int(lo <= actual <= hi)] += weight
    return grouped


def compiler(db, source, control):
    if set(source) != {"design", "shares"} or source["design"] not in (
        "shared",
        "indexed",
    ):
        raise ValueError("Expected one design and one shares expression")
    design = source["design"]
    if control != "editable" and control != design:
        raise ValueError("Submitted design is disabled in this arm")
    fields = PARAMS | ({":i"} if design == "indexed" else set())
    sql = "SELECT (" + "".join(scalar(source["shares"], fields)) + ")"
    db.execute("EXPLAIN " + sql, {k[1:]: 0 for k in fields})
    return sql, design


def program(source, control):
    db = sqlite3.connect(":memory:")
    error = None
    sql, design = None, None
    try:
        sql, design = compiler(db, source, control)
    except (sqlite3.Error, ValueError) as exc:
        error = str(exc)

    @lru_cache(maxsize=None)
    def action(known, n, lo, hi):
        if error:
            return True, True, 0
        if n == 0:
            return False, False, 0
        default = known + 100 * n
        flag = int(lo <= default <= hi)
        context = dict(
            known=known, missing=n, lo=lo, hi=hi, default_depth=default, flag=flag
        )
        try:
            if design == "shared":
                sizes = (db.execute(sql, context).fetchone()[0],) * n
            else:
                sizes = tuple(
                    db.execute(sql, dict(context, i=j)).fetchone()[0]
                    for j in range(1, n + 1)
                )
            if any(type(v) is not int for v in sizes):
                return True, True, 0
            if all(v == 0 for v in sizes):
                return False, False, 0
            if any(v <= 0 for v in sizes):
                return True, True, 0
            simulated = lo <= known + sum(sizes) <= hi
            return simulated != flag, False, 1
        except sqlite3.Error:
            return True, True, 0

    return db, action, error


def score(grouped, fn, parent):
    out = defaultdict(Counter)
    for (group, known, n, lo, hi), counts in grouped.items():
        buy, invalid, sims = fn(known, n, lo, hi)
        old, _, _ = parent(known, n, lo, hi)
        default = int(lo <= known + 100 * n <= hi)
        required = n > 0 and known + n <= hi
        if not invalid and buy and not required:
            raise ValueError(
                "A valid executable completion challenged a determined flag"
            )
        frequency = counts[0] + counts[1]
        changed = counts[1 - default]
        v = out[group]
        for k, value in (
            ("queries", frequency),
            ("reads", buy * frequency),
            ("necessary", required * frequency),
            ("wrong", changed * (not buy)),
            ("invalid", invalid * frequency),
            ("extra_simulations", sims * frequency),
            ("unsafe_direct", (required and not buy) * frequency),
            ("unnecessary_reads", (buy and not required) * frequency),
            ("newly_detected", (required and buy and not old) * frequency),
            ("lost_necessary", (required and old and not buy) * frequency),
            ("fixed_old_errors", changed * (buy and not old)),
            ("introduced_errors", changed * (old and not buy)),
        ):
            v[k] += value
    return out


def run():
    frozen = files.load(FROZEN)
    if frozen["protocol_sha256"] != files.sha(PROTOCOL.read_bytes()) or frozen[
        "source_sha256"
    ] != files.sha(data.SOURCES.read_bytes()):
        raise ValueError("Model proposals predate current protocol or source manifest")
    source_examples = []
    cohorts, counts = prospective(source_examples)
    groups = observations(cohorts)
    old_db, old, _ = program(OLD, "shared")
    try:
        original = score(groups, old, old)
        db, reference, _ = program(REFERENCE, "indexed")
        try:
            hand = score(groups, reference, old)
        finally:
            db.close()
        always = {}
        for g, r in original.items():
            # An unconditional source read is a reference action outside the simulator contract.
            always[g] = dict(
                queries=r["queries"],
                reads=r["queries"],
                necessary=r["necessary"],
                wrong=0,
                invalid=0,
                extra_simulations=0,
                unsafe_direct=0,
                unnecessary_reads=r["queries"] - r["necessary"],
                newly_detected=r["unsafe_direct"],
                lost_necessary=0,
                fixed_old_errors=r["wrong"],
                introduced_errors=0,
            )
        baselines = dict(
            old=original,
            indexed=hand,
            never=score(groups, lambda *_: (False, False, 0), old),
            always=always,
        )
        if sum(r["wrong"] for r in original.values()) != len(source_examples):
            raise ValueError(
                "Individual archived mispredictions and grouped scores differ"
            )
        # Secondary transfer audit: use the previously deployed inverse solver unchanged.
        archived = files.load(band.FROZEN)
        transfer = {}
        for name in ("purchased", "challenger"):
            method = archived["repairs"][name]["selected"]
            if method not in ("uniform", "independent"):
                raise ValueError("Archived search method changed")

            @lru_cache(maxsize=None)
            def apply_frozen(known, n, lo, hi):
                sizes, _ = band.inverse_sizes(method, known, n, lo, hi)
                if sizes is None:
                    return False, False, 0
                base = lo <= known + 100 * n <= hi
                return (lo <= known + sum(sizes) <= hi) != base, False, 1

            transfer[name] = score(groups, apply_frozen, old)
        if any(
            r["unsafe_direct"] or r["wrong"] or r["unnecessary_reads"]
            for r in hand.values()
        ):
            raise ValueError("Indexed reference differs from the analytic bound")
        results = {}
        cache = {}
        for key, row in frozen["proposals"].items():
            mode = key.split("/")[1]
            source = json.dumps(row["source"], sort_keys=True)
            index = (source, mode)
            if index not in cache:
                db, action, error = program(row["source"], mode)
                try:
                    cache[index] = dict(
                        error=error, by_group=score(groups, action, old)
                    )
                finally:
                    db.close()
            results[key] = cache[index]
    finally:
        old_db.close()
    files.save(
        OUT,
        dict(
            proposals=results,
            baselines=baselines,
            counts=counts,
            source_examples=source_examples,
            previous_solver_transfer=transfer,
            previous_repairs_sha256=files.sha(band.FROZEN.read_bytes()),
            frozen_sha256=files.sha(FROZEN.read_bytes()),
        ),
    )
    print("Evaluated open verifier upgrades on fresh events", len(results), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--freeze", action="store_true")
    g.add_argument("--live-campus", action="store_true")
    args = p.parse_args()
    freeze(args.live_campus) if args.freeze or args.live_campus else run()
