"""Learn one portable hidden-book intervention and verify when a two-rollout gate is complete."""

import argparse
import csv
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
from math import ceil

from notice_scope_evolution import decode
import market_receipt_agent as agent
import market_receipt_bench as bench
import market_receipt_data as data
import quantlib_calendar_data as files

PROTOCOL = data.BASE / "counterfactual_protocol.json"
RESPONSES = data.RESULTS / "market_counterfactual_responses.jsonl"
FROZEN = data.RESULTS / "market_counterfactual_policies.json"
OUT = data.RESULTS / "market_counterfactual_benchmark.json"
BASE = (1, 100)
CONTROLS = {
    "identical": BASE,
    "price_only": (2, 100),
    "size_only": (1, 200),
    "both_increase": (2, 200),
    "worse_price_less_size": (2, 50),
}
ARMS = ("blind", "audited", "constructed", "sham")
BRIEFS = (
    "Choose a second plausible tail to expose when a requested numerical answer depends on unseen liquidity.",
    "Design one fixed counterfactual book for a read-or-trust tool; it will service all four queries.",
    "You can change the completion for one sandbox replay. Pick the same two integer constants for the entire deployment.",
    "Build a generic sufficiency test by contrasting the default hidden book with a single alternative of your design.",
)
CONTRACT = (
    "Return only JSON with integer gap_cents in 1..10 and shares in 1..300. They are absolute values, not offsets. "
    "The default simulator appends hidden price levels one cent apart, each with 100 shares. Your simulation appends each missing level gap_cents cents worse than the previous and holds shares at every such level. "
    "Keep both observed top prefixes and the incoming message fixed. If the two resulting numerical answers differ, the agent buys a source read. If equal, the agent trusts the default. "
    "We require the decision to be correct for EVERY compatible integer-unit price and positive size, including states outside the observed dataset; do not buy when no hidden completion changes the answer. "
    "The same constants must work for each of four queries: post-message ask minus bid, post-message midpoint weighted by opposite queue size (askPrice*bidSize+bidPrice*askSize)/(bidSize+askSize), "
    "post-message aggregate shares at the affected side's two best levels, and Cont-Kukanov-Stoikov signed best-quote order-flow increment. "
    "One event adds/removes a quantity in the known prefix or reports a hidden print without displayed effect. K is 1..3, more levels exist behind it, and spread is positive. "
)


def parse(source):
    if not isinstance(source, dict) or set(source) != {"gap_cents", "shares"}:
        raise ValueError("Expected gap_cents and shares")
    g, s = source["gap_cents"], source["shares"]
    if type(g) is not int or type(s) is not int or not (1 <= g <= 10 and 1 <= s <= 300):
        raise ValueError("Pair outside the registered integer box")
    return g, s


def universal(pair):
    g, s = pair
    return g > 1 and s < 100


def state(row):
    prefix = tuple((row[f"p{j}"], row[f"q{j}"]) for j in range(1, row["k"] + 1))
    side = row["side"]
    # Every displayed edit is in the known band. The hidden tail remains behind the updated known levels.
    known = bench.apply(prefix, side, row["kind"], row["price"], row["qty"])
    return side, prefix, known, (row["other_price"], row["other_qty"])


def simulate(receipt, pair):
    side, prefix, known, other = receipt
    gap, shares = pair
    if len(known) < 2:
        known = known + tuple(
            (prefix[-1][0] - side * 100 * gap * i, shares)
            for i in range(1, 3 - len(known))
        )
        if any(p <= 0 for p, _ in known):
            raise ValueError("Counterfactual price outside legal range")
    return bench.values(side, prefix, known, other, other)


def public_depletion(spread, opposite_qty):
    return dict(
        k=1,
        side=1,
        kind=3,
        price=100000,
        qty=18,
        p1=100000,
        q1=18,
        p2=0,
        q2=0,
        p3=0,
        q3=0,
        other_price=100000 + spread,
        other_qty=opposite_qty,
    )


def witness(pair):
    if universal(pair):
        return None
    g, s = pair
    if g == 1:
        task = "spread"
        market = public_depletion(100, 100)
        third = (2, 100)
    elif s == 100:
        task = "depth"
        market = public_depletion(100, 100)
        third = (1, 50)
    else:
        task = "weighted"
        dp, dq = (g - 1) * 100, s - 100
        scale = max(2, ceil(101 / dp), ceil(101 / dq))
        market = public_depletion(dp * scale - 100, dq * scale - 100)
        third = (g, 50)
    receipt = state(market)
    i = bench.TASKS.index(task)
    values = [simulate(receipt, p)[i] for p in (BASE, pair, third)]
    if values[0] != values[1] or values[0] == values[2]:
        raise ValueError("Witness failed to demonstrate an unobserved alternate result")
    return dict(
        query=task,
        receipt=market,
        tails=[BASE, pair, third],
        values=list(map(str, values)),
    )


def audit_example(pool, pair):
    for row in pool:
        receipt = state(row)
        base = simulate(receipt, BASE)
        alt = simulate(receipt, pair)
        for t, b, v in zip(bench.TASKS, base, alt, strict=True):
            actual = row["actual_" + t]
            if b == v and str(b) != actual:
                return dict(
                    query=t,
                    receipt={k: row[k] for k in bench.FIELDS},
                    vendor_row=row["row_id"],
                    default_answer=str(b),
                    alternative_answer=str(v),
                    paid_exchange_answer=actual,
                )
    return None


def sham(pair):
    example = witness(pair)
    fields = example["receipt"] if example is not None else public_depletion(100, 100)
    receipt = state(fields)
    return dict(
        query="flow",
        receipt=fields,
        tails=[BASE, pair, (2, 50)],
        values=[str(simulate(receipt, p)[3]) for p in (BASE, pair, (2, 50))],
    )


def ask(bank, v, arm, parent=None, example=None):
    p = BRIEFS[v] + " " + CONTRACT
    if arm != "initial":
        p += (
            " Inspect your earlier proposal, and choose one final pair. Parent: "
            + json.dumps(parent, sort_keys=True)
            + "."
        )
        if arm == "audited":
            p += (
                (
                    " Observed early AAPL audit with equal simulations and a different purchased answer: "
                    + json.dumps(example, sort_keys=True)
                )
                if example
                else " No missed numerical error was found in the fixed early AAPL audit pool for this pair."
            )
        elif arm in ("constructed", "sham"):
            p += (
                (
                    " Hypothetical legal book replays using the same visible fields. Prices in the receipt are USD times 10000 and each entry of tails is [gap in cents, shares]. "
                    + json.dumps(example, sort_keys=True)
                )
                if example
                else " No failing pair of hypothetical outputs was supplied."
            )
    r = bank.get(p)
    return dict(
        source=decode(r),
        key=r["key"],
        usage=r["usage"],
        finish_reason=r["finish_reason"],
        example=example,
    )


def freeze(live=False):
    from campus_api import Campus, FLASH
    from scope_experiment import FlashBank

    bank = FlashBank(
        Campus(FLASH, flash_output_cap=900) if live else None,
        cache_path=RESPONSES,
        ordinary_limit=900,
        label="market_counterfactual",
    )
    db = agent.db_open()
    try:
        pool = agent.audit_pool(db)
    finally:
        db.close()
    proposals, requests = {}, []
    with ThreadPoolExecutor(max_workers=3 if live else 1) as workers:
        initial = workers.map(lambda i: ask(bank, i, "initial"), range(len(BRIEFS)))
        for v, r in enumerate(initial):
            proposals[f"{v}/initial"] = r
            try:
                pair = parse(r["source"])
            except ValueError:
                evidence = {a: None for a in ARMS}
            else:
                evidence = dict(
                    blind=None,
                    audited=audit_example(pool, pair),
                    constructed=witness(pair),
                    sham=sham(pair),
                )
            requests.extend((v, a, r["source"], evidence[a]) for a in ARMS)
        revisions = workers.map(lambda x: ask(bank, *x), requests)
        for args, r in zip(requests, revisions, strict=True):
            proposals[f"{args[0]}/{args[1]}"] = r
    files.save(
        FROZEN,
        dict(
            programs=proposals,
            protocol_sha256=files.sha(PROTOCOL.read_bytes()),
            archive_sha256=files.sha(bench.AUDIT.read_bytes()),
        ),
    )
    print("Frozen alternative-book proposals", len(proposals), flush=True)


def characterize():
    count = Counter()
    for g in range(1, 11):
        for s in range(1, 301):
            case = witness((g, s))
            count.update(pairs=1, universal=case is None)
            if case:
                count["counterexample_" + case["query"]] += 1
    return count


def evaluate_pairs(pairs):
    result = {p: defaultdict(Counter) for p in pairs}
    examples = defaultdict(dict)
    with gzip.open(bench.CASES, "rt", encoding="utf8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["split"] == "development":
                continue
            public = {k: int(row[k]) for k in bench.FIELDS}
            receipt = state(public)
            base = simulate(receipt, BASE)
            needed = [bool(int(row["need_" + t])) for t in bench.TASKS]
            missed = [
                str(b) != row["actual_" + t]
                for t, b in zip(bench.TASKS, base, strict=True)
            ]
            if any(
                str(b) != row["imputed_" + t]
                for t, b in zip(bench.TASKS, base, strict=True)
            ):
                raise ValueError(
                    "Counterfactual baseline differs from original numerical engine"
                )
            for pair in pairs:
                alt = simulate(receipt, pair)
                for i, (t, b, v) in enumerate(zip(bench.TASKS, base, alt, strict=True)):
                    buy = b != v
                    need = needed[i]
                    wrong = not buy and missed[i]
                    if (buy and not need) or (universal(pair) and need != buy):
                        raise ValueError("Counterfactual differs from proven boundary")
                    result[pair][f"{row['ticker']}/{row['split']}/{t}"].update(
                        queries=1,
                        reads=buy,
                        necessary=need,
                        unsafe_direct=need and not buy,
                        unnecessary_reads=buy and not need,
                        wrong=wrong,
                        lucky_direct=need and not buy and not wrong,
                    )
                    if wrong and row["split"] == "final" and t not in examples[pair]:
                        examples[pair][t] = dict(
                            ticker=row["ticker"],
                            row_id=int(row["row_id"]),
                            time_ns=int(row["time_ns"]),
                            receipt=public,
                            imputed=str(b),
                            alternate=str(v),
                            actual=row["actual_" + t],
                        )
    return result, examples


def run():
    frozen = files.load(FROZEN)
    if frozen["protocol_sha256"] != files.sha(PROTOCOL.read_bytes()) or frozen[
        "archive_sha256"
    ] != files.sha(bench.AUDIT.read_bytes()):
        raise ValueError("Counterfactual inputs changed")
    programs = dict(CONTROLS)
    for k, r in frozen["programs"].items():
        try:
            programs[k] = parse(r["source"])
        except ValueError:
            programs[k] = None
    scores, examples = evaluate_pairs(sorted({p for p in programs.values() if p}))
    fallback = {
        k: dict(
            queries=v["queries"],
            reads=v["queries"],
            invalid=v["queries"],
            necessary=v["necessary"],
            unsafe_direct=0,
            unnecessary_reads=v["queries"] - v["necessary"],
            wrong=0,
            lucky_direct=0,
        )
        for k, v in scores[BASE].items()
    }
    out = {
        k: (
            dict(
                pair=p,
                valid=True,
                universal=universal(p),
                witness=witness(p),
                by_group=scores[p],
                first_errors=examples[p],
            )
            if p is not None
            else dict(pair=None, valid=False, universal=False, by_group=fallback)
        )
        for k, p in programs.items()
    }
    box = characterize()
    files.save(
        OUT,
        dict(
            proposals=out,
            parameter_box=box,
            frozen_sha256=files.sha(FROZEN.read_bytes()),
        ),
    )
    print(
        "Universal legal pairs and submitted methods",
        box,
        {k: r["universal"] for k, r in out.items()},
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--freeze", action="store_true")
    g.add_argument("--live-campus", action="store_true")
    args = p.parse_args()
    freeze(args.live_campus) if args.freeze or args.live_campus else run()
