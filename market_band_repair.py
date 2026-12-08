"""Repair a depth verifier using executable counterexamples to bounded financial queries."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import product

import market_receipt_bench as bench
import market_receipt_data as data
import market_thresholds as thresholds
import quantlib_calendar_data as files

PROTOCOL = data.BASE / "band_protocol.json"
WITNESS_PROTOCOL = data.BASE / "band_witness_protocol.json"
FROZEN = data.RESULTS / "market_band_repairs.json"
OUT = data.RESULTS / "market_band_benchmark.json"
CENTERS = {"familiar": (25, 50, 100, 250, 500), "held": (75, 151, 375, 1001, 5001)}
WIDTHS = (0, 5, 25)
METHODS = ("default", "extremes", "uniform", "independent")
GRID = (1, 2, 17, 100, 211)


@dataclass
class Book:
    ticker: str
    split: str
    row: int
    time: int
    fields: dict
    receipt: tuple
    actual: int


def load_books():
    if files.sha(bench.CASES.read_bytes()) != files.load(bench.AUDIT)["cases_sha256"]:
        raise ValueError("Market source rows differ from the registered archive")
    coverage = defaultdict(Counter)
    return [
        Book(
            row["ticker"],
            row["split"],
            int(row["row_id"]),
            int(row["time_ns"]),
            fields,
            receipt,
            int(row["actual_depth"]),
        )
        for row, fields, receipt in thresholds.eligible_receipts(coverage)
    ]


def bands(novelty=None):
    for group, grid in CENTERS.items():
        if novelty is None or group == novelty:
            for center, width in product(grid, WIDTHS):
                yield group, center, width, max(0, center - width), center + width


def shape(receipt):
    top = receipt[2][:2]
    return sum(q for _, q in top), 2 - len(top)


def simulate(receipt, sizes):
    side, prefix, known, other = receipt
    tail = tuple((prefix[-1][0] - 100 * side * j, s) for j, s in enumerate(sizes, 1))
    return bench.values(side, prefix, known + tail, other, other)[2]


def checked_depth(book, sizes):
    """Validate the proposed book before applying the event to the entire old book."""
    f = book.fields
    side, prefix, _, other = book.receipt
    if any(type(s) is not int or s <= 0 for s in sizes):
        raise ValueError("Hidden levels require positive integer shares")
    tail = tuple((prefix[-1][0] - (j + 1) * side * 100, q) for j, q in enumerate(sizes))
    old = prefix + tail
    if any(p <= 0 for p, _ in old) or any(
        side * (a[0] - b[0]) <= 0 for a, b in zip(old, old[1:])
    ):
        raise ValueError("Illegal price ordering in proposed book")
    if side * (other[0] - old[0][0]) <= 0:
        raise ValueError("Crossed market")
    after = bench.apply(old, side, f["kind"], f["price"], f["qty"])
    return bench.values(side, old, after, other, other)[2]


def inverse_sizes(method, known, missing, lo, hi):
    if missing == 0:
        return None, 0
    step = missing if method == "uniform" else 1
    minimum = known + missing
    base = known + missing * 100
    ranges = ((0, lo - 1), (hi + 1, None)) if lo <= base <= hi else ((lo, hi),)
    possible = []
    for left, right in ranges:
        first = minimum + step * max(0, (left - minimum + step - 1) // step)
        if right is not None and first > right:
            continue
        last = base if right is None else min(base, right - (right - minimum) % step)
        possible.append(max(first, last))
    if not possible:
        return None, len(ranges)
    target = min(possible, key=lambda x: (abs(x - base), x))
    rest = target - known
    if method == "uniform":
        return (rest // missing,) * missing, len(ranges)
    return (1,) * (missing - 1) + (rest - missing + 1,), len(ranges)


def decide(method, receipt, lo, hi):
    """Return an executable counterexample, search intervals tried, and simulated books."""
    known, missing = shape(receipt)
    base_flag = lo <= known + 100 * missing <= hi
    if method == "default":
        return None, 0, 0
    if method == "extremes":
        sizes = [(1,) * missing, (10000,) * missing]
        attempts = 2
    else:
        pair, attempts = inverse_sizes(method, known, missing, lo, hi)
        sizes = [] if pair is None else [pair]
    witness = None
    for pair in sizes:
        if (lo <= simulate(receipt, pair) <= hi) != base_flag and witness is None:
            witness = pair
    if method != "extremes" and sizes and witness is None:
        raise ValueError("Proposed solution did not change the interval answer")
    return witness, attempts, len(sizes)


def evidence(kind, menu, book, lo, hi, base, cost):
    if kind == "purchased":
        return (
            {"source_depth": book.actual} if (lo <= book.actual <= hi) != base else None
        )
    if kind == "grid":
        missing = shape(book.receipt)[1]
        pairs = product(GRID, repeat=missing)
    else:

        def proposals():
            for method in menu[1:]:
                w, attempts, sims = decide(method, book.receipt, lo, hi)
                cost["challenger_search_intervals"] += attempts
                cost["challenger_simulations"] += sims
                if w is not None:
                    yield w

        pairs = proposals()
    for pair in pairs:
        depth = checked_depth(book, pair)
        cost["validated_book_executions"] += 1
        if (lo <= depth <= hi) != base:
            return {"hidden_sizes": pair, "replayed_depth": depth}
    return None


def learn(books, kind, menu=METHODS):
    trials = [
        (book, c, w, lo, hi) for book in books for _, c, w, lo, hi in bands("familiar")
    ]
    current = 0
    facts, trace = [], []
    inspected, bought_views, bought_messages = set(), set(), set()
    cost = Counter()
    while True:
        failure = None
        for ix, (book, c, width, lo, hi) in enumerate(trials):
            inspected.add(ix)
            cost["decision_inspections"] += 1
            counter, attempts, sims = decide(menu[current], book.receipt, lo, hi)
            cost["parent_search_intervals"] += attempts
            cost["parent_simulations"] += sims
            if counter is not None:
                continue
            known, missing = shape(book.receipt)
            base_depth = known + 100 * missing
            if kind == "purchased":
                bought_views.add((book.row, book.fields["k"]))
                bought_messages.add(book.row)
            example = evidence(kind, menu, book, lo, hi, lo <= base_depth <= hi, cost)
            if example is not None:
                facts.append((book.receipt, lo, hi))
                failure = dict(
                    ticker=book.ticker,
                    row=book.row,
                    time_ns=book.time,
                    k=book.fields["k"],
                    center=c,
                    half_width=width,
                    default_depth=base_depth,
                    **example,
                )
                break
        if failure is None:
            break
        old = current
        for candidate in range(current + 1, len(menu)):
            for receipt, lo, hi in facts:
                counter, attempts, sims = decide(menu[candidate], receipt, lo, hi)
                cost["selection_search_intervals"] += attempts
                cost["selection_simulations"] += sims
                if counter is None:
                    break
            else:
                current = candidate
                break
        trace.append(
            dict(
                parent=menu[old],
                accepted=menu[current] if current != old else None,
                evidence=failure,
            )
        )
        if current == old:
            break
    return dict(
        selected=menu[current],
        feedback=trace,
        cost=dict(cost),
        unique_decisions_inspected=len(inspected),
        paid_receipt_views=len(bought_views),
        paid_source_messages=len(bought_messages),
        available_decisions=len(trials),
    )


def freeze(books):
    development = sorted(
        (b for b in books if b.ticker == "AAPL" and b.split == "development"),
        key=lambda b: (b.time, b.row, b.fields["k"]),
    )
    repairs = {
        name: learn(development, name) for name in ("purchased", "grid", "challenger")
    }
    repairs["uniform_challenger"] = learn(development, "challenger", METHODS[:-1])
    repairs["zero"] = {"selected": METHODS[0], "feedback": []}
    files.save(
        FROZEN,
        dict(
            protocols=protocol_hashes(),
            repairs=repairs,
            development_views=len(development),
            development_messages=len({b.row for b in development}),
        ),
    )


def protocol_hashes():
    return {
        p.name: files.sha(p.read_bytes())
        for p in (PROTOCOL, WITNESS_PROTOCOL, bench.AUDIT)
    }


def count_outcome(stats, *, buy, needed, wrong, simulations):
    for name, value in (
        ("queries", 1),
        ("reads", buy),
        ("necessary", needed),
        ("wrong", wrong),
        ("unsafe_direct", needed and not buy),
        ("unnecessary_reads", buy and not needed),
        ("extra_simulations", simulations),
    ):
        stats[name] += value


def run():
    books = load_books()
    freeze(books)
    selections = files.load(FROZEN)
    if selections["protocols"] != protocol_hashes():
        raise ValueError("Band policy frozen from different inputs")
    results = {method: defaultdict(Counter) for method in METHODS}
    examples = {}
    messages = defaultdict(set)
    views = Counter()
    for b in books:
        split = b.ticker + "/" + b.split
        messages[split].add(b.row)
        views[split] += 1
        known, missing = shape(b.receipt)
        default = simulate(b.receipt, (100,) * missing)
        if (
            default != known + 100 * missing
            or b.actual < known + missing
            or (not missing and b.actual != known)
        ):
            raise ValueError("Public depth range and actual retained book differ")
        for group, c, width, lo, hi in bands():
            key = f"{split}/{group}/{width}"
            base = lo <= default <= hi
            actual = lo <= b.actual <= hi
            needed = missing > 0 and known + missing <= hi
            for method in METHODS:
                witness, attempts, sims = decide(method, b.receipt, lo, hi)
                buy = witness is not None
                if buy and not needed or method == "independent" and buy != needed:
                    raise ValueError(
                        "Executed certificate contradicts independent bound"
                    )
                wrong = (not buy) and base != actual
                stats = results[method][key]
                count_outcome(
                    stats, buy=buy, needed=needed, wrong=wrong, simulations=sims
                )
                stats["parameter_search_intervals"] += attempts
                if method == "uniform" and needed and not buy and b.split == "final":
                    label = "realized" if wrong else "possible"
                    if label not in examples:
                        independent, _, _ = decide("independent", b.receipt, lo, hi)
                        examples[label] = dict(
                            ticker=b.ticker,
                            row=b.row,
                            time_ns=b.time,
                            k=b.fields["k"],
                            fields=b.fields,
                            source_depth=b.actual,
                            default_depth=default,
                            center=c,
                            width=width,
                            known_depth=known,
                            missing=missing,
                            witness=independent,
                            witness_depth=checked_depth(b, independent),
                        )
    files.save(
        OUT,
        dict(
            by_method=results,
            learned={n: r["selected"] for n, r in selections["repairs"].items()},
            coverage={
                k: dict(messages=len(v), views=views[k]) for k, v in messages.items()
            },
            examples=examples,
            frozen_sha256=files.sha(FROZEN.read_bytes()),
        ),
    )
    print(
        "Band policies",
        {n: r["selected"] for n, r in selections["repairs"].items()},
        flush=True,
    )


if __name__ == "__main__":
    run()
