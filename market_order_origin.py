"""Trace the admission time of visible executions and exhibit real same-price histories."""

import argparse
from collections import Counter, defaultdict
import csv
from decimal import Decimal
from io import TextIOWrapper
from zipfile import ZipFile

import market_receipt_data as data
import quantlib_calendar_data as files

PROTOCOL = data.BASE / "order_origin_protocol.json"
OUT = data.RESULTS / "market_order_origin_benchmark.json"
DIGESTS = data.RESULTS / "market_order_origin_replay_sha256.json"
MINUTE = 60_000_000_000


def read(ticker):
    manifest = files.load(data.SOURCES)[ticker]
    path = data.fetch_data.RAW / data.filename(ticker)
    if files.sha(path.read_bytes()) != manifest["archive"]["file_sha256"]:
        raise ValueError("Changed original Nasdaq archive")
    with ZipFile(path) as archive:
        message, book = data.members(archive, ticker)
        if [message, book] != manifest["members"]:
            raise ValueError("Unexpected public archive members")
        with (
            archive.open(message) as raw,
            TextIOWrapper(raw, encoding="ascii", newline="") as stream,
        ):
            for i, row in enumerate(csv.reader(stream)):
                yield i, int(Decimal(row[0]) * 1_000_000_000), *map(int, row[1:])


def summarize(groups):
    mixed = [pair for pair in groups.values() if min(pair) > 0]
    return dict(
        observations=sum(sum(c) for c in groups.values()),
        groups=len(groups),
        opposite_label_groups=len(mixed),
        source_reads_to_disambiguate_observed_groups=sum(sum(c) for c in mixed),
        minimum_wrong_if_always_direct=sum(min(c) for c in mixed),
    )


def source_costs(weak, strong):
    """Retrospective zero-error price for buying the preceding price before the order record."""
    mixed_children = Counter()
    for group, counts in strong.items():
        if min(counts) > 0:
            mixed_children[group[:-1]] += sum(counts)
    costs = {}
    for price_cost in (1, 5, 10, 20):
        score = Counter()
        for group, counts in weak.items():
            if min(counts) == 0:
                continue
            size = sum(counts)
            residual = mixed_children[group]
            if size * price_cost + residual * 20 < size * 20:
                score["previous_price_reads"] += size
                score["admission_reads"] += residual
            else:
                score["admission_reads"] += size
        score["total_cost"] = (
            score["previous_price_reads"] * price_cost + score["admission_reads"] * 20
        )
        costs[str(price_cost)] = score
    return costs


def measure(records):
    admissions = {}
    previous = None
    coverage = Counter()
    groups = [defaultdict(lambda: [0, 0]), defaultdict(lambda: [0, 0])]
    first = {}
    examples = []
    already = set()
    last_time = -1
    for index, stamp, kind, order, quantity, price, side in records:
        if stamp < last_time:
            raise ValueError("Out-of-order original messages")
        last_time = stamp
        if kind == 1 and min(order, price, quantity) > 0 and side in (-1, 1):
            admissions[order] = (
                (index, stamp, price, side) if order not in admissions else None
            )
            continue
        if kind not in (4, 5) or min(price, quantity) <= 0 or side not in (-1, 1):
            if kind in (4, 5) and 720 * MINUTE <= stamp <= 960 * MINUTE:
                coverage["invalid_execution"] += 1
            continue
        previous_price = previous
        previous = price
        if not 720 * MINUTE <= stamp <= 960 * MINUTE:
            continue
        if kind == 5:
            coverage["hidden_executions"] += 1
            continue
        coverage["visible_executions"] += 1
        if order <= 0:
            coverage["invalid_id"] += 1
            continue
        if order not in admissions:
            coverage["no_prior_submission"] += 1
            continue
        birth = admissions[order]
        if birth is None or birth[2:] != (price, side):
            coverage["ambiguous_or_inconsistent"] += 1
            continue
        boundary = stamp // (15 * MINUTE) * (15 * MINUTE)
        fresh = int(birth[1] >= boundary)
        coverage["admitted_since" if fresh else "already_resting"] += 1
        weak = (stamp // MINUTE, side, price, quantity)
        strong = (*weak, previous_price)
        groups[0][weak][fresh] += 1
        groups[1][strong][fresh] += 1
        if len(examples) < 2:
            receipt = dict(
                message_row=index,
                executed_ns=stamp,
                submission_row=birth[0],
                admitted_ns=birth[1],
                order_id=order,
                born_since=bool(fresh),
            )
            opposite = first.get((strong, 1 - fresh))
            if opposite is not None and strong not in already:
                examples.append(
                    dict(
                        minute=weak[0],
                        side=side,
                        price=price,
                        shares=quantity,
                        previous_price=previous_price,
                        checkpoint_ns=boundary,
                        matched_executions=[opposite, receipt],
                    )
                )
                already.add(strong)
            first.setdefault((strong, fresh), receipt)
            if len(examples) == 2:
                first.clear()
    return dict(
        coverage=coverage,
        price_fields=summarize(groups[0]),
        plus_previous_price=summarize(groups[1]),
        retrospective_source_costs=source_costs(*groups),
        examples=examples,
    )


def run():
    results = {}
    for ticker in data.TICKERS:
        results[ticker] = measure(read(ticker))
    totals = {}
    for name in ("coverage", "price_fields", "plus_previous_price"):
        total = Counter()
        for r in results.values():
            total.update(r[name])
        totals[name] = total
    totals["retrospective_source_costs"] = {}
    for c in ("1", "5", "10", "20"):
        totals["retrospective_source_costs"][c] = sum(
            (r["retrospective_source_costs"][c] for r in results.values()), Counter()
        )
    files.save(
        OUT,
        dict(
            totals=totals,
            instruments=results,
            scope="One Nasdaq day with no scored price-rule change. The admission source is the logged reference used as ground truth. Lower bounds concern observed groups at the registered time and field resolution.",
        ),
    )
    print("Measured order admission on", len(results), "instruments", flush=True)


def inputs():
    return (
        PROTOCOL,
        data.SOURCES,
        *(data.fetch_data.RAW / data.filename(k) for k in data.TICKERS),
    )


def verify_replay():
    from replay_receipt_design import verify

    expected = files.load(DIGESTS)
    verify(inputs(), expected["inputs"])
    run()
    verify((OUT,), expected["rebuilt"])
    print(
        "Verified", len(inputs()), "order-origin inputs and rebuilt result", flush=True
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    if parser.parse_args().verify:
        verify_replay()
    else:
        run()
