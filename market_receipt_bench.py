"""An independently labelled receipt relates one Nasdaq event to its published quote book."""

import csv
from collections import Counter, defaultdict
from fractions import Fraction
import gzip
from io import TextIOWrapper
from pathlib import Path
from tempfile import NamedTemporaryFile

import market_receipt_data as data
import quantlib_calendar_data as files

CASES = data.BASE / "cases.csv.gz"
AUDIT = data.RESULTS / "market_receipt_archive_audit.json"
TASKS = ("spread", "weighted", "depth", "flow")
FIELDS = (
    "k",
    "kind",
    "side",
    "price",
    "qty",
    "p1",
    "q1",
    "p2",
    "q2",
    "p3",
    "q3",
    "other_price",
    "other_qty",
)
COLUMNS = (
    "ticker",
    "row_id",
    "time_ns",
    "split",
    *FIELDS,
    "lost",
    *(f"{prefix}_{t}" for t in TASKS for prefix in ("need", "imputed", "actual")),
)


def cohort(ticker, ns):
    seconds = ns // 1_000_000_000
    if ticker == "AAPL" and 34200 <= seconds < 36900:
        return "development"
    if ticker == "AAPL" and 36900 <= seconds < 39600:
        return "validation"
    if 43200 <= seconds <= 57600:
        return "final"
    return None


def unpack(raw):
    if len(raw) != 20:
        raise ValueError("Expected five two-sided book levels")
    return {
        -1: tuple((raw[j], raw[j + 1]) for j in range(0, 20, 4)),
        1: tuple((raw[j], raw[j + 1]) for j in range(2, 20, 4)),
    }


def eligible(book):
    if book[1][0][0] >= book[-1][0][0]:
        return False
    for side, levels in book.items():
        if any(p <= 0 or q <= 0 for p, q in levels):
            return False
        if any((a[0] - b[0]) * side <= 0 for a, b in zip(levels, levels[1:])):
            return False
    return True


def apply(levels, side, kind, price, qty):
    if kind == 5:
        return levels
    book = dict(levels)
    if kind == 1:
        book[price] = book.get(price, 0) + qty
    else:
        if qty > book.get(price, 0):
            raise ValueError("Removal exceeds displayed shares at this price")
        book[price] -= qty
        if not book[price]:
            del book[price]
    return tuple(sorted(book.items(), reverse=side == 1))


def values(side, old, new, other_old, other_new):
    bid0, ask0 = (old[0], other_old) if side == 1 else (other_old, old[0])
    bid, ask = (new[0], other_new) if side == 1 else (other_new, new[0])
    flow = (
        bid[1] * (bid[0] >= bid0[0])
        - bid0[1] * (bid[0] <= bid0[0])
        - ask[1] * (ask[0] <= ask0[0])
        + ask0[1] * (ask[0] >= ask0[0])
    )
    return (
        ask[0] - bid[0],
        Fraction(ask[0] * bid[1] + bid[0] * ask[1], ask[1] + bid[1]),
        new[0][1] + new[1][1],
        flow,
    )


def completions(prefix, side, kind, price, qty, other):
    for gap, size in ((100, 100), (200, 100), (100, 1379)):
        tail = tuple((prefix[-1][0] - side * gap * i, size) for i in range(1, 4))
        if tail[-1][0] <= 0:
            raise ValueError("Constructive alternative reached a nonpositive bid price")
        full = prefix + tail
        yield values(side, full, apply(full, side, kind, price, qty), other, other)


def boundary(k, kind, qty, displayed):
    lost = kind in (2, 3, 4) and displayed == qty
    remaining = k + int(kind == 1 and displayed == 0) - int(lost)
    return lost, (not remaining, not remaining, remaining < 2, False)


def receipt(prior, after, message, k):
    kind, _, qty, price, side = message
    old = prior[side][:k]
    if kind != 5 and (price - old[-1][0]) * side < 0:
        return None
    other = prior[-side][0]
    displayed = dict(old).get(price, 0)
    lost, need = boundary(k, kind, qty, displayed)
    alternatives = list(completions(old, side, kind, price, qty, other))
    actual = values(side, prior[side], after[side], other, after[-side][0])
    message_flow = 0
    if kind == 1 and side * (price - old[0][0]) >= 0:
        message_flow = side * qty
    elif kind in (2, 3, 4) and price == old[0][0]:
        message_flow = -side * qty
    if actual[-1] != message_flow:
        raise ValueError(
            "Published quote flow disagrees with the independent message increment"
        )
    different = tuple(len(set(z)) > 1 for z in zip(*alternatives, strict=True))
    if need != different or any(
        not required and guess != y
        for guess, y, required in zip(alternatives[0], actual, need, strict=True)
    ):
        raise ValueError(
            "Analytic sufficiency, constructive alternatives and vendor outcome disagree"
        )
    params = dict(
        k=k,
        kind=kind,
        side=side,
        price=price,
        qty=qty,
        other_price=other[0],
        other_qty=other[1],
    )
    for j in range(3):
        params[f"p{j + 1}"], params[f"q{j + 1}"] = old[j] if j < k else (0, 0)
    return params, lost, need, alternatives[0], actual


def build():
    counts = defaultdict(Counter)
    mismatch = []
    examples = {}
    inputs = files.load(data.SOURCES)
    with NamedTemporaryFile(
        dir=data.BASE, prefix=".receipt.", suffix=".gz", delete=False
    ) as tmp:
        path = Path(tmp.name)
    try:
        with (
            path.open("wb") as raw,
            gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as gz,
            TextIOWrapper(gz, encoding="utf8", newline="") as stream,
        ):
            write = csv.DictWriter(stream, fieldnames=COLUMNS, lineterminator="\n")
            write.writeheader()
            for ticker in data.TICKERS:
                log = counts[ticker]
                for row, stamp, msg, b0, b1 in data.observations(ticker):
                    log["sampled_with_predecessor"] += 1
                    split = cohort(ticker, stamp)
                    if split is None:
                        log["outside_windows"] += 1
                        continue
                    kind, _, qty, price, side = msg
                    if (
                        kind not in (1, 2, 3, 4, 5)
                        or side not in (-1, 1)
                        or min(qty, price) <= 0
                    ):
                        log["unsupported_message"] += 1
                        continue
                    prior, after = unpack(b0), unpack(b1)
                    if not eligible(prior) or not eligible(after):
                        log["incomplete_locked_or_crossed_book"] += 1
                        continue
                    if kind != 5 and (price - prior[side][2][0]) * side < 0:
                        log["outside_all_receipts"] += 1
                        continue
                    try:
                        reconstructed = apply(prior[side], side, kind, price, qty)
                        agrees = (
                            reconstructed[:3] == after[side][:3]
                            and prior[-side][:3] == after[-side][:3]
                        )
                    except ValueError:
                        agrees = False
                    if not agrees:
                        log["full_old_book_mismatch"] += 1
                        if len(mismatch) < 25:
                            mismatch.append(
                                dict(
                                    ticker=ticker, row=row, message=msg, old=b0, new=b1
                                )
                            )
                        continue
                    count = 0
                    for k in range(1, 4):
                        case = receipt(prior, after, msg, k)
                        if case is None:
                            log[f"outside_K{k}"] += 1
                            continue
                        params, lost, need, guess, actual = case
                        out = dict(
                            ticker=ticker,
                            row_id=row,
                            time_ns=stamp,
                            split=split,
                            **params,
                            lost=int(lost),
                        )
                        for t, n, g, y in zip(TASKS, need, guess, actual, strict=True):
                            out[f"need_{t}"] = int(n)
                            out[f"imputed_{t}"] = str(g)
                            out[f"actual_{t}"] = str(y)
                        write.writerow(out)
                        count += 1
                        log[f"{split}_K{k}"] += 1
                        if (
                            split == "development"
                            and not examples.get("same_depletion")
                            and k == 1
                            and lost
                            and need == (True, True, True, False)
                        ):
                            examples["same_depletion"] = dict(
                                observation=out,
                                possible_values=[
                                    [str(z) for z in v]
                                    for v in completions(
                                        prior[side][:k],
                                        side,
                                        kind,
                                        price,
                                        qty,
                                        prior[-side][0],
                                    )
                                ],
                            )
                    if count:
                        log[f"{split}_distinct_messages"] += 1
            stream.flush()
        path.chmod(0o664)
        path.replace(CASES)
    finally:
        path.unlink(missing_ok=True)
    files.save(
        AUDIT,
        dict(
            protocol_sha256=files.sha(data.PROTOCOL.read_bytes()),
            source_sha256=files.sha(data.SOURCES.read_bytes()),
            cases_sha256=files.sha(CASES.read_bytes()),
            sources={k: v["archive"]["source_sha256"] for k, v in inputs.items()},
            by_ticker=counts,
            raw_mismatch_examples=mismatch,
            examples=examples,
        ),
    )
    print("Market observations", {k: dict(v) for k, v in counts.items()}, flush=True)


if __name__ == "__main__":
    build()
