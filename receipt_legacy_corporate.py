"""Transfer the frozen migration monitors to dated quarterly balance sheets from SEC Companyfacts."""

from collections import Counter, defaultdict
from datetime import date
from functools import cache
import gzip
import json

import quantlib_calendar_data as files
import receipt_legacy_data as data
import receipt_legacy_scaling as scaling
import receipt_new_vintages as index
import receipt_regular_bench as bench
import receipt_regular_learning as learning
import receipt_regular_specs as spec

PROTOCOL = spec.PROTOCOL.parent / "legacy_corporate_protocol.json"
OUT = spec.FROZEN.parent / "receipt_legacy_corporate_benchmark.json"
DATA = spec.PROTOCOL.parent.parent
TAGS = ("Assets", "Liabilities", "CashAndCashEquivalentsAtCarryingValue")
THRESHOLDS = (-50000, -20000, 0, 20000, 50000)
FORMS = {"10-K", "10-Q", "10-K/A", "10-Q/A"}


def sources():
    return {
        r["file"]: r
        for r in files.load(DATA / "sources.json")
        if r["file"].endswith(".json.gz")
    }


@cache
def ordinal(s):
    return date.fromisoformat(s).toordinal()


def timeline(facts):
    batches = defaultdict(lambda: defaultdict(set))
    filings = set()
    for tag in TAGS:
        for x in facts.get(tag, {}).get("units", {}).get("USD", []):
            if (
                "start" in x
                or x.get("form") not in FORMS
                or x["filed"] > "2026-08-31"
                or x["end"] > x["filed"]
            ):
                continue
            v = x["val"]
            if type(v) is not int:
                raise ValueError("Expected integer-dollar reported stock")
            batches[x["filed"]][tag, x["end"]].add(v)
            filings.add(x["accn"])
    active = {tag: {} for tag in TAGS}
    history = []
    conflicts = 0
    for day, batch in sorted(batches.items()):
        for (tag, end), values in batch.items():
            active[tag][end] = next(iter(values)) if len(values) == 1 else None
            conflicts += len(values) > 1
        history.append((day, {tag: v.copy() for tag, v in active.items()}))
    return history, dict(
        filing_days=len(history),
        accessions=len(filings),
        conflicting_day_cells=conflicts,
    )


def windows(meta):
    for file, row in sorted(sources().items()):
        ticker = file.split(".")[0]
        raw = (DATA / "raw" / file).read_bytes()
        if files.sha(raw) != row["file_sha256"]:
            raise ValueError("SEC archive differs: " + ticker)
        history, stats = timeline(json.loads(gzip.decompress(raw))["facts"]["us-gaap"])
        counts = Counter(stats)
        blocks = []
        first = next(
            (i for i, (day, _) in enumerate(history) if day >= "2012-01-01"),
            len(history),
        )
        for i in range(first, len(history) - 4, 4):
            days, states = zip(*history[i : i + 5], strict=True)
            blocks.append(days)
            for tag in TAGS:
                anchor = states[0][tag]
                for n in (4, 8):
                    counts["candidate_windows"] += 1
                    ends = sorted(anchor)[-(n + 1) :]
                    if len(ends) < n + 1:
                        counts["too_few_periods"] += 1
                        continue
                    if ordinal(days[0]) - ordinal(ends[-1]) > 180 or any(
                        not 70 <= ordinal(b) - ordinal(a) <= 112
                        for a, b in zip(ends, ends[1:])
                    ):
                        counts["stale_or_irregular"] += 1
                        continue
                    if not all(
                        s[tag].get(e) is not None and s[tag][e] > 0
                        for s in states
                        for e in ends
                    ):
                        counts["missing_or_nonpositive"] += 1
                        continue
                    samples = tuple(
                        tuple(
                            index.growth(s[tag][a], s[tag][b])
                            for a, b in zip(ends, ends[1:])
                        )
                        for s in states
                    )
                    counts.update(
                        valid_windows=1,
                        changed_window_updates=sum(
                            a != b for a, b in zip(samples, samples[1:])
                        ),
                        all_window_updates=4,
                    )
                    key = f"{ticker}/{tag}/{days[0]}..{days[-1]}/{ends[0]}..{ends[-1]}"
                    for threshold in THRESHOLDS:
                        yield data.Episode(
                            ticker, key, threshold, samples, days, tuple(ends[1:])
                        )
        meta[ticker] = dict(
            counts,
            blocks=blocks,
            source_url=row["url"],
            source_sha256=row["file_sha256"],
        )


def run():
    learned = files.load(learning.OUT)["trials"]
    machines = {
        t: spec.parse(learned[f"{t}/0/flash_witness"]["source"]) for t in spec.TASKS
    }
    scores = defaultdict(lambda: defaultdict(Counter))
    issuer = defaultdict(Counter)
    lookup_by_issuer = defaultdict(Counter)
    examples = {}
    archives = {}
    for ep in windows(archives):
        tag = ep.key.split("/")[1]
        crossing = [o != x for _, o, x, _ in ep.changes()]
        issuer[ep.group].update(
            legacy_records=1, updates=len(crossing), crossings=sum(crossing)
        )
        for t, h in machines.items():
            labels = bench.native(t, ep)
            for view in scaling.VIEWS:
                asked, stats = bench.receiver(h, ep, view, labels)
                lookup_by_issuer[ep.group][view] += len(asked)
                stats.pop("max_frontier", None)
                g = scores[t][view]
                g.update(stats)
                g.update(
                    crossing_updates=sum(crossing),
                    lookup_on_crossings=sum(crossing[d - 1] for d in asked),
                    flips_on_crossings=sum(
                        c and a != b for c, a, b in zip(crossing, labels, labels[1:])
                    ),
                )
                if asked and f"{t}/{view}" not in examples:
                    examples[f"{t}/{view}"] = dict(
                        query=ep.key,
                        tag=tag,
                        threshold=ep.threshold,
                        flag_history=labels,
                        public_rows_for_audit=ep.rows,
                        asked_after_updates=asked,
                    )
    files.save(
        OUT,
        dict(
            archives=archives,
            issuer=issuer,
            lookup_by_issuer=lookup_by_issuer,
            scores=scores,
            examples=examples,
            protocol_sha256=files.sha(PROTOCOL.read_bytes()),
            learned_sha256=files.sha(learning.OUT.read_bytes()),
        ),
    )
    print(
        "Corporate legacy receiver",
        len(archives),
        "issuers",
        sum(v["valid_windows"] for v in archives.values()),
        "eligible windows",
        flush=True,
    )
    for t, v in scores.items():
        print(
            t,
            {
                view: (
                    r["queries"],
                    r["flag_flips"],
                    r["crossing_updates"],
                    r["lookup"],
                )
                for view, r in v.items()
            },
            flush=True,
        )


if __name__ == "__main__":
    run()
