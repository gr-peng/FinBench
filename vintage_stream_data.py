"""Build fixed query streams and legacy read receipts from versioned ONS releases."""

from dataclasses import dataclass
from decimal import Decimal
from random import Random

import vintage_notice_bench as investment
import vintage_paired_experiment as source
import vintage_paired_version as proof
import vintage_probe_writer as writers

PROTOCOL = writers.PROTOCOL.with_name("vintage_stream_protocol.json")
SEEDS = (1202, 1203)
PREFIXES = (1, 4, 16, 64, 256)
FAMILIES = ("spread", "concentrated", "repeat")
POINT = 4
ANSWER = 16
BLOCK_SIZE = 4


@dataclass(frozen=True)
class Request:
    old_keys: tuple
    keys: tuple
    cutoff: int
    band: Decimal

    @property
    def result_key(self):
        return self.keys, self.cutoff, self.band


@dataclass
class Earlier:
    raw: dict
    receipts: dict
    cost: int
    points: int
    full_answers: int


def editions():
    qna = writers.files.load(source.source.MANIFEST)["qna"]
    business = writers.files.load(investment.MANIFEST)["editions"]
    for series, meta, loader in (("ihyq", qna, source.source.qna), ("a25m", business, investment.business)):
        releases = [loader(x) for x in meta]
        for a, b in zip(releases, releases[1:]):
            old_map = next(iter(a.series.values()))
            new_map = next(iter(b.series.values()))
            candidates = []
            for _, keys, _, _, appended in source.windows(a, b):
                candidates.append((keys, keys))
                if appended is not None:
                    candidates.append((keys, keys + (keys[-1] + 1,)))
            key = f"{series}/{a.release}/{b.release}"
            yield key, {k: x.value for k, x in old_map.items()}, {k: x.value for k, x in new_map.items()}, candidates


def schedule(candidates, family, seed):
    neighbor = max(x[-1] for _, x in candidates) - 15
    pool = [(old, new) for old, new in candidates if family == "spread" or new[0] >= neighbor]
    sequence = list(pool)
    Random(seed).shuffle(sequence)
    if family == "repeat":
        sequence = (sequence[:4] * 64)[:max(PREFIXES)]
    else:
        sequence = sequence[:max(PREFIXES)]
    requests = [
        Request(old, new, 2 if i % 2 else 0, Decimal("0.25") if i % 4 >= 2 else Decimal(0))
        for i, (old, new) in enumerate(sequence)
    ]
    audit = list(dict.fromkeys(old for old, _ in pool))
    Random(seed + 5531).shuffle(audit)
    return requests, audit[:16]


def earlier_reads(archive, windows):
    raw, receipts = {}, {}
    full, total = 0, 0
    for keys in windows:
        endpoints = {k: archive[k] for k in (keys[0], keys[-1])}
        raw.update(endpoints)
        # Both later category interfaces use the same acquired old raw cells. The first
        # legacy caller repeats the audit at each registered threshold with one shared cache.
        for band in (Decimal(0), Decimal("0.25")):
            word = tuple(source.category(archive[k], band) for k in keys)
            while True:
                domains = tuple(1 << source.category(raw[k], band) if k in raw else proof.ALL for k in keys)
                candidates = proof.support((), domains, 0, None, 2, 0)
                if candidates.bit_count() == 1:
                    answer = candidates.bit_length() - 1
                    break
                unknown = [i for i, k in enumerate(keys) if k not in raw]
                if len(unknown) * POINT > ANSWER:
                    answer = proof.output(word, 2, 0)
                    full += 1
                    break
                shape = tuple(0 if k in raw else proof.monitor.UNKNOWN for k in keys)
                selected = keys[proof.monitor.middle(shape, unknown)]
                raw[selected] = archive[selected]
                total += 1
            if answer != proof.output(word, 2, 0):
                raise ValueError("Prior binary receipt was not certified")
            receipts[keys, band] = answer
    return Earlier(raw, receipts, total * POINT + full * ANSWER, total, full)
