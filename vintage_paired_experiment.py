"""Measure release rewrites, range changes and safe evidence migration on pinned ONS snapshots."""

import argparse
from collections import Counter, defaultdict
from decimal import Decimal
from hashlib import sha256

import vintage_paired_sources as source
import vintage_paired_version as paired
import vintage_probe_writer as writers
from vintage_regime_experiment import GAPS, FEES

PROTOCOL = writers.PROTOCOL.with_name("vintage_paired_version_protocol.json")
QNA_PROTOCOL = writers.PROTOCOL.with_name("vintage_paired_qna_protocol.json")
OUT = writers.OUT / "vintage_paired_experiment.json.gz"
SUMMARY = writers.OUT / "vintage_paired_summary.json"
SEAL = writers.OUT / "vintage_paired_sha256.json"
LAYOUTS = ("answer", "cells", "bit")
CALLERS = ((2, 0), (2, 2), (3, 0), (3, 2))
CONTRACTS = ("whole_version", "paired_block", "exact")


def category(value, band):
    return 0 if value < -band else 2 if value > band else 1


def mask(edges):
    return sum(1 << i for i in edges)


def coarse(changed, n):
    return mask(i for i in range(n) if changed & (3 << (i // 2 * 2)))


def notices(n, changed, same_epoch):
    return dict(
        whole_version=0 if same_epoch else (1 << n) - 1,
        paired_block=coarse(changed, n),
        exact=changed,
    )


def windows(old, new):
    new_index = {key: i for i, key in enumerate(new.axes)}
    for name, earlier in old.series.items():
        if not earlier or name not in new.series:
            continue
        later = new.series[name]
        start = next((i for i, x in enumerate(old.axes) if x in earlier), None)
        if start is None or (old.trim and start == 0):
            continue
        end = len(old.axes)
        if old.trim:
            end = min(start + 13, end)
            end = next((i for i in range(start, end) if old.axes[i] not in earlier), end)
        for i in range(start, end):
            for g in GAPS:
                if i + g >= end:
                    continue
                keys = old.axes[i:i + g + 1]
                new_i = new_index.get(keys[0])
                if new_i is None or keys != new.axes[new_i:new_i + g + 1]:
                    continue
                if not all(x in earlier and x in later for x in keys):
                    continue
                last = new_i + g + 1
                append = new.axes[last] if last < len(new.axes) else None
                tail = later.get(append) if append is not None else None
                if old.trim and i + g + 1 >= start + 13:
                    tail = None
                yield name, keys, tuple(earlier[x] for x in keys), tuple(later[x] for x in keys), tail


def injection(name, keys, current):
    inner = len(current) - 2
    code = sha256(f"{name}/{keys[0]}/{len(current)}".encode()).digest()
    index = 1 + code[0] % inner
    replace = current[index - 1].value if code[1] % 2 else Decimal("0")
    new = source.Observation(replace, current[index].location + " [controlled change]")
    return current[:index] + (new,) + current[index + 1:]


def rows(family, old, new):
    picked = set()
    for name, keys, archived, live, append in windows(old, new):
        yield "cross_edition", name, keys, archived, live, append
        if family == "triangle" and old.release == "2026-06-30":
            key = name, len(keys)
            if key not in picked:
                picked.add(key)
                yield "controlled_edit", name, keys, archived, injection(name, keys, live), append
        if family == "qna" and old.release == "2026-06-30":
            # Real within-edition old observations with the same allowed windows.
            same_append = old.series[name].get(keys[-1] + 1)
            yield "same_edition", name, keys, archived, archived, same_append


def profiles(family, old, new, band):
    counts = Counter()
    hints = {}
    for stream, name, keys, archived, live, extend in rows(family, old, new):
        before = tuple(category(k.value, band) for k in archived)
        after = tuple(category(k.value, band) for k in live)
        changed = mask(i for i, (a, b) in enumerate(zip(archived, live)) if a.value != b.value)
        category_change = before != after
        if changed:
            stratum = "category_changed" if category_change else "numeric_only"
        else:
            stratum = "unchanged_prefix"
        for name_extent, word in (("fixed_end", after), ("extended", after + (category(extend.value, band),) if extend else None)):
            if word is None:
                continue
            counts[stream, stratum, name_extent, before, word, changed] += 1
        if category_change:
            hint_key = stream, "binary_truth_changed" if paired.output(before, 2, 0) != paired.output(after, 2, 0) else "binary_truth_retained"
            if hint_key not in hints:
                hints[hint_key] = dict(reference_series=name, keys=keys,
                                       past_levels=[str(x.value) for x in archived], new_levels=[str(x.value) for x in live],
                                       archived=[x.location for x in archived], current=[x.location for x in live],
                                       changed_offsets=list(paired.monitor.labels(changed)),
                                       old_binary_count=paired.output(before, 2, 0),
                                       new_binary_count=paired.output(after, 2, 0),
                                       old_ternary_count=paired.output(before, 3, 0),
                                       new_ternary_count=paired.output(after, 3, 0))
    return counts, {"/".join(k): v for k, v in hints.items()}


def methods(notice):
    for label in ("cold", "full"):
        yield label, "answer"
    for layout in LAYOUTS:
        yield "paired", layout
        yield "discard", layout
    if notice == "whole_version":
        yield "ignore", "answer"
        yield "ignore", "cells"


def evaluate(family, old, new, band):
    profiles_, hints = profiles(family, old, new, band)
    diagnostics = defaultdict(Counter)
    compact = defaultdict(Counter)
    strata = Counter()
    for (stream, stratum, extent, before, after, changed), count in profiles_.items():
        gap = len(before) - 1
        strata[f"{stream}/{stratum}/{extent}/{gap}"] += count
        portal = notices(len(before), changed, stream == "same_edition")
        for notice in CONTRACTS:
            for method, layout in methods(notice):
                suspect = 0 if method in ("cold", "full") else portal[notice]
                for alphabet, q in CALLERS:
                    for fee in FEES:
                        score = paired.play(before, after, suspect, alphabet, q, fee, method, layout)
                        key = f"{stream}/{stratum}/{extent}/{gap}/{notice}/{alphabet}/{q}/{fee}/{method}/{layout}"
                        concise_key = f"{stream}/{stratum}/{extent}/{notice}/{alphabet}/{q}/{method}/{layout}"
                        if method != "ignore" and (score["wrong"] or score["invalid"] or score["unsupported"]):
                            raise ValueError("Sound paired policy answered incorrectly")
                        for metric, value in score.items():
                            diagnostics[key][metric] += value * count
                            if fee == 4:
                                compact[concise_key][metric] += value * count
    return dict(coverage=strata, witnesses=hints, exact_cost_fee4=compact, results=diagnostics)


def run():
    all_scores = {}
    summary = {}
    formal = paired.verify()
    for family, old, new in source.panel_sources():
        key = f"{family}/{old.release}/{new.release}"
        aligned = source.align(old, new)
        if family == "triangle" and aligned["changed_keys"]:
            raise ValueError("Registered archived triangle unexpectedly contains a native edit")
        suites = {b: evaluate(family, old, new, Decimal(b)) for b in ("0", "0.25")}
        all_scores[key] = dict(alignment=aligned, interfaces=suites)
        summary[key] = dict(alignment=aligned, interfaces={
            b: {k: v for k, v in report.items() if k != "results"} for b, report in suites.items()})
    writers.files.save(OUT, dict(source_pairs=all_scores, coupled_partial_states_verified=formal))
    writers.files.save(SUMMARY, dict(source_pairs=summary, coupled_partial_states_verified=formal))
    return formal, len(summary)


def fingerprints():
    manifest = writers.files.load(source.MANIFEST)
    inputs = [source.RAW / x["file"] for panel in ("triangles", "qna") for x in manifest[panel]]
    paths = [PROTOCOL, QNA_PROTOCOL, source.MANIFEST, OUT, SUMMARY, *inputs,
             *(writers.ROOT / x for x in ("vintage_paired_experiment.py", "vintage_paired_sources.py",
                                          "vintage_paired_version.py"))]
    return {str(p.relative_to(writers.ROOT)): writers.files.sha(p.read_bytes()) for p in paths}


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--record", action="store_true")
    args = arg.parse_args()
    formal, n = run()
    hashes = fingerprints()
    if args.record:
        if SEAL.exists():
            raise ValueError("Paired episode reference already exists")
        writers.files.save(SEAL, hashes)
    elif SEAL.exists() and hashes != writers.files.load(SEAL):
        raise ValueError("Paired episode replay differs")
    print(f"Verified {formal:,} partial coupled states and {n} source pairs")
