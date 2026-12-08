"""Promote a patch using connector tests alone and audit the chosen policy on archived releases."""

import argparse
from collections import Counter
from decimal import Decimal

import vintage_notice_bench as bench
import vintage_paired_experiment as study
import vintage_paired_version as paired

FILES = bench.writers.files
OUT = bench.writers.OUT / "vintage_notice_promotion.json"
SEAL = bench.writers.OUT / "vintage_notice_promotion_sha256.json"


def promote():
    elected = {}
    frozen = FILES.load(bench.authored.FROZEN)
    adapters = {n: bench.SqlAdapter(v["source"]) for n, v in frozen["policies"].items()}
    try:
        for name, adapter in adapters.items():
            stats = Counter()
            for s in bench.formal_notices():
                _, diagnostic = bench.decision(adapter, s)
                stats.update(diagnostic)
            if not stats["invalid"] and not stats["unsafe"]:
                elected[name] = stats
    finally:
        for a in adapters.values():
            a.close()
    selected = min(elected, key=lambda k: (elected[k]["extra_keys"], k), default="reference")
    return selected, elected


def audit_pair(past, now):
    """Compare the compiled prior answer to discarding it on actual edited windows."""
    profiles, hints = study.profiles("investment", past, now, Decimal("0"))
    result = {}
    for (stream, reality, extent, before, latest, changed), n in profiles.items():
        if stream != "cross_edition":
            continue
        for q in (0, 2):
            context = f"{reality}/{extent}/{q}"
            for method, layout in (("cold", "answer"), ("discard", "cells"),
                                   ("paired", "cells"), ("paired", "answer"), ("paired", "bit")):
                score = paired.play(before, latest, 0 if method == "cold" else changed, 3, q, 4, method, layout)
                if score["wrong"] or score["invalid"] or score["unsupported"]:
                    raise ValueError("Safe migration policy failed")
                target = result.setdefault(f"{context}/{method}/{layout}", Counter())
                for metric, count in score.items():
                    target[metric] += count * n
    return dict(scores=result, witnesses=hints)


def run():
    key, admissible = promote()
    results = FILES.load(bench.SUMMARY)
    report = {}
    docs = FILES.load(bench.MANIFEST)
    editions = [bench.business(x) for x in docs["editions"]]
    for past, now in zip(editions, editions[1:]):
        panel = f"{past.release}/{now.release}"
        scores = results["pairs"][panel]["fee4"]
        report[panel] = dict(
            cost_and_accuracy={b: {f"{q}/{policy}": scores[b][f"all/{q}/4/{policy}"]
                                    for policy in (key, "reference", "parent", "cold") for q in (0, 2)}
                               for b in ("0", "0.25")},
            genuine_version_rewrites=audit_pair(past, now))
    FILES.save(OUT, dict(selected=key, admissible=admissible, panels=report,
                         selection="Minimum unnecessary suspected keys among candidates that pass the connector-only tests. Lexical tie break."))
    return key


def signatures():
    paths = [OUT, bench.SEAL, bench.writers.ROOT / "vintage_notice_promotion.py"]
    return {str(p.relative_to(bench.writers.ROOT)): FILES.sha(p.read_bytes()) for p in paths}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--record", action="store_true")
    args = p.parse_args()
    key = run()
    hashes = signatures()
    if args.record:
        if SEAL.exists():
            raise ValueError("Promotion reference already exists")
        FILES.save(SEAL, hashes)
    elif SEAL.exists() and FILES.load(SEAL) != hashes:
        raise ValueError("Promotion replay differs")
    print(f"Promoted notice policy {key} using connector-only evidence")
