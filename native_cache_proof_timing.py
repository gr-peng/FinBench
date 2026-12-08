"""Time local signed cache metadata alongside one native financial check."""

import argparse
from itertools import product
import json
from statistics import median
from time import perf_counter_ns

import native_cache_decision_commit as commit


OUTPUT = commit.OUTPUT.with_name("native_cache_proof_timing.json")
NATIVE = commit.native


def measure(repeats):
    samples = {"one_target": [], "occupied": [], "typed": []}
    sources = list(commit.STUDY.corpus().items())[2:8]
    for version in NATIVE.NATIVE.VERSIONS:
        with NATIVE.NATIVE.upstream(version) as package:
            for (label, values), warmed in product(sources, ("table", "vector", "empty")):
                returns = tuple(NATIVE.NATIVE.returns(values))
                targets = NATIVE.target_keys(package, returns)
                target = targets["table"]
                overlap = target.key == targets["vector"].key
                cache = NATIVE.MeasuredCache(fence=False)
                original = package.utils._PREPARE_RETURNS_CACHE
                package.utils._PREPARE_RETURNS_CACHE = cache
                try:
                    if warmed != "empty":
                        NATIVE.NATIVE.native_call(package, "volatility", returns, NATIVE.request(warmed))
                    context = commit.WIRE.commitment(("proof-timing", label, warmed, version))
                    expected = NATIVE.audited(package, cache, target)
                    modes = tuple(samples)
                    for step in range(repeats):
                        for i in range(len(modes)):
                            mode = modes[(step+i) % len(modes)]
                            started = perf_counter_ns()
                            if mode == "one_target":
                                ready = NATIVE.audited(package, cache, target)
                                previous = cache.version(target.key)
                                proof = NATIVE.status_ticket(context, "table", previous, ready)
                                _, low_level = NATIVE.checked(context, "table", proof)
                                if low_level != expected:
                                    raise ValueError("Timed native check changed outcome")
                            else:
                                with package.utils._cache_lock:
                                    current = cache.version(target.key)
                                    kind = NATIVE.owner(cache.get(target.key))
                                    proof = commit.attestation(context, current, global_unchanged=True,
                                                               overlap=overlap, slot=kind,
                                                               granularity="typed" if mode == "typed" else "occupancy")
                                _, _, _, descriptor = commit.verified_capsule(
                                    context, proof, "typed" if mode == "typed" else "occupancy")
                                if mode == "typed" and (descriptor in ("table", "empty")) != expected:
                                    raise ValueError("Timed typed receipt changed outcome")
                            elapsed = perf_counter_ns() - started
                            samples[mode].append(dict(version=version, case=label, prewarm=warmed, elapsed_ns=elapsed))
                finally:
                    package.utils._PREPARE_RETURNS_CACHE = original
    timing = {}
    for mode, entries in samples.items():
        data = sorted(item["elapsed_ns"] for item in entries)
        timing[mode] = dict(n=len(data), median_us=median(data)/1000,
                            p95_us=data[(95*(len(data)-1)+99)//100]/1000)
    return dict(timing=timing, data=samples, protocol="Local capture, signature and verification. Import and network excluded.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--record", action="store_true")
    arguments = parser.parse_args()
    if arguments.rounds < 1:
        parser.error("Use a positive number of rounds")
    result = measure(arguments.rounds)
    if arguments.record:
        commit.STUDY.receipts.save(OUTPUT, result)
    print(json.dumps(result["timing"]))
