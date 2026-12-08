"""Replay a launch gate conditioned only on scoped decoder evidence."""

import argparse
from collections import Counter

import vintage_queue_codec_learning as codec
import vintage_queue_codec_learning_experiment as study

OUT = study.SUMMARY.with_name(f"{study.NAME}_admission.json")


def replay_gate(rows, require, tariff):
    aggregate = Counter()
    seen = set()
    for row in rows:
        audit = row["audit"]
        if audit and audit["wire"] != codec.MATCH:
            seen.add(audit["context"])
        fee = tariff if audit else 0.
        if len(seen) >= require:
            aggregate.update(launched=1, paid=row["paid"], net=row["net"], gross=row["gross"],
                             wrong_signature=row["wrong_signature"], wrong_decision=row["wrong_decision"],
                             unsupported_approval=row["unsupported_approval"])
        else:
            # No shadow is launched, but the scheduled independent audit still costs money.
            aggregate.update(deferred=1, paid=fee, net=-fee)
        aggregate.update(offered=1, audited=int(audit is not None))
    return dict(aggregate)


def collect():
    seal = study.files.load(study.SEAL)
    for key, expected in seal.items():
        if study.files.sha((study.ROOT / key).read_bytes()) != expected:
            raise ValueError(f"Decoder adoption score input changed: {key}")
    data = study.files.load(study.TRACE)
    fee = study.files.load(study.PROTOCOL)["dual_read_price"]
    results, profiles = {}, {}
    for profile, variants in data.items():
        # Only these arms expose a new edition ID at the controlled update.
        regime = profile.split("/")[2]
        if regime not in ("announced", "outside"):
            continue
        profiles[profile] = {}
        scopes = results.setdefault(regime, {})
        for method in ("fieldwise", "points"):
            samples = [row for row in variants[method] if row["upgraded"]]
            for need in (0, 2, 3, 4):
                label = f"{method}/min{need}"
                numbers = replay_gate(samples, need, fee)
                profiles[profile][label] = numbers
                scopes.setdefault(label, Counter()).update(numbers)
    return dict(profiles=profiles, regimes={m: {k: dict(v) for k, v in rows.items()} for m, rows in results.items()},
                source=study.files.sha(study.SEAL.read_bytes()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    options = parser.parse_args()
    report = collect()
    if options.record:
        study.record(OUT, report)
    elif report != study.files.load(OUT):
        raise ValueError("The codec-conditioned launch results did not reproduce")
    for regime, variants in report["regimes"].items():
        print(regime, {label: (x["net"], x.get("launched", 0), x.get("wrong_signature", 0)) for label, x in variants.items()})
