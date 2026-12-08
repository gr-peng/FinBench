"""Separate post-upgrade decoder trust, audit spend and errors."""

import argparse
from collections import Counter

import vintage_queue_codec_learning as codec
import vintage_queue_codec_learning_experiment as study

OUT = study.SUMMARY.with_name(f"{study.NAME}_diagnostic.json")


def check_model():
    known = study.files.load(study.DEVELOPMENT)
    guesses = study.model_result()["predictions"]
    result = {}
    for regime, rows in known.items():
        mask = guesses[regime]["candidate"]
        counterexamples = [r["code"] for r in rows if mask is not None and
                           codec.convert(mask, r["code"], r["input"]) != r["output"]]
        result[regime] = dict(mask=mask, test_examples=len(rows), counterexamples=counterexamples,
                              supported_by_logs=mask is not None and not counterexamples)
    return result


def audit():
    for path, digest in study.files.load(study.SEAL).items():
        if study.files.sha((study.ROOT / path).read_bytes()) != digest:
            raise ValueError(f"Codec experiment input changed: {path}")
    traces = study.files.load(study.TRACE)
    regimes, panels, discovery = {}, {}, {}
    for profile, variants in traces.items():
        mode = profile.split("/")[2]
        group = regimes.setdefault(mode, {})
        panels[profile], discovery[profile] = {}, {}
        for method, rows in variants.items():
            if mode != "stable":
                rows = [r for r in rows if r["upgraded"]]
            eligible = Counter()
            first = None
            for i, r in enumerate(rows):
                checked = r["audit"]
                alarm = bool(checked and checked["alarm"])
                if alarm and first is None:
                    first = i + 1
                eligible.update(rows=1, net=r["net"], gross=r["gross"], paid=r["paid"], audits=bool(checked),
                                alarms=alarm, wrong_signature=r["wrong_signature"],
                                bad_interval=r["bad_interval"], wrong_decision=r["wrong_decision"],
                                unsupported_approval=r["unsupported_approval"],
                                reconstructed=sum(s["kind"] == "reconstructed" for s in r["steps"]))
            panels[profile][method], discovery[profile][method] = dict(eligible), first
            group.setdefault(method, Counter()).update(eligible)
    return dict(post_only={k: {m: dict(c) for m, c in v.items()} for k, v in regimes.items()},
                panels=panels, first_alarm=discovery, learned_programs=check_model(),
                source=study.files.sha(study.SEAL.read_bytes()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    summary = audit()
    if args.record:
        study.record(OUT, summary)
    elif summary != study.files.load(OUT):
        raise ValueError("Post-upgrade comparison did not reproduce")
    print(summary["learned_programs"])
