"""Use one observed label on an earlier slice of the transfer source, then freeze deployment."""

from collections import Counter, defaultdict
import random

import quantlib_calendar_data as files
import receipt_legacy_corporate as corporate
import receipt_legacy_data as data
import receipt_financial_labels as observed
import receipt_regular_specs as spec

PROTOCOL = spec.PROTOCOL.parent / "financial_acquisition_protocol.json"
OUT = spec.FROZEN.parent / "receipt_financial_acquisition_benchmark.json"


def dated_cohorts():
    groups = {k: defaultdict(Counter) for k in ("late_production", "corporate")}
    provenance = {}

    def add(ep, group):
        for stamp, values in zip(ep.releases, ep.rows, strict=True):
            word = tuple(int(x > ep.threshold) for x in values)
            groups[group][stamp][word] += 1
            provenance.setdefault(
                (group, stamp, word),
                dict(record=ep.key, threshold_ppm=ep.threshold, growth_ppm=values),
            )

    for ep in data.history({}, (12, 36), (1, 7), (-5000, 0, 2500, 10000)):
        if ep.group == "production" and ep.releases[0] >= "2015-01":
            add(ep, "late_production")
    for ep in corporate.windows({}):
        add(ep, "corporate")
    return groups, provenance


def split(dates):
    stamps = sorted(dates)
    cut = len(stamps) // 5
    if not 0 < cut < len(stamps):
        raise ValueError("Insufficient release dates for strict time split")
    calibration = [(s, dates[s]) for s in stamps[:cut]]
    held = Counter()
    for s in stamps[cut:]:
        held.update(dates[s])
    return (
        calibration,
        held,
        dict(
            first=stamps[0],
            last_calibration=stamps[cut - 1],
            first_test=stamps[cut],
            last_test=stamps[-1],
            calibration_dates=cut,
            held_dates=len(stamps) - cut,
        ),
    )


def labels(candidates, word):
    return {m.flag(word) for m in candidates}


def choose(candidates, calibration, policy, seed):
    if not candidates or policy in ("commit_first", "unanimity"):
        return None
    if policy == "disagreement":
        for stamp, counts in calibration:
            ambiguous = [w for w in counts if len(labels(candidates, w)) == 2]
            if ambiguous:
                return stamp, min(ambiguous, key=lambda w: (len(w), w))
        return None
    if policy == "random":
        options = [
            (d, w, n) for d, counts in calibration for w, n in sorted(counts.items())
        ]
        d, w, _ = random.Random(seed).choices(
            options, weights=[v[2] for v in options], k=1
        )[0]
        return d, w
    raise ValueError("Unknown historical label policy")


def deploy(task, candidates, held, policy):
    out = Counter(direct_correct=0, wrong=0, abstain=0, queries=0)
    for w, frequency in held.items():
        vote = labels(candidates[:1] if policy == "commit_first" else candidates, w)
        out["queries"] += frequency
        if len(vote) != 1:
            out["abstain"] += frequency
        elif next(iter(vote)) == spec.truth(task, w):
            out["direct_correct"] += frequency
        else:
            out["wrong"] += frequency
    return out


def run():
    frozen = files.load(spec.FROZEN)["programs"]
    start = files.load(observed.OUT)["groups"]
    stages = {}
    results = {}
    groups, provenance_by_word = dated_cohorts()
    for group, dates in groups.items():
        calibration, held, meta = split(dates)
        stages[group] = dict(
            meta,
            calibration_occurrences=sum(sum(v.values()) for _, v in calibration),
            test_occurrences=sum(held.values()),
        )
        for task in spec.TASKS:
            machines, provenance, _ = observed.pool(task, frozen)
            if {str(k): v for k, v in provenance.items()} != start[task]["provenance"]:
                raise ValueError("Changed original candidate order")
            candidates = [machines[i] for i in start[task]["exhaustive_ids"]]
            for policy in ("commit_first", "unanimity", "disagreement", "random"):
                for seed in range(16 if policy == "random" else 1):
                    query = choose(
                        candidates, calibration, policy, observed.seed_int(task, seed)
                    )
                    survivors = candidates
                    response = None
                    if query is not None:
                        stamp, w = query
                        response = dict(
                            date=stamp,
                            word=w,
                            label=spec.truth(task, w),
                            source=provenance_by_word[group, stamp, w],
                        )
                        survivors = [
                            h for h in candidates if h.flag(w) == response["label"]
                        ]
                    score = deploy(task, survivors, held, policy)
                    results[f"{group}/{task}/{policy}/{seed}"] = dict(
                        score,
                        labels_purchased=query is not None,
                        surviving=len(survivors),
                        question=response,
                    )
    files.save(
        OUT,
        dict(
            splits=stages,
            results=results,
            protocol_sha256=files.sha(PROTOCOL.read_bytes()),
            base_sha256=files.sha(observed.OUT.read_bytes()),
        ),
    )
    print("New-source historical calibration", stages, flush=True)
    for group in stages:
        print(
            group,
            {
                p: results[f"{group}/adjacent/{p}/0"]
                for p in ("commit_first", "unanimity", "disagreement")
            },
            flush=True,
        )


if __name__ == "__main__":
    run()
