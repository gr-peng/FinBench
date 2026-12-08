"""Evaluate previously admitted repairs on within-calendar-year suffixes of real releases."""

from collections import Counter, defaultdict

import quantlib_calendar_data as files
import receipt_format_transfer as transfer
import receipt_operational_regeneration as operational
import receipt_regex_compiler as regex
import receipt_regular_specs as spec

PROTOCOL = spec.PROTOCOL.parent / "calendar_reset_transfer_protocol.json"
OUT = spec.FROZEN.parent / "receipt_calendar_reset_benchmark.json"
TASK = "end_rebound"


def suffix(periods):
    if (
        not periods
        or tuple(sorted(periods)) != periods
        or len(set(periods)) != len(periods)
    ):
        raise ValueError("Expected ordered distinct observation ends")
    year = periods[-1][:4]
    return next(i for i, period in enumerate(periods) if period[:4] == year)


def only_difference(left, right, word):
    a = transfer.reachable(
        (left.start, right.start),
        lambda s, b: (left.moves[s[0]][b], right.moves[s[1]][b]),
        lambda s: (s[0] in left.accepting) != (s[1] in right.accepting),
    )
    return spec.witness(a, regex.compile_pattern(word)) is None


def queries(episodes, cutoff):
    rows = {"full": {}, "within_year": {}}
    for ep in episodes:
        start = suffix(ep.periods)
        indicator = (
            ep.key.split("/")[1]
            if ep.group != "production"
            else "industrial_production"
        )
        for stamp, values in zip(ep.releases[1:], ep.rows[1:], strict=True):
            if stamp <= cutoff:
                continue
            for name, i in (("full", 0), ("within_year", start)):
                dates = ep.periods[i:]
                vals = values[i:]
                key = (stamp, ep.group, indicator, dates, ep.threshold)
                old = rows[name].get(key)
                if old is not None and old[1] != vals:
                    raise ValueError(
                        "Identical public financial query yielded different source growths"
                    )
                rows[name][key] = ((old[0] if old else 0) + 1, vals)
    return rows


def score(machine, records):
    stats = Counter()
    by_width = defaultdict(Counter)
    by_source = defaultdict(Counter)
    example = None
    for key, (occ, values) in sorted(records.items()):
        stamp, source, indicator, periods, threshold = key
        word = tuple(int(v > threshold) for v in values)
        flag = transfer.truth(TASK, word)
        wrong = machine is not None and machine.flag(word) != flag
        row = dict(
            occurrences=occ,
            unique_queries=1,
            positives=occ * flag,
            wrong=occ * wrong,
            wrong_unique=int(wrong),
            abstain=occ * (machine is None),
        )
        stats.update(row)
        by_width[len(word)].update(row)
        by_source[source].update(row)
        if wrong and example is None:
            example = dict(
                date=stamp,
                source=source,
                indicator=indicator,
                periods=periods,
                threshold_ppm=threshold,
                growth_ppm=values,
                word=word,
                expected=flag,
                submitted=machine.flag(word),
            )
    return dict(
        stats=stats, by_width=by_width, by_source=by_source, first_error=example
    )


def run():
    original = files.load(operational.OUT)["decisions"]
    programs = files.load(operational.FROZEN)["policies"]
    triggers = files.load(operational.INCIDENTS)["incidents"]
    result = {}
    for group, episodes in operational.sources().items():
        incident = f"{group}/{TASK}"
        cohort = queries(episodes, triggers[incident]["cutoff"])
        for key, row in original.items():
            if not key.startswith(incident + "/"):
                continue
            machine = (
                operational.compile_submission(programs[key]["source"])
                if row["admitted"]
                else None
            )
            result[key] = dict(
                admitted=row["admitted"],
                equivalent=row["equivalent"],
                only_disagreement_is_001=only_difference(
                    machine, transfer.reference(TASK), "001"
                )
                if machine is not None
                else None,
                scores={
                    name: score(machine, records) for name, records in cohort.items()
                },
            )
    files.save(
        OUT,
        dict(
            protocol_sha256=files.sha(PROTOCOL.read_bytes()),
            source_decisions_sha256=files.sha(operational.OUT.read_bytes()),
            results=result,
        ),
    )
    print(
        "Calendar-year transfer",
        {
            k: v["scores"]["within_year"]["stats"]
            for k, v in result.items()
            if v["admitted"]
        },
        flush=True,
    )


if __name__ == "__main__":
    run()
