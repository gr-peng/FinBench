"""Transfer frozen old-evidence writers to an independently enumerated population and two SEC metrics."""

import itertools
from collections import Counter, defaultdict

import quantlib_calendar_data as files
import rank_companyfacts as sec
import rank_transfer_data as data
import receipt_collision as collision
import receipt_design_bench as design
import receipt_search as search
import receipt_writer_agent as writer
from receipt_rank import Feed


def weight(i):
    return 1 + i % 7


def moment_twin(w, p, first):
    """Search an explicit nonnegative history preserving two aggregate SQL results."""
    pivot, k = p["pivot"], p["k"]
    ids = sorted(set(w.stable()) - {pivot})
    if any(v < 0 for i, v in first.before.items() if i not in ids):
        return None
    d0 = sum(first.before[i] - w.before[i] for i in ids)
    d1 = sum(weight(i) * (first.before[i] - w.before[i]) for i in ids)
    corrections = []
    if d0 == d1 == 0:
        corrections.append({})
    for i in ids:
        if weight(i) * d0 == d1:
            corrections.append({i: -d0})
    for i, j in itertools.combinations(ids, 2):
        a, b = weight(i), weight(j)
        if a == b:
            continue
        numerator = b * d0 - d1
        x, remainder = divmod(numerator, a - b)
        if not remainder:
            corrections.append({i: x, j: -d0 - x})
    candidates = []
    for corrections_on_rows in corrections:
        changes = {i: first.before[i] + corrections_on_rows.get(i, 0) for i in ids}
        if any(n < 0 for n in changes.values()):
            continue
        amended = {i: n for i, n in changes.items() if n != w.before[i]}
        distance = sum(abs(n - w.before[i]) for i, n in amended.items())
        candidates.append((len(amended), distance, tuple(sorted(amended.items()))))
    for _, _, pairs in sorted(set(candidates)):
        amended = dict(pairs)
        other = data.Window(
            w.release,
            w.width,
            w.skip,
            w.scope,
            w.precision,
            w.before | amended,
            w.after | amended,
        )
        if data.request(other, k, False) != p or data.correct(w, p) == data.correct(
            other, p
        ):
            continue
        if data.visible_key(w, p) != data.visible_key(other, p):
            raise ValueError(
                "The disclosures changed while searching for an aggregate collision"
            )
        return other
    return None


def words(run, programs, p):
    public = {k: v for k, v in p.items() if k != "new_score"}
    cache = {}
    outputs = {}
    for n, sql in programs.items():
        if sql not in cache:
            cache[sql] = run.call(sql, public, "old_rows", 2)
        outputs[n] = cache[sql]
    return outputs


def known_reader(spec, payload, feed, k, size):
    transform, left, right = spec
    if transform not in ("plus_high", "minus_low") or (left, right) != (-1, 0):
        raise ValueError("Writer is outside the proved interval encoding")
    shift = 1 if transform == "minus_low" else 0
    points = []
    for offset, value in zip((left, right), payload, strict=True):
        position = k + offset
        if 1 <= position < size:
            if value is None:
                raise ValueError("Missing required ranked value")
            points.append((position, value + shift))
        elif value is not None:
            raise ValueError("Out-of-range rank returned a finite value")
    return feed.decide(points)


def natural(windows, programs, fitted):
    selected = fitted["selected_all_worlds"]
    spec = fitted["specs"][selected]
    proved = bool(
        spec and spec[0] in ("plus_high", "minus_low") and spec[1:] == [-1, 0]
    )
    pairs = defaultdict(lambda: defaultdict(Counter))
    counts = Counter()
    reader = Counter()
    reader_by_tag = defaultdict(Counter)
    witnesses = []
    for w in windows:
        edits = w.changes()
        original = writer.Runner(w)
        try:
            for k in writer.RANKS:
                p = data.request(w, k, False)
                input_p = p | {"old_size": len(w.before)}
                all_words = words(original, programs, input_p)
                for amount in (False, True):
                    request = p | {"value_required": int(amount)}
                    feed = Feed.derive(edits, len(w.before), request)
                    if proved:
                        if amount:
                            pair, error = original.call(
                                programs["search/all_worlds"],
                                {
                                    key: v
                                    for key, v in input_p.items()
                                    if key != "new_score"
                                }
                                | {"value_required": 1},
                                "old_rows",
                                2,
                            )
                        else:
                            pair, error = all_words["search/all_worlds"]
                        if error:
                            raise ValueError(error)
                        action = known_reader(spec, pair, feed, k, len(w.before))
                        correct = data.correct(w, request)
                        if action is not None and action is not correct:
                            raise ValueError(
                                "Proved reader contradicted native ordering"
                            )
                        result = {
                            "n": 1,
                            "second_reads": action is None,
                            "zero_feed_uncertain": feed.decide(()) is None,
                            "old_nonnull_words": sum(v is not None for v in pair),
                            "incorrect_assertions": 0,
                        }
                        reader.update(result)
                        reader_by_tag[w.precision].update(result)
                if Feed.derive(edits, len(w.before), p).decide(()) is not None:
                    continue
                counts["eligible"] += 1
                first = writer.alternate(w, p)
                if not first:
                    raise ValueError("An ambiguous release lost its original witness")
                adaptive = moment_twin(w, p, first)
                for label, twin in (
                    ("fixed_pair", first),
                    ("equal_moments_pair", adaptive),
                ):
                    if twin is None:
                        continue
                    counts[label] += 1
                    if (
                        data.request(twin, k, False) != p
                        or data.correct(w, p) == data.correct(twin, p)
                        or data.visible_key(w, p) != data.visible_key(twin, p)
                    ):
                        raise ValueError(
                            "Alternate history failed the rank, feed or opposite-action check"
                        )
                    check = writer.Runner(twin)
                    try:
                        alt = words(check, programs, input_p)
                    finally:
                        check.close()
                    for name in programs:
                        a, err_a = all_words[name]
                        b, err_b = alt[name]
                        valid = not (err_a or err_b)
                        pairs[label][name].update(
                            n=1,
                            invalid=not valid,
                            identical=valid and a == b,
                            separated=valid and a != b,
                        )
                    if label == "equal_moments_pair":
                        a, e = all_words["linear_moments"]
                        b, f = alt["linear_moments"]
                        if e or f or a != b:
                            raise ValueError(
                                "A putative equal-moment witness failed the actual writer"
                            )
                        if any(record["metric"] == w.precision for record in witnesses):
                            continue
                        fix = writer.Runner(first)
                        try:
                            fixed, _ = words(
                                fix, {"x": programs["linear_moments"]}, input_p
                            )["x"]
                        finally:
                            fix.close()
                        if fixed != a:
                            witnesses.append(
                                {
                                    "metric": w.precision,
                                    "window": w.key(),
                                    "query": p,
                                    "feed_sha256": data.visible_key(w, p),
                                    "edits": edits,
                                    "real_correct": data.correct(w, p),
                                    "other_correct": data.correct(twin, p),
                                    "real_moments": a,
                                    "fixed_other_moments": fixed,
                                    "adaptive_other_moments": b,
                                    "amended_old_stable_rows": [
                                        [i, v, twin.before[i]]
                                        for i, v in sorted(w.before.items())
                                        if twin.before[i] != v
                                    ],
                                }
                            )
        finally:
            original.close()
    return {
        "counts": counts,
        "paired_writers": pairs,
        "witnesses": witnesses,
        "searched_writer_and_proved_reader": reader,
        "searched_reader_by_metric": reader_by_tag,
        "has_supported_decoder": proved,
    }


def run():
    model = files.load(collision.FROZEN)
    fitted = files.load(search.FROZEN)
    first = files.load(writer.FROZEN)
    if model["protocol_sha256"] != files.sha(collision.PROTOCOL.read_bytes()) or fitted[
        "protocol_sha256"
    ] != files.sha(search.PROTOCOL.read_bytes()):
        raise ValueError("Policy and protocol hashes differ")
    programs = (
        collision.CONTROLS
        | {f"flash/{k}": v for k, v in model["writers"].items()}
        | {
            "flash/original": first["programs"]["initial"]["write_sql"],
            **{
                "search/" + n: fitted["programs"][fitted["selected_" + n]]
                for n in ("all_worlds", "fixed_pairs")
            },
        }
    )
    small = {}
    for name, held_out in (("development", False), ("held_out", True)):
        scores, witnesses = collision.audit(programs, collision.universe(held_out))
        small[name] = {"scores": scores, "witnesses": witnesses}
    days, sources, raw = sec.extract(collision.TAGS)
    windows = list(sec.replay(days, min_size=8))
    general = design.evaluate(
        windows,
        files.load(design.FROZEN)["policies"],
        model["paired_programs"] | {"original": first["programs"]["initial"]},
        False,
    )
    evidence = natural(windows, programs, fitted)
    result = {
        "tags": collision.TAGS,
        "raw_sec_records": raw,
        "sources": sources,
        "finite": small,
        "sec": general,
        "natural_pairs": evidence,
        "model_sha256": files.sha(collision.FROZEN.read_bytes()),
        "search_sha256": files.sha(search.FROZEN.read_bytes()),
    }
    files.save(collision.OUT, result)
    print(
        "Held-out future ambiguity",
        {
            n: (s["ambiguous_worlds"], s["fixed_pairs_separated"])
            for n, s in small["held_out"]["scores"].items()
        },
        flush=True,
    )
    print(
        "New corporate metrics",
        general["tag_days"],
        evidence["counts"],
        evidence["searched_writer_and_proved_reader"],
        flush=True,
    )


if __name__ == "__main__":
    run()
