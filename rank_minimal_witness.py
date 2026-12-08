"""Construct minimally changed latent histories for every ambiguous real ranking query."""

from collections import Counter

import quantlib_calendar_data as files
import rank_companyfacts as sec
import rank_evidence_bounds as bounds
import rank_transfer_data as data
import rank_world_induction as world
from native_route_bench import OUT as RESULTS

OUT = RESULTS / "rank_minimal_witness.json"


def construct(w, p):
    forced, limits = bounds.bounds_from_feed(w.changes(), len(w.before), p)
    if forced is not None:
        return None
    pivot, old, new = p["pivot"], p["old_score"], p["new_score"]
    desired = p["k"] - 1
    actual = sum((v, i) > (new, pivot) for i, v in w.after.items())
    targets = (
        [desired]
        if actual != desired
        else [n for n in (desired - 1, desired + 1) if limits[0] <= n <= limits[1]]
    )
    observed = sorted(set(w.before.values()) | set(w.after.values()))
    adjacent = sorted({old - 1, old + 1, new - 1, new + 1} - set(observed))
    alternatives = []
    for final in targets:
        increase = final > actual
        candidates = []
        for i, value in w.stable().items():
            if i == pivot or ((value, i) > (new, pivot)) == increase:
                continue
            for choices, is_observed in ((observed, True), (adjacent, False)):
                options = [
                    v
                    for v in choices
                    if ((v, i) > (old, pivot)) == ((value, i) > (old, pivot))
                    and ((v, i) > (new, pivot)) == increase
                ]
                if options:
                    chosen = min(options, key=lambda v: (abs(v - value), v))
                    candidates.append(
                        (not is_observed, abs(chosen - value), i, value, chosen)
                    )
                    break
        needed = abs(final - actual)
        if len(candidates) >= needed:
            selected = sorted(candidates)[:needed]
            alternatives.append(
                (
                    sum(row[0] for row in selected),
                    sum(row[1] for row in selected),
                    selected,
                )
            )
    if not alternatives:
        raise ValueError(
            f"Unable to construct a history attaining the identification bound: {w.key()}"
        )
    _, _, changes = min(alternatives)
    amended = {i: v for _, _, i, _, v in changes}
    other = data.Window(
        w.release,
        w.width,
        w.skip,
        w.scope,
        w.precision,
        w.before | amended,
        w.after | amended,
    )
    lower_bound = max(1, abs(actual - desired))
    if (
        len(changes) != lower_bound
        or data.request(other, p["k"], False) != p
        or data.visible_key(w, p) != data.visible_key(other, p)
        or data.correct(w, p) == data.correct(other, p)
    ):
        raise ValueError(
            "Counterfactual failed its unchanged-input, opposite-output or minimal-distance check"
        )
    return {
        "view": w.key(),
        "rank": p["k"],
        "pivot": pivot,
        "real_keep": data.correct(w, p),
        "visible_hash": data.visible_key(w, p),
        "minimum_stable_rows_changed": lower_bound,
        "all_replacements_seen_in_this_view": not any(x[0] for x in changes),
        "replacements": [
            {"id": i, "before": a, "alternative": b, "observed_in_view": not synthetic}
            for synthetic, _, i, a, b in changes
        ],
    }


def evaluate(windows, ranks):
    counts, histogram, records = Counter(), Counter(), []
    releases = set()
    for w in windows:
        for k in ranks:
            p = data.request(w, k, False)
            counts["identity_queries"] += 1
            record = construct(w, p)
            if record is None:
                continue
            records.append(record)
            releases.add(w.release)
            histogram[record["minimum_stable_rows_changed"]] += 1
            counts.update(
                ambiguous=1,
                all_scores_observed=record["all_replacements_seen_in_this_view"],
                real_keep=record["real_keep"],
            )
    return {
        "counts": counts,
        "release_dates_with_witnesses": len(releases),
        "minimum_changes_histogram": histogram,
        "records": records,
    }


def run():
    from gdp_vintage import VintageArchive
    from rank_observer_repair import unemployment_windows

    original, _, _ = sec.extract()
    extra, _, _ = sec.extract(world.TAGS)
    results = {
        "gdp": evaluate(data.windows(VintageArchive(), 2020, 2026), (1, 3, 5, 8)),
        "unemployment": evaluate(unemployment_windows(), (1, 3, 5, 8)),
        "assets_and_cash": evaluate(sec.replay(original), (1, 3, 5, 8)),
        "liabilities_and_equity": evaluate(sec.replay(extra, min_size=10), world.RANKS),
    }
    files.save(OUT, results)
    print(
        {n: (v["counts"], v["minimum_changes_histogram"]) for n, v in results.items()},
        flush=True,
    )


if __name__ == "__main__":
    run()
