"""Identify rank decisions forced by a complete delta and the size of the cached window."""

import argparse
from collections import Counter, defaultdict

import quantlib_calendar_data as files
import rank_observer_transfer as benchmark
import rank_transfer_data as data
from native_route_bench import OUT as RESULTS

OUT = RESULTS / "rank_evidence_bounds.json"

BASE = """
WITH changed AS (
  SELECT COALESCE(SUM(old_value IS NOT NULL AND (old_value,id) > (:old_score,:pivot)),0) AS old_ahead,
         COALESCE(SUM(new_value IS NOT NULL AND (new_value,id) > (:new_score,:pivot)),0) AS new_ahead,
         :old_size - count(old_value) AS stable_count
  FROM edits
), limits AS (
  SELECT new_ahead + CASE WHEN :new_score > :old_score THEN 0 ELSE :k-1-old_ahead END AS lo,
         new_ahead + CASE WHEN :new_score < :old_score THEN stable_count ELSE :k-1-old_ahead END AS hi,
         new_ahead - old_ahead AS edit_net
  FROM changed
)
SELECT CASE WHEN :new_score IS NULL OR (:value_required AND :new_score != :old_score) THEN 0
            WHEN :k-1 NOT BETWEEN lo AND hi THEN 0 WHEN lo=hi THEN 1 ELSE """
VISIBLE = BASE + "NULL END FROM limits"
SELECTIVE = BASE + "edit_net + (" + benchmark.STABLE_CHANGE + ")=0 END FROM limits"


def bounds_from_feed(changes, old_size, p):
    old, new = p["old_score"], p["new_score"]
    if new is None or (p["value_required"] and new != old):
        return False, None
    pivot, target = p["pivot"], p["k"] - 1
    before = sum(a is not None and (a, i) > (old, pivot) for i, a, b in changes)
    after = sum(b is not None and (b, i) > (new, pivot) for i, a, b in changes)
    stable_count = old_size - sum(a is not None for i, a, b in changes)
    old_stable_ahead = target - before
    lo = after + (0 if new > old else old_stable_ahead)
    hi = after + (stable_count if new < old else old_stable_ahead)
    if not lo <= target <= hi:
        return False, (lo, hi)
    return (True if lo == hi else None), (lo, hi)


def evaluate(windows):
    total, releases = Counter(), defaultdict(Counter)
    by_contract, witnesses = defaultdict(Counter), []
    for w in windows:
        changes = w.changes()
        evidence = benchmark.Evidence(w)
        try:
            for k in (1, 3, 5, 8):
                for require in (False, True):
                    p = data.request(w, k, require)
                    action, limits = bounds_from_feed(changes, len(w.before), p)
                    p_sql = p | {"old_size": len(w.before)}
                    from_sql, _, touches, error = evidence.query(VISIBLE, p_sql)
                    if error or touches or from_sql is not action:
                        raise ValueError(
                            f"Delta-only implementations disagree: {w.key()}"
                        )
                    resolved, steps, _, error = evidence.query(SELECTIVE, p_sql)
                    gold = data.correct(w, p)
                    if (
                        error
                        or resolved is not gold
                        or (action is not None and action is not gold)
                    ):
                        raise ValueError(
                            f"Rank certificate disagrees with observed answer: {w.key()}"
                        )
                    row = {
                        "n": 1,
                        "feed_proves_keep": action is True,
                        "feed_proves_refresh": action is False,
                        "needs_stable_count": action is None,
                        "ambiguous_keep": action is None and gold,
                        "ambiguous_refresh": action is None and not gold,
                        "selective_correct": resolved is gold,
                        "selective_vm_steps": steps,
                    }
                    for counts in (
                        total,
                        releases[w.release],
                        by_contract["id_and_score" if require else "id_only"],
                    ):
                        counts.update(row)
                    if action is None and len(witnesses) < 3:
                        witnesses.append(
                            {
                                "window": w.key(),
                                "rank": k,
                                "possible_counts": limits,
                                "correct_keep": gold,
                            }
                        )
        finally:
            evidence.close()
    return {
        "overall": total,
        "by_release": releases,
        "by_contract": by_contract,
        "examples": witnesses,
    }


def run():
    from gdp_vintage import VintageArchive
    from rank_observer_repair import FROZEN, unemployment_windows

    if not FROZEN.exists():
        raise ValueError("Freeze the prospective unemployment programs first")
    result = {
        "gdp": evaluate(data.windows(VintageArchive(), 2020, 2026)),
        "unemployment": evaluate(unemployment_windows()),
        "visibility": "Complete changed records, old window size and a valid old receipt. Stable scores are unrestricted integers.",
    }
    files.save(OUT, result)
    print(
        {name: result[name]["overall"] for name in ("gdp", "unemployment")}, flush=True
    )


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    run()
