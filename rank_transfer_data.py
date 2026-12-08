"""Pair release-vintage economic rankings and build exactly matched alternative histories."""

import argparse
import json
import re
from dataclasses import dataclass
from datetime import date
from fractions import Fraction
from hashlib import sha256

import quantlib_calendar_data as files

ROOT = files.ROOT.parent / "rank_transfer"
PROTOCOL = ROOT / "protocol.json"
SOURCE = ROOT / "quantlib_source.json"
DEV = ROOT / "development.json"


def native_source(ql):
    cal = ql.WeekendsOnly()
    start = date(2022, 1, 10).toordinal()
    q = files.qdate(ql, start)
    rows = []
    for edits in ((), (3,), (5,), (3, 5), (7,), (13,), (2, 4)):
        cal.resetAddedAndRemovedHolidays()
        try:
            cal.addHoliday(files.qdate(ql, start + 2))
            before = files.ordinal(cal.advance(q, 4, ql.Days))
            changes = []
            for offset in edits:
                d = files.qdate(ql, start + offset)
                old = cal.isBusinessDay(d)
                files.toggle(cal, d)
                changes.append(
                    [
                        date.fromordinal(start + offset).isoformat(),
                        old,
                        cal.isBusinessDay(d),
                    ]
                )
            after = files.ordinal(cal.advance(q, 4, ql.Days))
            rows.append(
                {
                    "edits": changes,
                    "cached": date.fromordinal(before).isoformat(),
                    "after": date.fromordinal(after).isoformat(),
                }
            )
        finally:
            cal.resetAddedAndRemovedHolidays()
    return {
        "tool": "QuantLib 1.38 WeekendsOnly, Wednesday initially closed",
        "request": "fourth business day strictly after 2022-01-10",
        "native_records": rows,
    }


def quarter_id(q):
    return 4 * int(q[:4]) + int(q[-1]) - 1


def vintage_year(name):
    match = re.fullmatch(r"ROUTPUT(\d\d)Q[1-4]", name)
    if not match:
        raise ValueError(f"Unknown vintage {name}")
    n = int(match[1])
    return 1900 + n if n >= 65 else 2000 + n


def view_rows(archive, vintage, precision):
    from gdp_vintage import Query, reference, shift

    rows = {}
    for v, q in archive.cells:
        if v == vintage and (v, shift(q, -1)) in archive.cells:
            score = reference(archive, Query(v, q, "annualized"))
            rows[quarter_id(q)] = (
                score if precision == "ppm" else round(Fraction(score, 1000))
            )
    return rows


@dataclass
class Window:
    release: str
    width: int
    skip: int
    scope: str
    precision: str
    before: dict
    after: dict

    def changes(self):
        return [
            (i, self.before.get(i), self.after.get(i))
            for i in sorted(self.before.keys() | self.after.keys())
            if self.before.get(i) != self.after.get(i)
        ]

    def stable(self):
        return {i: v for i, v in self.before.items() if self.after.get(i) == v}

    def key(self):
        return f"{self.release}/{self.width}/{self.skip}/{self.scope}/{self.precision}"


def windows(archive, first_year, last_year):
    from functools import lru_cache

    @lru_cache(maxsize=6)
    def values(vintage, precision):
        return view_rows(archive, vintage, precision)

    for a, b in zip(archive.vintages, archive.vintages[1:]):
        if not first_year <= vintage_year(b) <= last_year:
            continue
        for width in (8, 20):
            for skip in (0, 8):
                for precision in ("ppm", "tenth"):
                    old, new = values(a, precision), values(b, precision)
                    old_ids = sorted(old, reverse=True)[skip : skip + width]
                    new_ids = sorted(new, reverse=True)[skip : skip + width]
                    if min(len(new_ids), len(old_ids)) != width:
                        continue
                    for scope, members in (("fixed", old_ids), ("rolling", new_ids)):
                        old_view = {i: old[i] for i in old_ids}
                        new_view = {i: new[i] for i in members if i in new}
                        yield Window(
                            f"{a}->{b}",
                            width,
                            skip,
                            scope,
                            precision,
                            old_view,
                            new_view,
                        )


def winner(rows, k):
    if len(rows) < k:
        return None
    return sorted(rows, key=lambda i: (rows[i], i), reverse=True)[k - 1]


def request(window, k, with_value):
    i = winner(window.before, k)
    old, new = window.before[i], window.after.get(i)
    return {
        "pivot": i,
        "old_score": old,
        "new_score": new,
        "k": k,
        "value_required": int(with_value),
    }


def correct(window, p):
    return winner(window.after, p["k"]) == p["pivot"] and (
        not p["value_required"] or p["old_score"] == p["new_score"]
    )


def visible_key(window, p):
    # Both worlds keep the same release, window, table size, receipt and complete edits.
    raw = json.dumps(
        [window.key(), len(window.before), len(window.after), p, window.changes()],
        sort_keys=True,
        separators=(",", ":"),
    )
    return sha256(raw.encode()).hexdigest()


def twin(window, p):
    old_score, new_score, pivot = p["old_score"], p["new_score"], p["pivot"]
    if new_score is None or old_score == new_score or p["value_required"]:
        return None
    observed = correct(window, p)
    stable = window.stable()
    # Count preference changes directly so the search never loops over economic score magnitudes.
    old_above = {i for i, v in window.before.items() if (v, i) > (old_score, pivot)}
    new_above = {i for i, v in window.after.items() if (v, i) > (new_score, pivot)}
    if abs(len(new_above) - (p["k"] - 1)) > 1:
        return None
    real_values = sorted(set(window.before.values()) | set(window.after.values()))
    thresholds = sorted(
        {old_score - 1, old_score + 1, new_score - 1, new_score + 1} - set(real_values)
    )
    for candidates in (real_values, thresholds):
        for i, v in sorted(stable.items()):
            if i == pivot:
                continue
            for replacement in candidates:
                if replacement == v or ((replacement, i) > (old_score, pivot)) != (
                    i in old_above
                ):
                    continue
                after_count = (
                    len(new_above)
                    - int(i in new_above)
                    + int((replacement, i) > (new_score, pivot))
                )
                if (after_count == p["k"] - 1) == observed:
                    continue
                alternate = Window(
                    window.release,
                    window.width,
                    window.skip,
                    window.scope,
                    window.precision,
                    window.before | {i: replacement},
                    window.after | {i: replacement},
                )
                if (
                    request(alternate, p["k"], False) != p
                    or visible_key(alternate, p) != visible_key(window, p)
                    or correct(alternate, p) == observed
                ):
                    raise ValueError(
                        "Twin does not preserve the accepted prior state and visible change feed"
                    )
                return alternate, {
                    "stable_period": i,
                    "old_value": v,
                    "replacement": replacement,
                    "replacement_seen_in_observed_scores": replacement in real_values,
                }
    return None


def training_example():
    from gdp_vintage import VintageArchive

    archive = VintageArchive()
    fallback = None
    for w in windows(archive, 2013, 2018):
        for k in (1, 3, 5, 8):
            p = request(w, k, False)
            if not correct(w, p) or p["old_score"] == p["new_score"]:
                continue
            payload = {
                "scope": w.key(),
                "receipt": p,
                "edits": w.changes(),
                "stable": sorted(w.stable().items()),
                "native_old_winner": p["pivot"],
                "native_new_winner": winner(w.after, k),
                "correct_reuse": True,
            }
            if fallback is None:
                fallback = payload
            lo, hi = sorted(
                ((p["old_score"], p["pivot"]), (p["new_score"], p["pivot"]))
            )
            if any(lo < (v, i) <= hi for i, v in w.stable().items()):
                return payload
    if fallback is None:
        raise ValueError("Missing prespecified development incident")
    return fallback


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", action="store_true")
    flags = parser.parse_args()
    if flags.source:
        files.save(SOURCE, files.native_worker("1.38", "rank"))
    else:
        files.save(DEV, training_example())
