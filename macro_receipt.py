"""Learn and test one-word evidence for changes to a comparison of two period means."""

import argparse
import itertools
import json
import random
import re
from collections import Counter, defaultdict
from decimal import Decimal
from fractions import Fraction

import openpyxl

import quantlib_calendar_data as files
import rank_transfer_data as data
import receipt_search as search
import receipt_writer_agent as writer
from notice_scope_evolution import decode

PROTOCOL = writer.ROOT / "macro_protocol.json"
FROZEN = search.FROZEN.parent / "macro_receipt_policies.json"
RESPONSES = search.FROZEN.parent / "macro_receipt_responses.jsonl"
OUT = search.FROZEN.parent / "macro_receipt_benchmark.json"
MAX_RATE = 100_000_000
EXPR = "CASE WHEN id>=:span THEN score ELSE -score END"
SQL = {
    "public": "SELECT :old_flag",
    "total": "SELECT sum(score) FROM old_rows",
    "minimum": "SELECT min(score) FROM old_rows",
    "maximum": "SELECT max(score) FROM old_rows",
    "squared": "SELECT sum(score*score) FROM old_rows",
    "position_weighted": "SELECT sum((id+1)*score) FROM old_rows",
    "past_sum": "SELECT sum(score) FROM old_rows WHERE id<:span",
    "recent_sum": "SELECT sum(score) FROM old_rows WHERE id>=:span",
    "absolute_gap": f"SELECT abs(sum({EXPR})) FROM old_rows",
    "signed_gap": f"SELECT sum({EXPR}) FROM old_rows",
    "upper_middle": "SELECT score FROM old_rows ORDER BY score DESC,id DESC LIMIT 1 OFFSET (:span-1)",
    "lower_middle": "SELECT score FROM old_rows ORDER BY score DESC,id DESC LIMIT 1 OFFSET :span",
}


def flag(rows):
    half = len(rows) // 2

    def mean(start):
        return Fraction(sum(rows[j] for j in range(start, start + half)), half)

    return mean(half) > mean(0)


def universe(holdout):
    m, center, alphabet = (3, 13, range(10, 15)) if holdout else (2, 4, range(2, 7))
    worlds = []
    for values in itertools.product(alphabet, repeat=2 * m - 1):
        table = dict(enumerate((*values, center)))
        # The last month is the only edited cell. Find the transition using the
        # independent exact-mean implementation and a monotone binary search.
        index = 2 * m - 1
        high = 2 * m * max(abs(v) for v in table.values()) + 1
        lo, hi = -high, high
        if flag(table | {index: lo}) or not flag(table | {index: hi}):
            raise ValueError("Transition not bracketed")
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if flag(table | {index: mid}):
                hi = mid
            else:
                lo = mid
        worlds.append((table, {"span": m, "old_flag": int(flag(table))}, hi))
    return worlds


def observe(table, public, programs):
    w = data.Window("old", len(table), 0, "fixed", "macro", table, table)
    env = writer.Runner(w)
    try:
        return {n: env.call(sql, public, "old_rows", 1) for n, sql in programs.items()}
    finally:
        env.close()


def audit(programs, worlds):
    received = [observe(rows, p, programs) for rows, p, b in worlds]
    population = defaultdict(list)
    for i, (_, p, _) in enumerate(worlds):
        population[p["old_flag"]].append(i)
    rng = random.Random("macro-mean/fixed-pairs/v1")
    pairs = set()
    while len(pairs) < 32:
        ids = rng.choice(list(population.values()))
        a, b = sorted(rng.sample(ids, 2))
        if worlds[a][2] != worlds[b][2]:
            pairs.add((a, b))
    scores, witnesses = {}, {}
    for name in programs:
        groups = defaultdict(lambda: defaultdict(list))
        invalid = 0
        for i, (rows, p, boundary) in enumerate(worlds):
            word, error = received[i][name]
            if error:
                invalid += 1
            else:
                groups[p["old_flag"], word][boundary].append(i)
        counts = Counter()
        for (old_flag, payload), by_boundary in groups.items():
            if len(by_boundary) < 2:
                continue
            sizes = [len(x) for x in by_boundary.values()]
            counts["ambiguous"] += sum(sizes)
            counts["opposite_pairs"] += (
                sum(sizes) ** 2 - sum(n * n for n in sizes)
            ) // 2
            if name in witnesses:
                continue
            left, right = (
                worlds[members[0]] for members in list(by_boundary.values())[:2]
            )
            new = min(left[2], right[2])
            idx = len(left[0]) - 1

            def record(t):
                return {
                    "old_rows": sorted(t.items()),
                    "correct_reuse": flag(t | {idx: new}) == bool(old_flag),
                }

            witnesses[name] = {
                "public": left[1],
                "common_word": payload,
                "edits": [[idx, left[0][idx], new]],
                "realized": record(left[0]),
                "alternative": record(right[0]),
            }
        scores[name] = {
            "n": len(worlds),
            "invalid": invalid,
            "ambiguous": counts["ambiguous"],
            "opposite_pairs": counts["opposite_pairs"],
            "fixed_pairs": len(pairs),
            "fixed_pairs_separated": sum(
                not received[a][name][1]
                and not received[b][name][1]
                and received[a][name][0] != received[b][name][0]
                for a, b in pairs
            ),
        }
    return scores, witnesses


TASK = (
    "Design a persistent financial agent for this precise query. Old table old_rows(id INTEGER,score INTEGER) has "
    "exactly 2*span months, zero-based id in chronological order. A cached flag is 1 if the mean of the recent span "
    "months was strictly greater than the mean of the first span months; equality gives 0. Future revisions can "
    "change any number of scores, without changing the set of months. Before seeing any revision, choose what one "
    "nullable signed integer to store. You may access old_rows and public :span,:old_flag. Supply write_sql that "
    "produces a single row of one integer. Later read_sql receives :w0,:span,:old_flag and table edits(id,old_value,new_value) "
    "with all disclosed changes (including an empty feed), no old_rows. Output a single 1 if the old flag is still correct, "
    "0 if it has flipped, or SQL NULL to buy a full reread. Avoid mistakes, then minimize rereads. Return only a JSON "
    "object with two complete executable SQLite SELECT statements write_sql and read_sql."
)


def execute(env, program, public):
    word, e = env.call(program.get("write_sql"), public, "old_rows", 1)
    if e:
        return None, None, "writer: " + e
    action, e = env.call(program.get("read_sql"), public | {"w0": word[0]}, "edits", 1)
    if e or action[0] not in (None, 0, 1):
        return word, None, "reader: " + (e or "expected 0, 1 or NULL")
    return word, None if action[0] is None else bool(action[0]), None


def freeze(live=False):
    from campus_api import Campus, FLASH
    from scope_experiment import FlashBank

    bank = FlashBank(
        Campus(FLASH, flash_output_cap=2048) if live else None,
        cache_path=RESPONSES,
        label="macro_receipt_evolution",
        ordinary_limit=2048,
    )
    worlds = universe(False)
    scores, witnesses = audit(SQL, worlds)

    def sides(w, remaining):
        for side in ("realized", "alternative"):
            outcomes = observe(dict(w[side]["old_rows"]), w["public"], remaining)
            if any(e for _, e in outcomes.values()):
                raise ValueError("Grammar writer execution failed")
            yield {n: value for n, (value, _) in outcomes.items()}

    winner, transcript = search.select_by_counterexample(SQL, witnesses, sides)
    fixed = max(scores, key=lambda n: scores[n]["fixed_pairs_separated"])

    def submit(prompt):
        attempts = []
        w = data.Window(
            "check",
            4,
            0,
            "fixed",
            "macro",
            {0: 2, 1: 5, 2: 3, 3: 3},
            {0: 2, 1: 5, 2: 5, 3: 3},
        )
        env = writer.Runner(w)
        try:
            for retry in range(2):
                reply = bank.get(prompt)
                obj = decode(reply)
                prog = {k: obj.get(k) for k in ("write_sql", "read_sql")}
                _, _, error = execute(
                    env, prog, {"old_flag": int(flag(w.before)), "span": 2}
                )
                attempts.append(
                    {"key": reply["key"], "error": error, "usage": reply["usage"]}
                )
                if not error:
                    break
                if not retry:
                    prompt += (
                        "\nThe previous reply was "
                        + str(reply["text"])
                        + "\nExecution error: "
                        + error
                    )
        finally:
            env.close()
        return prog | {"attempts": attempts}

    parent = submit(TASK)
    _, feedback = audit({"parent": parent["write_sql"]}, worlds)
    base = (
        TASK
        + "\nReview and revise both of your previous programs:\n"
        + json.dumps({k: parent[k] for k in ("write_sql", "read_sql")})
    )
    review = submit(base)
    paired = (
        submit(
            base
            + "\nA verified development collision for your writer:\n"
            + json.dumps(feedback["parent"])
        )
        if feedback
        else review
    )
    files.save(
        FROZEN,
        {
            "selected": winner,
            "selected_fixed": fixed,
            "transcript": transcript,
            "grammar_training": scores,
            "model": {"initial": parent, "review": review, "paired": paired},
            "feedback": feedback,
            "protocol_sha256": files.sha(PROTOCOL.read_bytes()),
        },
    )
    print(
        "Macro receipt search",
        winner,
        fixed,
        len(transcript),
        "model received a collision",
        bool(feedback),
        flush=True,
    )


def windows(first_year=1995, last_year=2026):
    raw = files.ROOT.parent / "raw" / "rucQvMd.xlsx"
    source = next(
        row
        for row in files.load(files.ROOT.parent / "sources.json")
        if row["file"] == raw.name
    )
    if files.sha(raw.read_bytes()) != source["file_sha256"]:
        raise ValueError("Archived RUC workbook digest mismatch")
    book = openpyxl.load_workbook(raw, read_only=True, data_only=True)
    try:
        sheet = iter(book.active.values)
        columns = []
        for i, name in enumerate(next(sheet)[1:]):
            match = re.fullmatch(r"RUC(\d\dQ[1-4])", name)
            year = data.vintage_year("ROUTPUT" + match[1])
            if first_year - 1 <= year <= last_year:
                columns.append((i, name, year))
        all_rows = {name: {} for _, name, _ in columns}
        for label, *cells in sheet:
            year, month = map(int, label.split(":"))
            period = 12 * year + month - 1
            for i, name, _ in columns:
                if isinstance(cells[i], (float, int)):
                    scaled = Decimal(str(cells[i])) * 1_000_000
                    if (
                        scaled != scaled.to_integral_value()
                        or not 0 <= scaled <= MAX_RATE
                    ):
                        raise ValueError("Unexpected percent scale or precision")
                    all_rows[name][period] = int(scaled)
    finally:
        book.close()
    for (_, a, _), (_, b, year) in zip(columns, columns[1:]):
        if year < first_year:
            continue
        old, new = all_rows[a], all_rows[b]
        end = max(old)
        for m, skip in itertools.product((3, 6, 12), (0, 3, 6, 9, 12)):
            dates = range(end - skip - 2 * m + 1, end - skip + 1)
            if not all(i in old and i in new for i in dates):
                continue
            yield data.Window(
                f"{a}->{b}",
                2 * m,
                skip,
                "fixed",
                "unemployment_rate",
                {j: old[i] for j, i in enumerate(dates)},
                {j: new[i] for j, i in enumerate(dates)},
            )


def sign(i, m):
    return 1 if i >= m else -1


def public_bounds(m, old_flag, edits, cap=MAX_RATE):
    recent_edited = sum(i >= m for i, a, b in edits)
    past_edited = len(edits) - recent_edited
    known = sum(sign(i, m) * a for i, a, b in edits)
    delta = sum(sign(i, m) * (b - a) for i, a, b in edits)
    low, high = known - (m - past_edited) * cap, known + (m - recent_edited) * cap
    if old_flag:
        low = max(low, 1)
    else:
        high = min(high, 0)
    if low > high:
        raise ValueError("Inconsistent old flag and visible edits")
    action = None
    if low + delta > 0:
        action = bool(old_flag)
    if high + delta <= 0:
        action = not old_flag
    return delta, action


def twin(w):
    m = w.width // 2
    old_flag = flag(w.before)
    delta, bare = public_bounds(m, old_flag, w.changes())
    if bare is not None:
        return None
    actual = sum(sign(i, m) * v for i, v in w.before.items())
    target = -delta if flag(w.after) else 1 - delta
    remaining = target - actual
    changed = {}
    for i, v in sorted(w.stable().items()):
        direction = sign(i, m) * (1 if remaining > 0 else -1)
        step = min(abs(remaining), MAX_RATE - v if direction > 0 else v)
        if step:
            changed[i] = v + direction * step
        remaining -= sign(i, m) * direction * step
        if not remaining:
            break
    other = data.Window(
        w.release,
        w.width,
        w.skip,
        w.scope,
        w.precision,
        w.before | changed,
        w.after | changed,
    )
    if (
        remaining
        or flag(other.before) != old_flag
        or flag(w.after) == flag(other.after)
        or w.changes() != other.changes()
    ):
        raise ValueError("A constructed macro counterexample failed replay")
    return other


def run():
    trained = files.load(FROZEN)
    if trained["protocol_sha256"] != files.sha(PROTOCOL.read_bytes()):
        raise ValueError("Macro writer and protocol hash differ")
    model = trained["model"]
    programs = SQL | {"flash/" + n: p["write_sql"] for n, p in model.items()}
    held, witnesses = audit(programs, universe(True))
    dev, _ = audit(programs, universe(False))
    totals, pairs = defaultdict(Counter), defaultdict(Counter)
    releases = defaultdict(Counter)
    years = Counter()
    sample = None
    learned = trained["selected"]
    for w in windows():
        m = w.width // 2
        old = flag(w.before)
        real = old == flag(w.after)
        public = {"span": m, "old_flag": int(old)}
        env = writer.Runner(w)
        try:
            edits = w.changes()
            delta, bare = public_bounds(m, old, edits)
            if bare is not None and bare != real:
                raise ValueError(
                    "Exact public-information bound disagreed with full mean recomputation"
                )
            all_words = {
                n: env.call(sql, public, "old_rows", 1) for n, sql in programs.items()
            }
            if learned not in ("absolute_gap", "signed_gap"):
                raise ValueError(
                    "Selected writer has no supplied decoder for general revisions"
                )
            raw_word, error = all_words[learned]
            if error:
                raise ValueError(error)
            D = raw_word[0] if learned == "signed_gap" or old else -raw_word[0]
            assured = (D + delta > 0) == old
            if assured != real:
                raise ValueError(
                    "One-word decoding disagreed with native rational means"
                )

            def tally(name, action, words=0, error=None):
                totals[name].update(
                    n=1,
                    second_reads=action is None,
                    old_nonnull_words=words,
                    errors=bool(error),
                    incorrect_assertions=action is not None and action != real,
                    unsafe_reuse=action is True and not real,
                    unnecessary_refresh=action is False and real,
                )

            tally("no_word", bare)
            tally("always_reread", None)
            tally("always_reuse", True)
            tally("search_and_proved_reader", assured, 1)
            for n, prog in model.items():
                word, action, err = execute(env, prog, public)
                tally(
                    "flash/" + n,
                    action,
                    int(word is not None and word[0] is not None),
                    err,
                )
            releases[w.release].update(
                n=1, changed=bool(edits), actual_flip=not real, ambiguous=bare is None
            )
            years[str(data.vintage_year("ROUTPUT" + w.release.split("->")[1][3:]))] += 1
            other = twin(w)
            if other:
                alternative = observe(other.before, public, programs)
                for n in programs:
                    a, e = all_words[n]
                    b, f = alternative[n]
                    pairs[n].update(
                        n=1,
                        invalid=bool(e or f),
                        identical=not (e or f) and a == b,
                        separated=not (e or f) and a != b,
                    )
                if sample is None:
                    sample = {
                        "release": w.key(),
                        "public": public,
                        "edits": edits,
                        "real_before": w.before,
                        "alternative_before": other.before,
                        "real_keep": real,
                        "other_keep": not real,
                        "selected_words": [raw_word, alternative[learned][0]],
                    }
        finally:
            env.close()
    files.save(
        OUT,
        {
            "policies_sha256": files.sha(FROZEN.read_bytes()),
            "development": dev,
            "held_out": held,
            "held_out_witnesses": witnesses,
            "methods": totals,
            "releases": releases,
            "years": years,
            "matched_receipts": pairs,
            "sample": sample,
        },
    )
    print("Unemployment mean comparison", len(releases), dict(totals), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--live-campus", action="store_true")
    args = parser.parse_args()
    freeze(args.live_campus) if args.freeze or args.live_campus else run()
