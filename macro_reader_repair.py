"""Repair a reader while the model's previously sufficient old-data writer stays frozen."""

import argparse
import itertools
import json
from collections import Counter, defaultdict
from functools import lru_cache

import macro_receipt as macro
import quantlib_calendar_data as files
import rank_transfer_data as data
import receipt_writer_agent as writer
from notice_scope_evolution import decode

ROOT = macro.FROZEN.parent
PROTOCOL = writer.ROOT / "reader_protocol.json"
RESPONSES = ROOT / "macro_reader_repair_responses.jsonl"
FROZEN = ROOT / "macro_reader_repair_policies.json"
OUT = ROOT / "macro_reader_repair_benchmark.json"
FORMS = ("signed", "negated", "magnitude")
NULLS = ("missing", "zero")


def decode_word(form, nulls, word, old, delta):
    if word is None:
        if nulls == "missing":
            return None
        word = 0
    if form == "signed":
        gap = word
    elif form == "negated":
        gap = -word
    elif form == "magnitude":
        gap = abs(word) if old else -abs(word)
    else:
        raise ValueError("Unknown scalar decoding")
    return ((gap + delta) > 0) == bool(old)


def development(parent):
    counts = defaultdict(Counter)
    feedback = None
    for rows, public, _ in macro.universe(False):
        idx = len(rows) - 1
        old = bool(public["old_flag"])
        for value in sorted(range(-12, 21), key=lambda x: (abs(x - rows[idx]), x)):
            w = data.Window(
                "development", len(rows), 0, "fixed", "means", rows, rows | {idx: value}
            )
            env = writer.Runner(w)
            try:
                word, action, error = macro.execute(env, parent, public)
            finally:
                env.close()
            if error or word is None:
                raise ValueError("Initial model program cannot run on development")
            target = macro.flag(w.after) == old
            if feedback is None and action is not None and action != target:
                feedback = {
                    "old_rows": sorted(rows.items()),
                    "public": public,
                    "stored_word": word[0],
                    "edits": w.changes(),
                    "incorrect_reuse": action,
                    "correct_reuse": target,
                }
            for form, nulls in itertools.product(FORMS, NULLS):
                ans = decode_word(form, nulls, word[0], old, value - rows[idx])
                counts[form + "/" + nulls].update(
                    n=1, wrong=ans is not None and ans != target, rereads=ans is None
                )
    best = min((v["wrong"], v["rereads"]) for v in counts.values())
    tied = [n for n, v in counts.items() if (v["wrong"], v["rereads"]) == best]
    return tied, counts, feedback


def reader_prompt(parent):
    return (
        "Repair a persistent financial agent's SQLite reader. old_rows contains 2*span chronological integer values "
        "at id=0,...,2*span-1. The cached :old_flag says whether the mean of the later span was STRICTLY greater "
        "than that of the earlier span. The following immutable old writer produced one nullable integer :w0. A later "
        "release only changes values, never the set of months. Your reader sees :span,:old_flag,:w0 and edits(id,old_value,new_value) "
        "with ALL revisions including possibly none, and no old_rows. Return 1 iff the cached flag is still correct, "
        "0 when it flipped, and NULL only to buy a full reread. Return JSON with ONE key read_sql and one complete SQLite "
        "SELECT string. Write the reader for the exact representation in this frozen writer.\nWriter: "
        + parent["write_sql"]
        + "\nPrevious reader: "
        + parent["read_sql"]
    )


def submit_reader(bank, parent, question):
    check = data.Window(
        "syntax",
        4,
        0,
        "fixed",
        "means",
        {0: 2, 1: 5, 2: 3, 3: 3},
        {0: 2, 1: 5, 2: 5, 3: 3},
    )

    env = writer.Runner(check)
    attempts = []
    try:
        for retry in range(2):
            reply = bank.get(question)
            sql = decode(reply).get("read_sql")
            program = {"write_sql": parent["write_sql"], "read_sql": sql}
            _, _, err = macro.execute(env, program, {"span": 2, "old_flag": 0})
            attempts.append(
                {"key": reply["key"], "usage": reply["usage"], "error": err}
            )
            if not err:
                break
            if not retry:
                question += (
                    "\nEarlier response: "
                    + str(reply["text"])
                    + "\nExecution error: "
                    + err
                )
    finally:
        env.close()
    return program | {"attempts": attempts}


def freeze(live=False):
    from campus_api import Campus, FLASH
    from scope_experiment import FlashBank

    parent = files.load(macro.FROZEN)["model"]["initial"]
    tied, scored, feedback = development(parent)
    bank = FlashBank(
        Campus(FLASH, flash_output_cap=2048) if live else None,
        cache_path=RESPONSES,
        label="macro_reader_targeted_repair",
        ordinary_limit=2048,
    )
    prompt = reader_prompt(parent)
    blind = submit_reader(bank, parent, prompt)
    targeted = (
        submit_reader(
            bank,
            parent,
            prompt + "\nExecution on a development example:\n" + json.dumps(feedback),
        )
        if feedback
        else blind
    )
    files.save(
        FROZEN,
        {
            "calibrated": tied[0],
            "ties": tied,
            "development": scored,
            "feedback": feedback,
            "readers": {"blind_reader": blind, "targeted_reader": targeted},
            "writer_sha256": files.sha(parent["write_sql"].encode()),
            "protocol_sha256": files.sha(PROTOCOL.read_bytes()),
        },
    )
    print("Frozen reader repair", tied, "execution example", bool(feedback), flush=True)


def output_windows(first_year=2000, last_year=2026):
    from gdp_vintage import VintageArchive

    archive = VintageArchive()

    @lru_cache(maxsize=3)
    def series(vintage):
        return data.view_rows(archive, vintage, "ppm")

    for a, b in zip(archive.vintages, archive.vintages[1:]):
        if not first_year <= data.vintage_year(b) <= last_year:
            continue
        old, new = series(a), series(b)
        end = max(old)
        for m, skip in itertools.product((2, 4, 6), (0, 2, 4, 6)):
            quarters = range(end - skip - 2 * m + 1, end - skip + 1)
            if not all(i in old and i in new for i in quarters):
                continue
            yield data.Window(
                f"{a}->{b}",
                2 * m,
                skip,
                "fixed",
                "real_output_growth",
                {j: old[i] for j, i in enumerate(quarters)},
                {j: new[i] for j, i in enumerate(quarters)},
            )


def unbounded(m, old, edits, delta):
    if len(edits) == 2 * m:
        d = sum(macro.sign(i, m) * b for i, a, b in edits)
        return (d > 0) == old
    if (old and delta >= 0) or (not old and delta <= 0):
        return True
    return None


def evaluate(windows, training, original, rates):
    programs = {
        "original": original["initial"],
        "prior_joint_review": original["review"],
    } | training["readers"]
    totals = defaultdict(Counter)
    releases = defaultdict(Counter)
    form, nulls = training["calibrated"].split("/")
    for w in windows:
        m = w.width // 2
        old = macro.flag(w.before)
        public = {"span": m, "old_flag": int(old)}
        real = old == macro.flag(w.after)
        edits = w.changes()
        delta = sum(macro.sign(i, m) * (b - a) for i, a, b in edits)
        bare = (
            macro.public_bounds(m, old, edits)[1]
            if rates
            else unbounded(m, old, edits, delta)
        )
        env = writer.Runner(w)
        try:
            stored, err = env.call(
                original["initial"]["write_sql"], public, "old_rows", 1
            )
            if err:
                raise ValueError(err)
            calibrated = decode_word(form, nulls, stored[0], old, delta)
            if (bare is not None and bare != real) or (
                calibrated is not None and calibrated != real
            ):
                raise ValueError(
                    "Independent mean recomputation disagreed with the derived decoder"
                )

            def tally(n, action, error=None):
                totals[n].update(
                    n=1,
                    rereads=action is None,
                    incorrect=action is not None and action != real,
                    unsafe_reuse=action is True and not real,
                    unnecessary_refresh=action is False and real,
                    program_errors=bool(error),
                )

            tally("no_word", bare)
            tally("calibrated", calibrated)
            tally("always_reuse", True)
            releases[w.release].update(
                n=1,
                actual_flips=not real,
                changed=bool(edits),
                bare_rereads=bare is None,
                null_old_word=stored[0] is None,
            )
            for n, prog in programs.items():
                word, ans, error = macro.execute(env, prog, public)
                if n != "prior_joint_review" and word != stored:
                    raise ValueError(
                        "Reader-only intervention changed the stored evidence"
                    )
                tally(n, ans, error)
        finally:
            env.close()
    return {"methods": totals, "releases": releases}


def run():
    trained = files.load(FROZEN)
    base = files.load(macro.FROZEN)["model"]
    if files.sha(base["initial"]["write_sql"].encode()) != trained[
        "writer_sha256"
    ] or trained["protocol_sha256"] != files.sha(PROTOCOL.read_bytes()):
        raise ValueError("Frozen protocol or old writer mismatch")
    rates = evaluate(macro.windows(), trained, base, True)
    gdp = evaluate(output_windows(), trained, base, False)
    files.save(
        OUT,
        {
            "unemployment_retrospective": rates,
            "gdp": gdp,
            "frozen_sha256": files.sha(FROZEN.read_bytes()),
        },
    )
    print(
        "Reader-only transfer on GDP",
        len(gdp["releases"]),
        dict(gdp["methods"]),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--live-campus", action="store_true")
    opts = parser.parse_args()
    freeze(opts.live_campus) if opts.live_campus or opts.freeze else run()
