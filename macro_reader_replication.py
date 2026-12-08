"""Matched reader-repair experiments across independent development examples."""

import argparse
import json
import random
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

import macro_reader_repair as repair
import macro_receipt as macro
import quantlib_calendar_data as files
import rank_transfer_data as data
import receipt_writer_agent as writer

PROTOCOL = writer.ROOT / "replication_protocol.json"
RESPONSES = repair.ROOT / "macro_reader_replication_responses.jsonl"
FROZEN = repair.ROOT / "macro_reader_replication_policies.json"
OUT = repair.ROOT / "macro_reader_replication_benchmark.json"
CHANGES = ((0, 0, 0), (2, 0, 0), (0, -2, 0), (0, 0, 2), (3, -2, 1), (-3, 2, -1))


def training_examples(parent):
    worlds = macro.universe(False)
    random.Random(20261201).shuffle(worlds)
    chosen = []
    for rows, p, _ in worlds:
        idx = len(rows) - 1
        groups = defaultdict(list)
        for new in range(-12, 21):
            if new == rows[idx]:
                continue
            w = data.Window(
                "example", len(rows), 0, "fixed", "means", rows, rows | {idx: new}
            )
            env = writer.Runner(w)
            try:
                word, act, err = macro.execute(env, parent, p)
            finally:
                env.close()
            if err or act is None:
                continue
            target = bool(p["old_flag"]) == macro.flag(w.after)
            groups[act == target].append(
                {
                    "old_rows": sorted(rows.items()),
                    "public": p,
                    "stored_word": word[0],
                    "edits": w.changes(),
                    "previous_reuse": act,
                    "correct_reuse": target,
                }
            )
        if any(not groups[n] for n in (False, True)):
            continue

        def jump(r):
            return r["edits"][0][2] - rows[idx]

        failed = min(groups[False], key=lambda r: (abs(jump(r)), jump(r)))
        d = jump(failed)
        passed = min(
            groups[True],
            key=lambda r: (
                (jump(r) > 0) != (d > 0),
                abs(abs(jump(r)) - abs(d)),
                jump(r),
            ),
        )
        chosen.append(
            {"cached_flag": p["old_flag"], "failure": failed, "success": passed}
        )
    from_each = [
        r
        for flag in (0, 1)
        for r in [v for v in chosen if v["cached_flag"] == flag][:3]
    ]
    return (from_each + [r for r in chosen if r not in from_each])[:6]


def freeze(live=False):
    from campus_api import Campus, FLASH
    from scope_experiment import FlashBank

    parent = files.load(macro.FROZEN)["model"]["initial"]
    examples = training_examples(parent)
    if len(examples) != 6:
        raise ValueError("Insufficient matched development cases")
    bank = FlashBank(
        Campus(FLASH, flash_output_cap=2048) if live else None,
        cache_path=RESPONSES,
        label="macro_reader_matched_replication",
        ordinary_limit=2048,
    )
    tasks = [
        (f"{idx + 1}/{arm}", case[arm])
        for idx, case in enumerate(examples)
        for arm in ("success", "failure")
    ]

    def submit(task):
        key, example = task
        question = (
            repair.reader_prompt(parent)
            + "\nOne execution of the old reader on development data:\n"
            + json.dumps(example)
        )
        return key, repair.submit_reader(bank, parent, question)

    with ThreadPoolExecutor(max_workers=3) as pool:
        programs = dict(pool.map(submit, tasks))
    files.save(
        FROZEN,
        {
            "cases": examples,
            "programs": programs,
            "writer_sha256": files.sha(parent["write_sql"].encode()),
            "protocol_sha256": files.sha(PROTOCOL.read_bytes()),
        },
    )
    print(
        "Frozen paired repairs",
        len(programs),
        [r["cached_flag"] for r in examples],
        flush=True,
    )


def synthetic():
    for n, (rows, p, _) in enumerate(macro.universe(True)):
        for a, b, c in CHANGES:
            middle = p["span"]
            end = len(rows) - 1
            after = rows | {
                0: rows[0] + a,
                middle: rows[middle] + b,
                end: rows[end] + c,
            }
            yield data.Window(
                "synthetic/" + str(n), len(rows), 0, "fixed", "means", rows, after
            )


def evaluate(windows, programs, parent, calibrated):
    totals = defaultdict(Counter)
    blocks = defaultdict(Counter)
    for w in windows:
        m = w.width // 2
        old = macro.flag(w.before)
        real = macro.flag(w.after) == old
        public = {"old_flag": int(old), "span": m}
        env = writer.Runner(w)
        try:
            word, err = env.call(parent["write_sql"], public, "old_rows", 1)
            if err:
                raise ValueError(err)
            edits = w.changes()
            delta = sum(macro.sign(i, m) * (b - a) for i, a, b in edits)
            checks = {}

            def tally(n, pred, err):
                totals[n].update(
                    n=1,
                    wrong=pred is not None and pred != real,
                    rereads=pred is None,
                    program_errors=bool(err),
                    unsafe_reuse=pred is True and not real,
                    unnecessary_refresh=pred is False and real,
                    correctly_detected_flip=pred is False and not real,
                    correctly_retained=pred is True and real,
                    reread_on_flip=pred is None and not real,
                )

            answer = repair.decode_word(*calibrated.split("/"), word[0], old, delta)
            tally("calibrated", answer, None)
            blocks[w.release].update(n=1, flips=not real, changed=bool(edits))
            for n, pr in programs.items():
                sql = pr["read_sql"]
                if sql not in checks:
                    checks[sql] = env.call(sql, public | {"w0": word[0]}, "edits", 1)
                got, error = checks[sql]
                if error or got[0] not in (None, 0, 1):
                    tally(n, None, error or "Invalid decision")
                else:
                    tally(n, None if got[0] is None else bool(got[0]), None)
        finally:
            env.close()
    compare = Counter()
    for i in range(1, 7):
        values = [
            (totals[f"{i}/{arm}"]["wrong"], totals[f"{i}/{arm}"]["rereads"])
            for arm in ("failure", "success")
        ]
        compare[
            "failure_better"
            if values[0] < values[1]
            else "success_better"
            if values[1] < values[0]
            else "tied"
        ] += 1
    perfectly = {
        arm: sum(
            totals[f"{i}/{arm}"]["wrong"] == totals[f"{i}/{arm}"]["rereads"] == 0
            for i in range(1, 7)
        )
        for arm in ("success", "failure")
    }
    return {
        "methods": totals,
        "paired_comparisons": compare,
        "perfect_programs": perfectly,
        "release_or_world_blocks": len(blocks),
        "events": sum(blocks.values(), Counter()),
    }


def run():
    frozen = files.load(FROZEN)
    prior = files.load(repair.FROZEN)
    parent = files.load(macro.FROZEN)["model"]["initial"]
    if files.sha(PROTOCOL.read_bytes()) != frozen["protocol_sha256"] or frozen[
        "writer_sha256"
    ] != files.sha(parent["write_sql"].encode()):
        raise ValueError("Matched receipt repair protocol or writer differs")
    programs = frozen["programs"] | prior["readers"] | {"original": parent}
    if any(p["write_sql"] != parent["write_sql"] for p in programs.values()):
        raise ValueError("Feedback arms have different writers")
    result = {
        n: evaluate(w, programs, parent, prior["calibrated"])
        for n, w in (
            ("unemployment_1970_1994", macro.windows(1970, 1994)),
            ("multi_edit", synthetic()),
        )
    }
    files.save(OUT, result | {"policies_sha256": files.sha(FROZEN.read_bytes())})
    print(
        "Paired feedback transfer",
        {
            n: (r["events"], r["paired_comparisons"], r["perfect_programs"])
            for n, r in result.items()
        },
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--live-campus", action="store_true")
    flags = parser.parse_args()
    freeze(flags.live_campus) if flags.freeze or flags.live_campus else run()
