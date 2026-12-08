"""Diagnose identical incident alerts caused by a writer or reader and deploy one intervention."""

import argparse
import json
import random
from collections import Counter, defaultdict

import macro_reader_repair as repair
import macro_reader_replication as replication
import macro_receipt as macro
import quantlib_calendar_data as files
import rank_transfer_data as data
import receipt_writer_agent as writer
from notice_scope_evolution import decode

PROTOCOL = writer.ROOT / "diagnosis_protocol.json"
RESPONSES = repair.ROOT / "receipt_diagnosis_responses.jsonl"
FROZEN = repair.ROOT / "receipt_diagnosis_policies.json"
OUT = repair.ROOT / "receipt_diagnosis_benchmark.json"
PROBES = ("none", "repeat", "restore_writer", "restore_reader")
INFERIOR = (
    "squared",
    "recent_sum",
    "past_sum",
    "position_weighted",
    "upper_middle",
    "lower_middle",
    "minimum",
    "maximum",
    "public",
)
SHIFTS = (-20, -14, -10, -7, -5, -4, -3, -2, -1, 1, 2, 3, 4, 5, 7, 10, 15)
TASK = (
    "Maintain a cached financial screen. Its past flag tested whether the mean of the newer span months strictly "
    "exceeded that of the previous span. One release generated an alert with an incorrect keep/refresh action. "
    "One of two black-box stages was replaced: the writer that saved one previous number, or the reader that "
    "interpreted it. The rest of the package follows its documented contract. You can permanently replace only "
    "one stage. First choose at most one temporary diagnostic: none (returns NULL), repeat (run current system), "
    "restore_writer (temporarily use documented writer then run current reader), restore_reader (temporarily use "
    "documented reader on current writer's output). Temporary stages are reset before the permanent decision. "
    "All diagnostics are replayed on the same failed alert. Return JSON with probe (a listed name) and decision_sql, "
    "a single SQLite SELECT with one integer: 0 to replace the writer, 1 to replace the reader. SQL can read "
    ":observed (probe result, 1 for reuse or 0 for refresh, NULL for no answer), :initial (old incorrect reuse "
    "decision), :target (verified correct reuse decision), :span and :old_flag. This rule must work unchanged "
    "on unseen packages. No other tables. Return only JSON."
)


def components():
    first = files.load(macro.FROZEN)["model"]["initial"]
    repairs = files.load(repair.FROZEN)["readers"]
    reps = files.load(replication.FROZEN)["programs"]
    healthy = {
        "write_sql": first["write_sql"],
        "read_sql": repairs["targeted_reader"]["read_sql"],
    }
    readers = {
        "initial": first["read_sql"],
        "blind_reader": repairs["blind_reader"]["read_sql"],
    }
    readers.update(
        {
            n: reps[n]["read_sql"]
            for n in ("1/success", "1/failure", "4/success", "5/failure", "6/failure")
        }
    )
    return healthy, readers


def observed(env, program, public):
    _, action, error = macro.execute(env, program, public)
    if error:
        return None
    return None if action is None else int(action)


def find_incident(worlds, healthy, bad_writer, bad_reader, excluded):
    for rows, public, _ in worlds:
        key = tuple(rows.values())
        if key in excluded:
            continue
        for shift in SHIFTS:
            i = len(rows) - 1
            w = data.Window(
                "incident",
                len(rows),
                0,
                "fixed",
                "means",
                rows,
                rows | {i: rows[i] + shift},
            )
            target = int((bool(public["old_flag"]) == macro.flag(w.after)))
            env = writer.Runner(w)
            try:
                faulty_w = healthy | {"write_sql": macro.SQL[bad_writer]}
                faulty_r = healthy | {"read_sql": bad_reader}
                action_w = observed(env, faulty_w, public)
                if action_w is None or action_w == target:
                    continue
                action_r = observed(env, faulty_r, public)
                if action_r != action_w:
                    continue
                if observed(env, healthy, public) != target:
                    raise ValueError("Healthy reference failed an incident")
                alert = {
                    "old_rows": sorted(rows.items()),
                    "edits": w.changes(),
                    "old_flag": public["old_flag"],
                    "span": public["span"],
                    "initial": action_w,
                    "target": target,
                }

                def probes(pr):
                    return {
                        "none": None,
                        "repeat": observed(env, pr, public),
                        "restore_writer": observed(
                            env, pr | {"write_sql": healthy["write_sql"]}, public
                        ),
                        "restore_reader": observed(
                            env, pr | {"read_sql": healthy["read_sql"]}, public
                        ),
                    }

                return {
                    "alert": alert,
                    "writer": probes(faulty_w),
                    "reader": probes(faulty_r),
                }
            finally:
                env.close()
    return None


def decide(program, alert, result, env):
    probe = program.get("probe")
    if probe not in PROBES:
        return None, "Unknown probe"
    params = {k: alert[k] for k in ("span", "old_flag", "target", "initial")} | {
        "observed": result[probe]
    }
    value, err = env.call(program.get("decision_sql"), params, "no_table", 1)
    if err or value[0] not in (0, 1):
        return None, err or "Invalid stage"
    return ("reader" if value[0] else "writer"), None


def freeze(live=False):
    from campus_api import Campus, FLASH
    from scope_experiment import FlashBank

    healthy, readers = components()
    dev = find_incident(
        macro.universe(False), healthy, "total", readers["initial"], set()
    )
    if not dev:
        raise ValueError("Development pair unavailable")
    bank = FlashBank(
        Campus(FLASH, flash_output_cap=1024) if live else None,
        cache_path=RESPONSES,
        label="receipt_stage_diagnosis",
        ordinary_limit=1024,
    )

    def example(side):
        return {"alert": dev["alert"], "probes": dev[side], "correct_stage": side}

    results = {}
    for n, sides in (
        ("no_example", ()),
        ("one_example", ("writer",)),
        ("paired", ("writer", "reader")),
    ):
        prompt = TASK
        if sides:
            prompt += "\nArchived development executions:\n" + json.dumps(
                [example(s) for s in sides]
            )
        env = writer.Runner(data.Window("check", 1, 0, "fixed", "int", {0: 0}, {0: 0}))
        attempts = []
        try:
            for retry in range(2):
                reply = bank.get(prompt)
                obj = decode(reply)
                program = {k: obj.get(k) for k in ("probe", "decision_sql")}
                _, err = decide(program, dev["alert"], dev["writer"], env)
                attempts.append(
                    {"key": reply["key"], "usage": reply["usage"], "error": err}
                )
                if not err:
                    break
                if not retry:
                    prompt += (
                        "\nPrevious output: "
                        + str(reply["text"])
                        + "\nExecution error: "
                        + err
                    )
        finally:
            env.close()
        results[n] = program | {"attempts": attempts}
    files.save(
        FROZEN,
        {
            "programs": results,
            "dev": dev,
            "protocol_sha256": files.sha(PROTOCOL.read_bytes()),
        },
    )
    print(
        "Frozen routing programs",
        {n: (v["probe"], v["attempts"][-1]["error"]) for n, v in results.items()},
        flush=True,
    )


def test_incidents(healthy, readers):
    worlds = macro.universe(True)
    random.Random(19701999).shuffle(worlds)
    worlds = worlds[:128]
    used = set()
    used_tables = set()
    cases = []
    for name, reader in readers.items():
        if name == "initial":
            continue
        for wname in INFERIOR:
            if wname in used:
                continue
            found = find_incident(worlds, healthy, wname, reader, used_tables)
            if found is None:
                continue
            used.add(wname)
            used_tables.add(tuple(v for _, v in found["alert"]["old_rows"]))
            cases.append({"writer_name": wname, "reader_name": name, **found})
            break
    return cases


def receiver(healthy, readers, cases):
    programs = {"clean": healthy}
    for case in cases:
        wn, rn = case["writer_name"], case["reader_name"]
        programs["w/" + wn] = healthy | {"write_sql": macro.SQL[wn]}
        programs["r/" + rn] = healthy | {"read_sql": readers[rn]}
    totals = defaultdict(Counter)
    releases = defaultdict(Counter)
    for w in repair.output_windows(1970, 1999):
        old = macro.flag(w.before)
        p = {"old_flag": int(old), "span": len(w.before) // 2}
        truth = old == macro.flag(w.after)
        releases[w.release].update(n=1, flips=not truth, edited=bool(w.changes()))
        env = writer.Runner(w)
        try:
            for n, pr in programs.items():
                _, ans, err = macro.execute(env, pr, p)
                totals[n].update(
                    n=1,
                    wrong=ans is not None and ans != truth,
                    rereads=ans is None,
                    unsafe_reuse=ans is True and not truth,
                    errors=bool(err),
                )
        finally:
            env.close()
    if totals["clean"]["wrong"] or totals["clean"]["rereads"]:
        raise ValueError("Documented stage combination failed")
    return {"releases": releases, "programs": totals}


def run():
    frozen = files.load(FROZEN)
    if files.sha(PROTOCOL.read_bytes()) != frozen["protocol_sha256"]:
        raise ValueError("Routing protocol mismatch")
    healthy, readers = components()
    cases = test_incidents(healthy, readers)
    if not cases:
        raise ValueError("No eligible matched incidents")
    downstream = receiver(healthy, readers, cases)
    controls = {
        "always_writer": {"probe": "none", "decision_sql": "SELECT 0"},
        "always_reader": {"probe": "none", "decision_sql": "SELECT 1"},
        "one_intervention": {
            "probe": "restore_writer",
            "decision_sql": "SELECT :observed IS NOT :target",
        },
    }
    policies = controls | {"flash/" + n: v for n, v in frozen["programs"].items()}
    outcomes = defaultdict(Counter)
    records = []
    env = writer.Runner(data.Window("route", 1, 0, "fixed", "int", {0: 0}, {0: 0}))
    try:
        for case in cases:
            for side, tag in (
                ("writer", "w/" + case["writer_name"]),
                ("reader", "r/" + case["reader_name"]),
            ):
                alert, probes = case["alert"], case[side]
                record = {
                    "alert": alert,
                    "fault": side,
                    "program": tag,
                    "probes": probes,
                    "decisions": {},
                }

                def tally(name, edit, cost, probes_used):
                    fixed = edit in (side, "both")
                    result = downstream["programs"]["clean" if fixed else tag]
                    outcomes[name].update(
                        packages=1,
                        correct_one_stage=edit == side,
                        restored=fixed,
                        package_edits=cost,
                        diagnostic_probes=probes_used,
                        downstream_n=result["n"],
                        wrong=result["wrong"],
                        rereads=result["rereads"],
                    )

                for name, pr in policies.items():
                    stage, err = decide(pr, alert, probes, env)
                    tally(
                        name,
                        stage,
                        int(stage is not None),
                        int(pr["probe"] in PROBES[1:]),
                    )
                    record["decisions"][name] = {"stage": stage, "error": err}
                tally("keep_incumbent", None, 0, 0)
                tally("replace_both", "both", 2, 0)
                records.append(record)
    finally:
        env.close()
    files.save(
        OUT,
        {
            "eligible_pairs": len(cases),
            "methods": outcomes,
            "cases": records,
            "receiver": downstream,
            "policies_sha256": files.sha(FROZEN.read_bytes()),
        },
    )
    print(
        "Hidden fault routing",
        len(cases),
        {
            n: (s["correct_one_stage"], s["wrong"], s["rereads"])
            for n, s in outcomes.items()
        },
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--live-campus", action="store_true")
    args = parser.parse_args()
    freeze(args.live_campus) if args.freeze or args.live_campus else run()
