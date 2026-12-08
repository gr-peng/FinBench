"""Freeze a diagnostic harness, then search actual receipts on withheld financial screens."""

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import asdict

import blind_receipt_cases as data
import blind_receipt_search as search
import macro_receipt as macro
import quantlib_calendar_data as files
import rank_transfer_data as ranked
import receipt_stage_diagnosis as stage
import receipt_writer_agent as writer
from native_route_bench import OUT as RESULTS
from notice_scope_evolution import decode

FROZEN = RESULTS / "blind_receipt_policies.json"
RESPONSES = RESULTS / "blind_receipt_responses.jsonl"
OUT = RESULTS / "blind_receipt_benchmark.json"
TASK = (
    "Design a persistent diagnostic for a financial agent that saved one integer before an unknown release. You can "
    "only replay its actual writer on another old table. You must find a different old history with the same stored "
    "word, the same old public answer and complete edit log but an opposite correct updated answer. The original receipt "
    "costs nothing; each replay costs one. The runtime enumerated admissible histories without querying the writer. "
    "An opaque stable token may equal any previous output. You have no reference writer or reader, no code of the hidden "
    "package, and at most 1, 2 or 3 paid calls. Synthesize one SQLite SELECT returning a scalar INTEGER priority per "
    "available history, largest first. The runtime recomputes priorities and the remaining development hypotheses after "
    "each observed token. Parameters: :opposite=1 means a match to the anchor would prove a defect, else a calibration probe; "
    ":support number of changed stable inputs; :distance_rank ascending rank of absolute input change; :same_sum, :same_min, "
    ":same_max, :same_focus say whether these public old-table summaries are preserved. The focus is the position with "
    "largest absolute business coefficient, first on ties. :remaining = number of development writer hypotheses consistent "
    "with the transcript; :hits = how many would immediately yield a certificate; :branches = number of distinct nonwinning "
    "observation branches; :largest = size of their largest group, zero if no misses; :budget = calls left INCLUDING this "
    "call. A new package can be missing from the development library. Choose a general scoring rule. No tables. "
    "Return only JSON with one key score_sql."
)


def environment():
    return writer.Runner(
        ranked.Window("diagnostic", 1, 0, "fixed", "integer", {0: 0}, {0: 0})
    )


def freeze(live=False):
    from campus_api import Campus, FLASH
    from scope_experiment import FlashBank

    bank = FlashBank(
        Campus(FLASH, flash_output_cap=1024) if live else None,
        ordinary_limit=1024,
        cache_path=RESPONSES,
        label="blind_receipt_diagnostic",
    )
    cases = data.development()
    env = environment()

    def submit(prompt):
        attempts = []
        for retry in range(2):
            reply = bank.get(prompt)
            sql = decode(reply).get("score_sql")
            case, opts = cases[0]
            mat = search.emit(case, opts, search.PRIOR)
            planner = search.Planner(case, opts, mat)
            _, trace, err = planner.run(
                mat["total"], "model", 1, allow_calibration=True, score=sql, env=env
            )
            attempts.append(
                {
                    "key": reply["key"],
                    "usage": reply["usage"],
                    "error": bool(err or not trace),
                }
            )
            if not attempts[-1]["error"]:
                return {"score_sql": sql, "attempts": attempts}
            if not retry:
                prompt += (
                    "\nEarlier output: "
                    + str(reply["text"])
                    + "\nA probe did not receive an executable integer priority. Correct the format."
                )
        return {"score_sql": None, "attempts": attempts}

    try:
        initial = submit(TASK)
        example = None
        for case, opts in cases:
            mat = search.emit(case, opts, search.PRIOR)
            planner = search.Planner(case, opts, mat)
            for name, words in mat.items():
                hit, trace, _ = planner.run(
                    words,
                    "model",
                    3,
                    allow_calibration=True,
                    score=initial["score_sql"],
                    env=env,
                )
                works = [
                    i
                    for i, p in enumerate(opts, 1)
                    if p.opposite and words[i] == words[0]
                ]
                if hit or not works:
                    continue
                a = min(works, key=planner.order)
                example = {
                    "weights": case.weights,
                    "old": case.before,
                    "edits": case.edits,
                    "attempts": [
                        {
                            "old": opts[row["probe"] - 1].rows,
                            "observable_label": row["response"],
                        }
                        for row in trace
                    ],
                    "certified_alternative": opts[a - 1].rows,
                    "same_word": True,
                    "opposite_updated_truth": True,
                    "development_writer": name,
                }
                break
            if example:
                break
        prompt = (
            TASK
            + "\nReview and revise your earlier priority:\n"
            + str(initial["score_sql"])
        )
        review = submit(prompt)
        with_case = (
            submit(
                prompt
                + "\nDevelopment execution and a verified alternative:\n"
                + json.dumps(example)
            )
            if example
            else review
        )
    finally:
        env.close()
    files.save(
        FROZEN,
        {
            "policies": {"initial": initial, "review": review, "feedback": with_case},
            "feedback": example,
            "protocol_sha256": files.sha(data.PROTOCOL.read_bytes()),
        },
    )
    print(
        "Frozen black-box scheduling policies",
        {
            n: p["score_sql"]
            for n, p in (
                ("initial", initial),
                ("review", review),
                ("feedback", with_case),
            )
        },
        "development miss",
        bool(example),
        flush=True,
    )


def methods(fitted):
    return [
        ("nearest", "nearest", None),
        ("fixed_coverage", "static", None),
        ("prior_planner", "exact", None),
        ("test_roster_planner", "oracle", None),
        ("random", "random", None),
        *[(f"flash/{n}", "model", p["score_sql"]) for n, p in fitted.items()],
    ]


def score_population(cases, fitted):
    totals = defaultdict(Counter)
    writers = defaultdict(lambda: defaultdict(Counter))
    audited = []
    examples = []
    env = environment()
    try:
        for case, opts in cases:
            all_words = search.emit(case, opts, (*search.PRIOR, *search.HELD))
            known = search.Planner(case, opts, {n: all_words[n] for n in search.PRIOR})
            archive = {
                "case": case.key,
                "tag": case.tag,
                "observed_flip": case.truth(case.before) != case.truth(case.after),
                "opposite_proposals": sum(p.opposite for p in opts),
                "calibration_proposals": sum(not p.opposite for p in opts),
                "held_out": {},
            }
            for cohort, roster in (
                ("development_writers", search.PRIOR),
                ("unseen_writers", search.HELD),
            ):
                oracle = (
                    known
                    if roster == search.PRIOR
                    else search.Planner(case, opts, {n: all_words[n] for n in roster})
                )
                for wname in roster:
                    word = all_words[wname]
                    matches = [
                        i
                        for i, p in enumerate(opts, 1)
                        if p.opposite and word[i] == word[0]
                    ]
                    possible = bool(matches)
                    if possible and wname in search.SUFFICIENT:
                        raise ValueError("A sufficient representation lost a decision")
                    if cohort == "unseen_writers":
                        archive["held_out"][wname] = {"reachable": possible}
                    for budget in (1, 2, 3):
                        for interface in ("anchor", "tokens"):
                            for explore in (False, True):
                                opt_name = "mixed" if explore else "opposite"
                                for label, method, sql in methods(fitted):
                                    # Fixed orders are invariant to token relabeling.
                                    planner = oracle if method == "oracle" else known
                                    runs = range(12) if method == "random" else (0,)
                                    for seed in runs:
                                        win, trace, error = planner.run(
                                            word,
                                            "exact" if method == "oracle" else method,
                                            budget,
                                            interface,
                                            explore,
                                            sql,
                                            env,
                                            seed + int(data.digest(case.key)[:8], 16),
                                        )
                                        if win and trace[-1]["probe"] not in matches:
                                            raise ValueError("False certificate")
                                        key = f"{cohort}/{budget}/{interface}/{opt_name}/{label}"
                                        scored = {
                                            "n": 1,
                                            "certified": win,
                                            "reachable": possible,
                                            "calls": len(trace),
                                            "errors": error,
                                        }
                                        totals[key].update(scored)
                                        if (
                                            budget == 3
                                            and interface == "tokens"
                                            and explore
                                        ):
                                            writers[label][wname].update(scored)
                                            if (
                                                cohort == "unseen_writers"
                                                and method != "random"
                                            ):
                                                archive["held_out"][wname][label] = [
                                                    int(win),
                                                    len(trace),
                                                ]
                                            if (
                                                win
                                                and method == "exact"
                                                and cohort == "unseen_writers"
                                                and len(examples) < 6
                                                and all(
                                                    e["case"] != case.key
                                                    for e in examples
                                                )
                                            ):
                                                p = opts[trace[-1]["probe"] - 1]
                                                examples.append(
                                                    {
                                                        "case": case.key,
                                                        "writer": wname,
                                                        "before": case.before,
                                                        "after": case.after,
                                                        "alternative_before": p.rows,
                                                        "alternative_after": case.revised(
                                                            p.rows
                                                        ),
                                                        "edits": case.edits,
                                                        "weights": case.weights,
                                                        "common_word": word[0],
                                                        "real_truth": case.truth(
                                                            case.after
                                                        ),
                                                        "alternative_truth": case.truth(
                                                            case.revised(p.rows)
                                                        ),
                                                        "trace": trace,
                                                    }
                                                )
            audited.append(archive)
    finally:
        env.close()
    return {
        "methods": totals,
        "by_writer_at_three": writers,
        "episodes": audited,
        "examples": examples,
    }


def old_faults(fitted):
    old = files.load(stage.OUT)
    canonical, _ = stage.components()
    rows = []
    totals = defaultdict(Counter)
    env = environment()
    try:
        for idx, record in enumerate(old["cases"]):
            alert = record["alert"]
            before = dict(alert["old_rows"])
            after = before | {i: b for i, a, b in alert["edits"]}
            m = alert["span"]
            case = data.Incident(
                f"archived/{idx // 2}",
                "mean",
                tuple(before.values()),
                tuple(after[i] for i in before),
                tuple([-1] * m + [1] * m),
            )
            opts = data.proposals(case)
            public = {"span": m, "old_flag": alert["old_flag"]}
            fault = record["fault"]
            sql = (
                macro.SQL[record["program"].split("/", 1)[1]]
                if fault == "writer"
                else canonical["write_sql"]
            )

            def read(x):
                words, err = macro.observe(dict(enumerate(x)), public, {"hidden": sql})[
                    "hidden"
                ]
                if err:
                    raise ValueError(err)
                return words[0]

            words = [read(x) for x in [case.before, *[p.rows for p in opts]]]
            matches = [
                i for i, p in enumerate(opts, 1) if p.opposite and words[i] == words[0]
            ]
            if matches and fault != "writer":
                raise ValueError("Reader defect received a spurious writer certificate")
            prior = search.Planner(case, opts, search.emit(case, opts, search.PRIOR))
            view = {
                "case": case.key,
                "actual_stage": fault,
                "old_program": record["program"],
                "matching_replays": matches,
                "routes": {},
            }
            for label, method, sql_score in methods(fitted):
                if method in ("oracle", "random"):
                    continue
                win, trace, err = prior.run(
                    words, method, 3, "tokens", True, sql_score, env
                )
                guess = "writer" if win else "reader"
                correct = guess == fault
                base = old["receiver"]["programs"][record["program"]]
                totals[label].update(
                    packages=1,
                    proved_writer=win,
                    unresolved=not win,
                    forced_correct=correct,
                    calls=len(trace),
                    policy_errors=err,
                    downstream_if_forced=0 if correct else base["wrong"],
                )
                view["routes"][label] = {"certificate": win, "trace": trace}
            rows.append(view)
    finally:
        env.close()
    return {"methods": totals, "cases": rows}


def run():
    fitted = files.load(FROZEN)
    if fitted["protocol_sha256"] != files.sha(data.PROTOCOL.read_bytes()):
        raise ValueError("Protocol mismatch")
    cases, source = data.corporate()
    natural = score_population(cases, fitted["policies"])
    result = {
        "data": source,
        "sec": natural,
        "prior_matched_cases": old_faults(fitted["policies"]),
        "frozen_sha256": files.sha(FROZEN.read_bytes()),
        "selected_cases": [asdict(c) for c, _ in cases],
    }
    files.save(OUT, result)
    print(
        "Without replacements",
        len(cases),
        {
            k: v
            for k, v in natural["methods"].items()
            if k.startswith("unseen_writers/3/tokens/mixed/")
        },
        flush=True,
    )
    print("Archived stages", result["prior_matched_cases"]["methods"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--live-campus", action="store_true")
    flags = parser.parse_args()
    freeze(flags.live_campus) if flags.freeze or flags.live_campus else run()
