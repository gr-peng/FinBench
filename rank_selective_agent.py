"""Compile a first-stage evidence policy, revise it on GDP, then test on corporate filing ranks."""

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

import quantlib_calendar_data as files
import rank_companyfacts as sec
import rank_evidence_bounds as bounds
import rank_observer_transfer as benchmark
import rank_transfer_data as data
from native_route_bench import OUT as RESULTS
from notice_scope_evolution import decode

PROTOCOL = data.ROOT / "acquisition_protocol.json"
RESPONSES = RESULTS / "rank_selective_responses.jsonl"
FROZEN = RESULTS / "rank_selective_policies.json"
CAPACITY = data.ROOT / "acquisition_capacity.json"
LARGE_FROZEN = RESULTS / "rank_selective_large_policies.json"
OUT = RESULTS / "rank_selective_agent.json"
CONDITIONS = ("blind", "one_world", "paired")
TASK = (
    "Compile one persistent observation policy for a data agent. After a data release decide if a correct cached kth-ranked "
    "result is still valid (higher integer score first, then larger integer id). At this stage the only table is "
    "edits(id,old_value,new_value) with every changed row for this window: NULL means absent on that side. "
    "Parameters :pivot, :old_score, :new_score (the cached id's current score, NULL if removed), :k, "
    ":old_size (number of old rows), :value_required (1 requires both id and score to be preserved, 0 just id). "
    "Unchanged integer scores are unobserved. Output one SQLite SELECT with one scalar: 1 if reuse follows in EVERY world "
    "compatible with this information, 0 if refresh follows in EVERY such world, NULL to buy a second read if either answer "
    "is possible. First avoid unjustified certainty, then minimize second reads. Return only JSON with one sql string."
)


def rows_for(window):
    for k in (1, 3, 5, 8):
        for require in (False, True):
            yield data.request(window, k, require)


def current_answer(window, p):
    i = data.winner(window.after, p["k"])
    return [i, window.after[i]] if p["value_required"] else [i]


def diagnose(program, windows):
    best, best_priority = None, 4
    for w in windows:
        edits = w.changes()
        local = benchmark.Evidence(w, delta_only=True)
        try:
            for p in rows_for(w):
                params = p | {"old_size": len(w.before)}
                got, _, _, err = local.query(program, params)
                if err:
                    return {"execution_error": err}, 0
                forced, limits = bounds.bounds_from_feed(edits, len(w.before), p)
                if got is forced:
                    continue
                twin = None
                if forced is None and got is not None:
                    twin = data.twin(w, p)
                    if twin is None:
                        continue
                    priority = 1
                else:
                    priority = 2 if got is not None else 3
                if priority >= best_priority:
                    continue
                best = {
                    "visible": {"parameters": params, "edits": edits},
                    "program_decision": got,
                    "world": {
                        "stable": sorted(w.stable().items()),
                        "new_answer": current_answer(w, p),
                        "correct_reuse": data.correct(w, p),
                    },
                    "rank_count_range": limits,
                    "correct_partial_decision": forced,
                    "source": w.key(),
                }
                if twin is not None:
                    other = twin[0]
                    best["second_world"] = {
                        "stable": sorted(other.stable().items()),
                        "new_answer": current_answer(other, p),
                        "correct_reuse": data.correct(other, p),
                        "visible_hash": data.visible_key(other, p),
                    }
                    best["first_visible_hash"] = data.visible_key(w, p)
                best_priority = priority
                if priority == 1:
                    return best, 1
        finally:
            local.close()
    return best, best_priority


def freeze(live=False, large=False):
    from campus_api import Campus, FLASH
    from gdp_vintage import VintageArchive
    from scope_experiment import FlashBank

    cap = 1536 if large else 512
    bank = FlashBank(
        Campus(FLASH, flash_output_cap=cap) if live else None,
        cache_path=RESPONSES,
        label="rank_selective_agent",
        ordinary_limit=cap,
    )
    development = list(data.windows(VintageArchive(), 2013, 2018))

    def write(prompt):
        w = data.Window(
            "syntax", 3, 0, "fixed", "integer", {1: 2, 2: 1, 3: 7}, {1: 3, 2: 1, 3: 7}
        )
        store = benchmark.Evidence(w, delta_only=True)
        attempts = []
        try:
            for retry in range(2):
                result = bank.get(prompt)
                sql = decode(result).get("sql")
                _, _, _, error = store.query(
                    sql, data.request(w, 1, False) | {"old_size": 3}
                )
                attempts.append(
                    {"key": result["key"], "usage": result["usage"], "error": error}
                )
                if error is None:
                    return {"sql": sql, "attempts": attempts}
                if not retry:
                    prompt += (
                        "\nPrior response:\n"
                        + result["text"]
                        + "\nExecution error: "
                        + error
                    )
        finally:
            store.close()
        return {"sql": None, "attempts": attempts}

    initial = write(TASK)

    def branch(condition):
        history = []
        parent = initial
        for stage in (1, 2):
            prompt = (
                TASK
                + "\nReview the following current rule and submit your best revision.\n"
                + str(parent["sql"])
            )
            evidence = None
            if condition != "blind":
                evidence, priority = diagnose(parent["sql"], development)
                if evidence is None:
                    history.append(
                        {
                            "stage": stage,
                            "unchanged_after_passing_development": True,
                            **parent,
                        }
                    )
                    continue
                shown = dict(evidence)
                if condition == "one_world":
                    for k in (
                        "second_world",
                        "first_visible_hash",
                        "rank_count_range",
                        "correct_partial_decision",
                    ):
                        shown.pop(k, None)
                prompt += "\nExecution feedback:\n" + json.dumps(shown)
            child = write(prompt)
            history.append({"stage": stage, "evidence": evidence, **child})
            parent = child
        return condition, history

    with ThreadPoolExecutor(max_workers=3) as pool:
        branches = dict(pool.map(branch, CONDITIONS))
    archive = {
        "initial": initial,
        "branches": branches,
        "protocol_sha256": files.sha(PROTOCOL.read_bytes()),
    }
    if large:
        archive["capacity_protocol_sha256"] = files.sha(CAPACITY.read_bytes())
    files.save(LARGE_FROZEN if large else FROZEN, archive)
    print(
        "Frozen evidence-acquisition programs",
        {k: len(v) for k, v in branches.items()},
        flush=True,
    )


PIVOT_GATE = f"SELECT CASE WHEN {benchmark.INVALID} THEN 0 WHEN :new_score=:old_score THEN {benchmark.LOG_CHANGE}=0 ELSE NULL END"


def evaluate(windows, programs):
    overall, conditions, releases = (
        defaultdict(Counter),
        defaultdict(lambda: defaultdict(Counter)),
        defaultdict(Counter),
    )
    num_windows, changes, unchanged = 0, 0, 0
    for w in windows:
        num_windows += 1
        edits = w.changes()
        changes += len(edits)
        unchanged += not edits
        partial, full = benchmark.Evidence(w, delta_only=True), benchmark.Evidence(w)
        try:
            for p in rows_for(w):
                want = data.correct(w, p)
                forced, _ = bounds.bounds_from_feed(edits, len(w.before), p)
                params = p | {"old_size": len(w.before)}
                fallback, full_steps, _, error = full.query(
                    benchmark.FIXED["indexed_range"], params
                )
                if error or fallback is not want:
                    raise ValueError("Disambiguation and direct ranking disagree")
                memo = {}
                for name, sql in programs.items():
                    if sql not in memo:
                        memo[sql] = partial.query(sql, params)
                    got, steps, touched, err = memo[sql]
                    if touched or (
                        name == "analytic_bounds" and (got is not forced or err)
                    ):
                        raise ValueError("Stage-one evidence check failed")
                    ask = got is None
                    decision = fallback if ask else got
                    row = {
                        "n": 1,
                        "ambiguous": forced is None,
                        "second_reads": ask,
                        "avoidable_reads": ask and forced is not None,
                        "necessary_reads": ask and forced is None,
                        "unjustified_certainty": not ask and forced is None,
                        "wrong_when_determined": not ask
                        and forced is not None
                        and got is not forced,
                        "strict_correct": got is forced and not err,
                        "after_read_correct": decision is want,
                        "unsafe_reuse": decision and not want,
                        "unnecessary_refresh": not decision and want,
                        "sql_errors": err is not None,
                        "vm_steps": steps + (full_steps if ask else 0),
                    }
                    overall[name].update(row)
                    conditions[w.precision][name].update(row)
                    releases[w.release].update(
                        {
                            "queries": int(name == "analytic_bounds"),
                            "ambiguous": int(
                                name == "analytic_bounds" and forced is None
                            ),
                        }
                    )
        finally:
            partial.close()
            full.close()
    return {
        "overall": overall,
        "by_metric": conditions,
        "by_release": releases,
        "windows": num_windows,
        "changed_rows_across_windows": changes,
        "unchanged_windows": unchanged,
    }


def run():
    from gdp_vintage import VintageArchive
    from rank_observer_repair import unemployment_windows

    programs = {
        "always_read": "SELECT NULL",
        "never_read_log": benchmark.FIXED["log_only"],
        "pivot_gate": PIVOT_GATE,
        "analytic_bounds": bounds.VISIBLE,
    }
    for prefix, archive in (("", FROZEN), ("large_", LARGE_FROZEN)):
        saved = files.load(archive)
        if saved["protocol_sha256"] != files.sha(PROTOCOL.read_bytes()) or (
            prefix
            and saved["capacity_protocol_sha256"] != files.sha(CAPACITY.read_bytes())
        ):
            raise ValueError("Evidence-acquisition protocol changed")
        programs[prefix + "initial"] = saved["initial"]["sql"]
        for condition, stages in saved["branches"].items():
            for stage in stages:
                programs[f"{prefix}{condition}_{stage['stage']}"] = stage["sql"]
    days, sources, raw_count = sec.extract()
    result = {
        "sec": evaluate(sec.replay(days), programs),
        "sources": sources,
        "raw_sec_observations": raw_count,
        "gdp_retrospective": evaluate(
            data.windows(VintageArchive(), 2020, 2026), programs
        ),
        "unemployment_retrospective": evaluate(unemployment_windows(), programs),
        "programs_sha256": files.sha(FROZEN.read_bytes()),
        "large_programs_sha256": files.sha(LARGE_FROZEN.read_bytes()),
    }
    files.save(OUT, result)
    for k in ("sec", "gdp_retrospective", "unemployment_retrospective"):
        print(
            k,
            {
                m: (
                    a["n"],
                    a["unjustified_certainty"],
                    a["avoidable_reads"],
                    a["after_read_correct"],
                )
                for m, a in result[k]["overall"].items()
            },
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--live-campus", action="store_true")
    parser.add_argument("--large", action="store_true")
    flags = parser.parse_args()
    freeze(flags.live_campus, flags.large) if flags.freeze else run()
