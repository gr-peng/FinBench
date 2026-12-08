"""Repair persistent ranking programs on a paired development contract and replay in another series."""

import argparse
import json
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal

import openpyxl

import quantlib_calendar_data as files
import rank_observer_transfer as benchmark
import rank_transfer_data as data
from native_route_bench import OUT as RESULTS
from notice_scope_evolution import decode

PROTOCOL = data.ROOT / "repair_protocol.json"
RESPONSES = RESULTS / "rank_repair_responses.jsonl"
FROZEN = RESULTS / "rank_repair_policies.json"
OUT = RESULTS / "rank_observer_repair.json"
PARENTS = ("target_incident", "source_and_target")


def diagnostic(parent):
    incident = files.load(data.DEV)
    old = dict(incident["stable"])
    new = old.copy()
    for i, a, b in incident["edits"]:
        if a is not None:
            old[i] = a
        if b is not None:
            new[i] = b
    window = data.Window("development", len(old), 0, "rolling", "ppm", old, new)
    store = benchmark.Evidence(window)
    try:
        records = []
        for require in (False, True):
            p = data.request(window, incident["receipt"]["k"], require)
            output, _, _, error = store.query(parent, p)
            if error:
                raise ValueError(error)
            winner = data.winner(new, p["k"])
            records.append(
                {
                    "parameters": p,
                    "currently_returned": output,
                    "correct_reuse": data.correct(window, p),
                    "new_requested_answer": [winner, new[winner]]
                    if require
                    else [winner],
                }
            )
        return {
            "edits": window.changes(),
            "stable": sorted(window.stable().items()),
            "executions": records,
        }
    finally:
        store.close()


def freeze(live=False):
    from campus_api import Campus, FLASH
    from scope_experiment import FlashBank

    parents = files.load(benchmark.FROZEN)["programs"]
    bank = FlashBank(
        Campus(FLASH) if live else None,
        cache_path=RESPONSES,
        label="rank_observer_repair",
        ordinary_limit=512,
    )
    task = (
        "Review and, if needed, revise this deployed maintenance rule. Return only JSON with one sql string, "
        "a read-only SQLite SELECT yielding 1 to reuse, 0 to refresh, NULL if unresolved. "
        "A correct cached kth result is being checked after a new release. Higher score wins and ties prefer "
        "larger integer period id. Parameters :pivot (cached id), :old_score, :new_score (NULL if gone), :k, "
        ":value_required (1 means preserve id and reported score; 0 means preserve id alone). Tables: "
        "edits(id,old_value,new_value) lists every changed record, NULL for absent on that side; "
        "stable(id,value) with index on (value DESC,id DESC) lists all other records. "
        "Preserve already correct behavior, maximize correct decisions, then minimize work. "
    )

    def edit(condition):
        parent, feedback = condition
        parent_sql = parents[parent]["sql"]
        prompt = task + "\nThe deployed rule is:\n" + parent_sql
        if feedback == "paired_execution":
            prompt += (
                "\nPaired execution on a single development incident:\n"
                + json.dumps(diagnostic(parent_sql))
            )
        w = data.Window(
            "syntax", 3, 0, "fixed", "integer", {1: 5, 2: 3, 4: 1}, {1: 4, 2: 3, 4: 1}
        )
        store = benchmark.Evidence(w)
        attempts = []
        try:
            for retry in range(2):
                answer = bank.get(prompt)
                sql = decode(answer).get("sql")
                _, _, _, error = store.query(sql, data.request(w, 1, False))
                attempts.append(
                    {
                        "key": answer["key"],
                        "usage": answer["usage"],
                        "error": error,
                        "sql": sql,
                    }
                )
                if error is None:
                    break
                if retry == 0:
                    prompt += (
                        "\nPrevious response:\n"
                        + answer["text"]
                        + "\nInterface check: "
                        + error
                    )
        finally:
            store.close()
        return parent + "/" + feedback, {
            "sql": sql if error is None else None,
            "attempts": attempts,
        }

    with ThreadPoolExecutor(max_workers=3) as workers:
        edits = dict(
            workers.map(
                edit, [(p, f) for p in PARENTS for f in ("review", "paired_execution")]
            )
        )
    files.save(
        FROZEN,
        {
            "programs": edits,
            "protocol_sha256": files.sha(PROTOCOL.read_bytes()),
            "parents_sha256": files.sha(benchmark.FROZEN.read_bytes()),
            "development_sha256": files.sha(data.DEV.read_bytes()),
        },
    )
    print(
        "Frozen ranking repairs",
        {k: len(v["attempts"]) for k, v in edits.items()},
        flush=True,
    )


def unemployment_windows():
    raw = files.ROOT.parent / "raw" / "rucQvMd.xlsx"
    manifest = files.load(files.ROOT.parent / "sources.json")
    expected = next(r["file_sha256"] for r in manifest if r["file"] == raw.name)
    if files.sha(raw.read_bytes()) != expected:
        raise ValueError("Unemployment workbook digest mismatch")
    workbook = openpyxl.load_workbook(raw, read_only=True, data_only=True)
    try:
        sheet = iter(workbook.active.values)
        headers = next(sheet)[1:]
        columns = []
        for idx, name in enumerate(headers):
            suffix = re.fullmatch(r"RUC(\d\dQ[1-4])", name).group(1)
            year = data.vintage_year("ROUTPUT" + suffix)
            if 2019 <= year <= 2026:
                columns.append((idx, name, year))
        values = {name: {} for _, name, _ in columns}
        for label, *row in sheet:
            year, month = map(int, label.split(":"))
            period = 12 * year + month - 1
            for idx, name, _ in columns:
                v = row[idx]
                if isinstance(v, (float, int)):
                    scaled = Decimal(str(v)) * 1000000
                    if scaled != scaled.to_integral_value():
                        raise ValueError("Score exceeds exact storage precision")
                    values[name][period] = int(scaled)
    finally:
        workbook.close()
    for (_, a, _), (_, b, year) in zip(columns, columns[1:]):
        if year < 2020:
            continue
        for transform in ("level", "monthly_change"):
            before, after = values[a], values[b]
            if transform == "monthly_change":
                before, after = (
                    {i: v - d[i - 1] for i, v in d.items() if i - 1 in d}
                    for d in (before, after)
                )
            for width in (12, 36):
                for skip in (0, 12):
                    old_ids = sorted(before, reverse=True)[skip : skip + width]
                    new_ids = sorted(after, reverse=True)[skip : skip + width]
                    if min(len(old_ids), len(new_ids)) < width:
                        raise ValueError("Insufficient eligible monthly observations")
                    for scope, ids in (("fixed", old_ids), ("rolling", new_ids)):
                        yield data.Window(
                            f"{a}->{b}",
                            width,
                            skip,
                            scope,
                            transform,
                            {i: before[i] for i in old_ids},
                            {i: after[i] for i in ids if i in after},
                        )


def evaluate(windows, programs):
    totals, impacts = defaultdict(Counter), defaultdict(Counter)
    releases = defaultdict(lambda: defaultdict(Counter))
    conditions = defaultdict(lambda: defaultdict(Counter))
    for window in windows:
        store = benchmark.Evidence(window)
        try:
            for k in (1, 3, 5, 8):
                for require in (False, True):
                    p = data.request(window, k, require)
                    rows = benchmark.score(store, window, p, programs)
                    benchmark.add(totals, rows)
                    benchmark.add(releases[window.release], rows)
                    benchmark.add(
                        conditions[
                            window.precision + "/" + ("value" if require else "id")
                        ],
                        rows,
                    )
                    for method in programs:
                        if "/" not in method:
                            continue
                        parent = method.split("/")[0]
                        impacts[method].update(
                            gains=not rows[parent]["correct"]
                            and rows[method]["correct"],
                            regressions=rows[parent]["correct"]
                            and not rows[method]["correct"],
                        )
        finally:
            store.close()
    return {
        "methods": totals,
        "by_release": releases,
        "by_condition": conditions,
        "paired_changes": impacts,
    }


def run():
    from gdp_vintage import VintageArchive

    saved = files.load(FROZEN)
    for path, key in (
        (PROTOCOL, "protocol_sha256"),
        (benchmark.FROZEN, "parents_sha256"),
        (data.DEV, "development_sha256"),
    ):
        if files.sha(path.read_bytes()) != saved[key]:
            raise ValueError("Ranking repair differs from its development archive")
    original = files.load(benchmark.FROZEN)["programs"]
    programs = {
        k: benchmark.FIXED[k]
        for k in ("indexed_range", "materialized_rerank", "log_only")
    }
    programs.update({k: original[k]["sql"] for k in (*PARENTS, "interface")})
    programs.update({k: v["sql"] for k, v in saved["programs"].items()})
    for parent in PARENTS:
        sql = programs[parent].strip().rstrip(";")
        programs[parent + "/contract_guard"] = (
            "SELECT CASE WHEN :value_required AND :new_score IS NOT :old_score THEN 0 ELSE ("
            + sql
            + ") END"
        )
    results = {
        "unemployment": evaluate(unemployment_windows(), programs),
        "gdp_retrospective": evaluate(
            data.windows(VintageArchive(), 2020, 2026), programs
        ),
        "policies_sha256": files.sha(FROZEN.read_bytes()),
    }
    files.save(OUT, results)
    for name in ("unemployment", "gdp_retrospective"):
        print(
            name,
            {
                k: (v["correct"], v["unsafe_reuse"], v["defer"])
                for k, v in results[name]["methods"].items()
            },
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--live-campus", action="store_true")
    flags = parser.parse_args()
    freeze(flags.live_campus) if flags.freeze else run()
