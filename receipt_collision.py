"""Independently audit learned receipts by constructing identical observations with competing future actions."""

import argparse
import itertools
import json
import random
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import quantlib_calendar_data as files
import rank_transfer_data as data
import receipt_writer_agent as writer
from native_route_bench import OUT as RESULTS
from notice_scope_evolution import decode

PROTOCOL = writer.ROOT / "collision_protocol.json"
RESPONSES = RESULTS / "receipt_collision_responses.jsonl"
FROZEN = RESULTS / "receipt_collision_policies.json"
OUT = RESULTS / "receipt_collision_benchmark.json"
TAGS = ("Goodwill", "AccountsPayableCurrent")
BASE = "SELECT :pivot,:old_score"
MOMENTS = "SELECT sum(score),sum((1+id%7)*score) FROM old_rows WHERE id<>:pivot"


def neighbors(expr):
    return f"""WITH rivals AS (SELECT {expr} AS h,ROW_NUMBER() OVER (ORDER BY {expr} DESC,id DESC) AS pos
               FROM old_rows WHERE id<>:pivot)
               SELECT max(CASE WHEN pos=:k-1 THEN h END),max(CASE WHEN pos=:k THEN h END) FROM rivals"""


CONTROLS = {
    "public_only": BASE,
    "linear_moments": MOMENTS,
    "raw_neighbors": neighbors("score"),
    "cutoff_neighbors": neighbors("(score+(id>:pivot))"),
    "extremes": "SELECT min(score),max(score) FROM old_rows WHERE id<>:pivot",
}


@dataclass
class World:
    old: dict
    p: dict
    interval: tuple


def survives(interval, value):
    low, high = interval
    return (low is None or value >= low) and (high is None or value < high)


def distinguishing(a, b, old):
    values = {old, old - 1, old + 1}
    for x in (*a, *b):
        if x is not None:
            values.update((x - 1, x, x + 1))
    return next(
        n
        for n in sorted(values, key=lambda n: (abs(n - old), n))
        if survives(a, n) != survives(b, n)
    )


def universe(holdout):
    rivals, pivot, base, grid = (
        ((2, 5, 8, 17, 29), 11, 4, range(-3, 4))
        if holdout
        else ((1, 2, 4, 5), 3, 0, range(-2, 3))
    )
    result = []
    for scores in itertools.product(grid, repeat=len(rivals)):
        table = {i: base + v for i, v in zip(rivals, scores)} | {pivot: base}
        k = 1 + sum((v, i) > (base, pivot) for i, v in table.items())
        # Infer the behavior interval by executing complete native rankings for each threshold.
        sweep = range(min(table.values()) - 2, max(table.values()) + 3)
        accepted = [x for x in sweep if data.winner(table | {pivot: x}, k) == pivot]
        if not accepted or accepted != list(range(accepted[0], accepted[-1] + 1)):
            raise ValueError("Native future scores did not form one interval")
        interval = (
            None if accepted[0] == sweep.start else accepted[0],
            None if accepted[-1] == sweep.stop - 1 else accepted[-1] + 1,
        )
        p = {
            "pivot": pivot,
            "old_score": base,
            "old_size": len(table),
            "k": k,
            "value_required": 0,
        }
        result.append(World(table, p, interval))
    return result


def pair_sample(worlds):
    rng = random.Random("incompatible-old-receipts/v1")
    candidates = defaultdict(list)
    for i, w in enumerate(worlds):
        candidates[w.p["k"]].append(i)
    pairs = set()
    while len(pairs) < 32:
        group = rng.choice(list(candidates.values()))
        if len(group) < 2:
            continue
        a, b = sorted(rng.sample(group, 2))
        if worlds[a].interval != worlds[b].interval:
            pairs.add((a, b))
    return sorted(pairs)


def audit(programs, worlds):
    emitted = {n: [] for n in programs}
    invalid = Counter()
    for w in worlds:
        env = data.Window("old", len(w.old), 0, "complete", "int", w.old, w.old)
        run = writer.Runner(env)
        cache = {}
        try:
            for name, sql in programs.items():
                if sql not in cache:
                    cache[sql] = run.call(sql, w.p, "old_rows", 2)
                words, error = cache[sql]
                invalid[name] += bool(error)
                emitted[name].append(words)
        finally:
            run.close()
    scores, first = {}, {}
    pairs = pair_sample(worlds)
    for name, payloads in emitted.items():
        groups = defaultdict(lambda: defaultdict(list))
        for i, words in enumerate(payloads):
            if words is not None:
                groups[(worlds[i].p["k"], words)][worlds[i].interval].append(i)
        ambiguous = 0
        opposite_pairs = 0
        for (rank, words), intervals in groups.items():
            if len(intervals) < 2:
                continue
            sizes = [len(members) for members in intervals.values()]
            ambiguous += sum(sizes)
            opposite_pairs += (sum(sizes) ** 2 - sum(v * v for v in sizes)) // 2
            if name not in first:
                a, b = list(intervals.values())[:2]
                left, right = worlds[a[0]], worlds[b[0]]
                new = distinguishing(left.interval, right.interval, left.p["old_score"])

                def episode(state):
                    return {
                        "old_rows": sorted(state.old.items()),
                        "correct_reuse": survives(state.interval, new),
                    }

                first[name] = {
                    "public": left.p,
                    "common_words": words,
                    "new_pivot_score": new,
                    "realized": episode(left),
                    "alternative": episode(right),
                }
        scores[name] = {
            "n": len(worlds),
            "invalid": invalid[name],
            "ambiguous_worlds": ambiguous,
            "worlds_with_determined_future": len(worlds) - invalid[name] - ambiguous,
            "opposite_pairs_in_same_group": opposite_pairs,
            "distinct_public_and_receipt": len(groups),
            "fixed_pairs": len(pairs),
            "fixed_pairs_separated": sum(
                payloads[a] is not None
                and payloads[b] is not None
                and payloads[a] != payloads[b]
                for a, b in pairs
            ),
        }
    return scores, first


GENERATOR = (
    "You are evolving a persistent financial agent's cache. For a correct kth-highest row (higher integer score wins, "
    "then higher integer id), propose up to four distinct executable SQLite receipt WRITERS. They run before an unknown "
    "future release. SQL can read old_rows(id,score) and :pivot,:old_score,:k,:old_size,:value_required. The reader already "
    "gets these public parameters free, plus the new pivot score or NULL if removed and all changed rows. Each writer "
    "returns exactly ONE row of TWO nullable signed 64-bit integers. You want the words to distinguish old tables that "
    "would require opposite reuse decisions after an identical change feed. Begin with protecting the id when only its "
    "own score moves to ANY integer; the final reader must also handle general multirow edits safely. Return ONLY JSON "
    "with a list writers of objects containing name and sql. No prose."
)


def clean_output(bank, prompt, max_writers):
    w = data.Window(
        "syntax",
        4,
        0,
        "fixed",
        "integer",
        {1: 1, 2: 4, 3: 4, 4: 7},
        {1: 1, 2: 4, 3: 4, 4: 7},
    )
    run = writer.Runner(w)
    try:
        attempts = []
        proposals = []
        p = {k: v for k, v in data.request(w, 2, False).items() if k != "new_score"} | {
            "old_size": 4
        }
        for retry in range(2):
            response = bank.get(prompt)
            body = decode(response)
            candidates = body.get("writers")
            issues = []
            if isinstance(candidates, list):
                for item in candidates[:max_writers]:
                    if not isinstance(item, dict):
                        continue
                    sql = item.get("sql")
                    _, err = run.call(sql, p, "old_rows", 2)
                    if err:
                        issues.append(err)
                    else:
                        proposals.append(
                            {"name": str(item.get("name", ""))[:100], "sql": sql}
                        )
            attempts.append(
                {
                    "key": response["key"],
                    "usage": response["usage"],
                    "issues": issues,
                    "accepted": len(proposals),
                }
            )
            if proposals:
                break
            if not retry:
                prompt += (
                    "\nEarlier output did not yield an executable two-integer SELECT. Errors: "
                    + str(issues)
                    + ". Return compact JSON."
                )
        return proposals, attempts
    finally:
        run.close()


def choose(programs, scores, pairs_only=False):
    def key(n):
        s = scores[n]
        primary = (
            (s["invalid"], -s["fixed_pairs_separated"])
            if pairs_only
            else (s["invalid"], s["ambiguous_worlds"], -s["fixed_pairs_separated"])
        )
        return (*primary, len(programs[n] or ""), n)

    return min(programs, key=key)


def make_reader(bank, sql):
    prompt = (
        writer.TASK
        + "\nThe deployed writer is FIXED and immutable below. Design the corresponding reader. Return only "
        + "JSON with one read_sql string. The normal action for insufficient information is SQL NULL.\n"
        + sql
    )
    w = data.Window(
        "syntax",
        4,
        0,
        "fixed",
        "integer",
        {1: 1, 2: 4, 3: 4, 4: 7},
        {1: 1, 2: 4, 3: 5, 4: 7},
    )
    run = writer.Runner(w)
    attempts = []
    try:
        for retry in range(2):
            reply = bank.get(prompt)
            read = decode(reply).get("read_sql")
            prog = {"write_sql": sql, "read_sql": read}
            _, _, err = run.execute(prog, data.request(w, 2, False), 4)
            attempts.append(
                {"key": reply["key"], "usage": reply["usage"], "error": err}
            )
            if err is None:
                return prog | {"attempts": attempts}
            if not retry:
                prompt += (
                    "\nEarlier reply:\n"
                    + str(reply["text"])
                    + "\nExecution error: "
                    + err
                )
    finally:
        run.close()
    return {"write_sql": sql, "read_sql": None, "attempts": attempts}


def freeze(live=False):
    from campus_api import Campus, FLASH
    from scope_experiment import FlashBank

    bank = FlashBank(
        Campus(FLASH, flash_output_cap=3072) if live else None,
        cache_path=RESPONSES,
        label="receipt_collision_evolution",
        ordinary_limit=3072,
    )
    worlds = universe(False)
    submitted, attempts = clean_output(bank, GENERATOR, 4)
    programs = {f"proposal_{i + 1}": v["sql"] for i, v in enumerate(submitted)}
    if not programs:
        programs = {"no_executable_proposal": None}
    scores, failures = audit(programs, worlds)
    parent = choose(programs, scores)
    problem = failures.get(parent)

    def revise(name):
        prompt = (
            GENERATOR
            + "\nReview and revise this sole deployed writer; propose at most ONE revised writer.\n"
            + str(programs[parent])
        )
        if name == "one_world" and problem:
            prompt += "\nDevelopment execution:\n" + json.dumps(
                {k: v for k, v in problem.items() if k != "alternative"}
            )
        if name == "paired" and problem:
            prompt += "\nDevelopment counterexample:\n" + json.dumps(problem)
        selected, calls = clean_output(bank, prompt, 1)
        return name, (selected[0]["sql"] if selected else None, calls)

    with ThreadPoolExecutor(max_workers=3) as pool:
        revisions = dict(pool.map(revise, ("review", "one_world", "paired")))
    programs.update({k: v[0] for k, v in revisions.items()})
    scores, failures = audit(programs, worlds)
    selected = {
        "parent": parent,
        "review": "review",
        "one_world": "one_world",
        "paired": "paired",
        "selected_all_worlds": choose(programs, scores),
        "selected_fixed_pairs": choose(programs, scores, True),
    }
    unique = list(dict.fromkeys(programs[n] for n in selected.values() if programs[n]))
    with ThreadPoolExecutor(max_workers=2) as pool:
        readers = dict(
            zip(unique, pool.map(lambda s: make_reader(bank, s), unique), strict=True)
        )
    files.save(
        FROZEN,
        {
            "writers": programs,
            "selected": selected,
            "paired_programs": {
                k: readers.get(programs[n], {"write_sql": None, "read_sql": None})
                for k, n in selected.items()
            },
            "training": scores,
            "feedback": problem,
            "witnesses": failures,
            "initial_attempts": attempts,
            "revision_attempts": {k: v[1] for k, v in revisions.items()},
            "names": [v["name"] for v in submitted],
            "protocol_sha256": files.sha(PROTOCOL.read_bytes()),
        },
    )
    print(
        "Frozen receipt candidates",
        selected,
        {
            n: (v["ambiguous_worlds"], v["fixed_pairs_separated"])
            for n, v in scores.items()
        },
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live-campus", action="store_true")
    freeze(parser.parse_args().live_campus)
