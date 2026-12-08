"""Compile model-written streaming reducers and deploy them against pre-existing financial memory."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import json
import sqlite3

from notice_scope_evolution import decode
import quantlib_calendar_data as files
import receipt_financial_labels as observed
import receipt_financial_regeneration as previous
import receipt_interface_repair as expression
import receipt_legacy_data as data
import receipt_legacy_scaling as scaling
import receipt_regular_bench as bench
import receipt_regular_learning as encoding
import receipt_regular_specs as spec

PROTOCOL = spec.PROTOCOL.parent / "financial_recurrence_protocol.json"
RESPONSES = spec.RESPONSES.parent / "receipt_financial_recurrence_responses.jsonl"
FROZEN = spec.FROZEN.parent / "receipt_financial_recurrence_policies.json"
OUT = spec.FROZEN.parent / "receipt_financial_recurrence_benchmark.json"


def compile_reducer(source):
    if (
        not isinstance(source, dict)
        or type(source.get("seed")) is not int
        or not 0 <= source["seed"] < 32
    ):
        raise ValueError("The reducer needs a valid five-bit integer seed")
    step = (
        "SELECT ("
        + "".join(expression.scalar(source.get("step"), {":s", ":b"}, bitwise=True))
        + ")"
    )
    accept = (
        "SELECT ("
        + "".join(expression.scalar(source.get("accept"), {":s"}, bitwise=True))
        + ")"
    )
    states = [source["seed"]]
    idx = {source["seed"]: 0}
    moves = []
    final = set()
    db = sqlite3.connect(":memory:")
    try:
        for state in states:
            flag = db.execute(accept, dict(s=state)).fetchone()[0]
            if flag not in (0, 1):
                raise ValueError("accept must return integer 0 or 1")
            if flag:
                final.add(idx[state])
            row = []
            for b in (0, 1):
                value = db.execute(step, dict(s=state, b=b)).fetchone()[0]
                if type(value) is not int or not 0 <= value < 32:
                    raise ValueError("step leaves the five-bit state space")
                if value not in idx:
                    idx[value] = len(states)
                    states.append(value)
                row.append(idx[value])
            moves.append(tuple(row))
    except sqlite3.Error as exc:
        raise ValueError(str(exc)) from exc
    finally:
        db.close()
    return spec.Automaton(tuple(moves), frozenset(final))


def freeze(live=False):
    from campus_api import Campus, FLASH
    from scope_experiment import FlashBank

    bank = FlashBank(
        Campus(FLASH, flash_output_cap=1200) if live else None,
        cache_path=RESPONSES,
        ordinary_limit=1200,
        label="receipt_financial_recurrence",
    )
    evidence = files.load(previous.FROZEN)["evidence"]

    def ask(cell):
        task, variant, condition = cell
        prompt = (
            "Write a reusable financial alert for a sequence of months, oldest first. A high month is encoded as 1, "
            "low as 0. The complete sequence, including short and empty inputs, must satisfy the following rule. "
            + spec.TASKS[task][variant]
            + " Return only JSON with integer seed, and SQLite scalar-expression strings step "
            "and accept. Use a single integer state 0..31; choose what it encodes. Begin at seed. For each next bit "
            ":b (0/1), step computes the replacement of :s, the state just before that bit. At end, accept sees only "
            ":s and must return integer 0 or 1. Available: arithmetic, comparison, CASE, ordinary SQLite & | ~ << >>, "
            "no tables, no arrays, no custom functions, no SQL statements, no XOR operator. Every reachable state must fit 0..31."
        )
        if condition == "four":
            prompt += (
                "\nFour verified historical CPI sequences and their correct labels: "
                + json.dumps(
                    [
                        dict(sequence="".join(map(str, e["word"])), flag=e["answer"])
                        for e in evidence[task]
                    ],
                    sort_keys=True,
                )
            )
        r = bank.get(prompt)
        obj = decode(r)
        return f"{task}/{variant}/{condition}", dict(
            source={k: obj.get(k) for k in ("seed", "step", "accept")},
            key=r["key"],
            usage=r["usage"],
            finish_reason=r["finish_reason"],
        )

    with ThreadPoolExecutor(max_workers=3 if live else 1) as pool:
        proposals = dict(
            pool.map(ask, product(spec.TASKS, range(2), previous.EVIDENCE))
        )
    files.save(
        FROZEN,
        dict(
            models=proposals,
            protocol_sha256=files.sha(PROTOCOL.read_bytes()),
            evidence_source_sha256=files.sha(previous.FROZEN.read_bytes()),
        ),
    )
    print("Frozen model-authored financial reducers", len(proposals), flush=True)


def run():
    f = files.load(FROZEN)
    if f["protocol_sha256"] != files.sha(PROTOCOL.read_bytes()):
        raise ValueError("Financial recurrence protocol mismatch")
    corpus = observed.inventories()
    results = {}
    cells = defaultdict(Counter)
    for key, r in f["models"].items():
        task, _, evidence = key.split("/")
        c = cells[evidence]
        c["submitted"] += 1
        try:
            m = compile_reducer(r["source"])
        except ValueError as exc:
            results[key] = dict(error=str(exc), equivalent=False)
            c["invalid"] += 1
            continue
        diff = spec.witness(m, spec.reference(task))
        misses = {
            g: sum(freq for w, freq in pop.items() if m.flag(w) != spec.truth(task, w))
            for g, pop in corpus.items()
        }
        c.update(equivalent=diff is None, passes_cpi=misses["early_cpi"] == 0)
        results[key] = dict(
            error=None,
            equivalent=diff is None,
            witness=diff,
            misses=misses,
            monitor=encoding.encode(m),
        )
    selected = {}
    deploy = {}
    for task, condition in product(spec.TASKS, previous.EVIDENCE):
        k = next(
            (
                k
                for k in (f"{task}/{i}/{condition}" for i in (0, 1))
                if results[k].get("misses", {}).get("early_cpi") == 0
            ),
            None,
        )
        selected[f"{task}/{condition}"] = k
        if task in ("recent", "regime") and k and results[k]["equivalent"]:
            deploy[k] = spec.parse(results[k]["monitor"])
    scores = defaultdict(Counter)
    verified = 0
    if deploy:
        for ep in data.history({}, (12, 36), (1, 7), (-5000, 0, 2500, 10000)):
            for k, m in deploy.items():
                task = k.split("/")[0]
                labels = bench.native(task, ep)
                for view in scaling.VIEWS:
                    actual, counts = bench.receiver(m, ep, view, labels)
                    expected, _ = bench.receiver(spec.reference(task), ep, view, labels)
                    if actual != expected:
                        raise ValueError(
                            "Newly generated reducer disagrees with the reference query schedule"
                        )
                    verified += 1
                    counts.pop("max_frontier", None)
                    scores[f"{k}/{view}"].update(counts)
    files.save(
        OUT,
        dict(
            results=results,
            cells=cells,
            selected_using_early_cpi=selected,
            previously_missing_deployments=scores,
            matched_query_schedules=verified,
            frozen_sha256=files.sha(FROZEN.read_bytes()),
        ),
    )
    print(
        "Reducer correctness",
        dict(cells),
        "newly deployed",
        list(deploy),
        "matched schedules",
        verified,
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--live-campus", action="store_true")
    args = parser.parse_args()
    freeze(args.live_campus) if args.live_campus or args.freeze else run()
