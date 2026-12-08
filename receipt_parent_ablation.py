"""Isolate copying the failed SQL parent from executing an already-correct local representation."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from difflib import SequenceMatcher
import itertools
import json

from notice_scope_evolution import decode
import quantlib_calendar_data as files
import receipt_breadth_model as breadth
import receipt_interface_bench as receiver
import receipt_interface_repair as repair

PROTOCOL = repair.PROTOCOL.parent / "parent_protocol.json"
FROZEN = repair.FROZEN.parent / "receipt_parent_policies.json"
RESPONSES = repair.FROZEN.parent / "receipt_parent_responses.jsonl"
OUT = repair.FROZEN.parent / "receipt_parent_benchmark.json"
PARENT = ("visible", "omitted")
FORMULAS = ("none", "given")


def freeze(live=False):
    from campus_api import Campus, FLASH
    from scope_experiment import FlashBank

    bank = FlashBank(
        Campus(FLASH, flash_output_cap=1500) if live else None,
        cache_path=RESPONSES,
        label="receipt_parent_ablation",
        ordinary_limit=1500,
    )
    initial = files.load(breadth.FROZEN)["writers"]["initial"]
    prior = files.load(repair.FROZEN)
    parent_line = "\nYour previously deployed pair: " + json.dumps(
        {k: initial[k] for k in ("write_sql", "read_sql")}
    )

    def submit(params):
        i, kind, form = params
        key = f"{i}/{kind}/{form}"
        if kind == "visible" and form == "none":
            row = prior["repairs"][f"{i}/advised/same_edits"]
            return key, {
                k: row[k] for k in ("program", "key", "finish_reason", "usage")
            }
        question = repair.prompt(prior["blocks"][i], initial, "advised", "same_edits")
        if kind == "omitted":
            if question.count(parent_line) != 1:
                raise ValueError("Unrecognized parent-code section")
            question = question.replace(parent_line, "")
        if form == "given":
            equations = prior["repairs"][f"{i}/compiled/same_edits"]["source"]
            question += (
                "\nA previous model proposed these scalar expressions. Assemble the two complete executable queries using them: "
                + json.dumps(equations, sort_keys=True)
            )
        response = bank.get(question)
        obj = decode(response)
        program = {k: obj.get(k) for k in ("write_sql", "read_sql")}
        return key, dict(
            program=program,
            key=response["key"],
            finish_reason=response["finish_reason"],
            usage=response["usage"],
        )

    with ThreadPoolExecutor(max_workers=3 if live else 1) as pool:
        candidates = dict(
            pool.map(submit, itertools.product(range(4), PARENT, FORMULAS))
        )
    files.save(
        FROZEN,
        dict(
            repairs=candidates,
            protocol_sha256=files.sha(PROTOCOL.read_bytes()),
            preceding_sha256=files.sha(repair.FROZEN.read_bytes()),
        ),
    )
    print(
        "Frozen parent ablation",
        len(candidates),
        "conditions including four reused",
        flush=True,
    )


def run():
    frozen = files.load(FROZEN)
    if frozen["protocol_sha256"] != files.sha(PROTOCOL.read_bytes()):
        raise ValueError("Parent ablation protocol mismatch")
    programs = {n: r["program"] for n, r in frozen["repairs"].items()}
    result = receiver.evaluate(programs)
    actual = files.load(breadth.FROZEN)["writers"]["initial"]
    similarity = {}
    for n, p in programs.items():
        similarity[n] = {}
        for k in ("write_sql", "read_sql"):
            s = p.get(k) or ""
            q = actual[k]
            similarity[n][k] = dict(
                exact=s == q,
                ratio=round(SequenceMatcher(None, s, q, autojunk=False).ratio(), 6),
            )
    passed = {}
    for kind, form in itertools.product(PARENT, FORMULAS):
        passed[f"{kind}/{form}"] = [
            all(
                v[f"{i}/{kind}/{form}"]["correct_direct"]
                == v[f"{i}/{kind}/{form}"]["queries"]
                for v in result["results"].values()
            )
            for i in range(4)
        ]
    files.save(
        OUT,
        result
        | dict(
            passed=passed,
            similarity=similarity,
            frozen_sha256=files.sha(FROZEN.read_bytes()),
        ),
    )
    print(
        "Parent ablation fully correct",
        {k: sum(v) for k, v in passed.items()},
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--live-campus", action="store_true")
    args = parser.parse_args()
    freeze(args.live_campus) if args.freeze or args.live_campus else run()
