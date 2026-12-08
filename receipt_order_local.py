"""Repair a certified lossy writer while controlling the reader and old code shown to the model."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import json

from notice_scope_evolution import decode
import quantlib_calendar_data as files
import receipt_interface_repair as compiler
import receipt_order_bench as receiver
import receipt_order_model as first
import receipt_stream_model as runtime
import receipt_writer_agent as writer

PROTOCOL = first.PROTOCOL.parent / "local_order_protocol.json"
FROZEN = first.FROZEN.parent / "receipt_local_order_policies.json"
RESPONSES = first.FROZEN.parent / "receipt_local_order_responses.jsonl"
OUT = first.FROZEN.parent / "receipt_local_order_benchmark.json"
SCOPES = ("joint", "writer_only")
CONTEXTS = ("show_writer", "omit_writer")
ELIGIBLE = (
    ("count", "1"),
    ("linear", "(:id+1)"),
    ("reverse_linear", "(12-:id)"),
    ("alternating", "(1-2*(:id%2))"),
    ("mod2", "(1 << (:id%2))"),
    ("mod3", "(1 << (:id%3))"),
    ("position", "(1 << :id)"),
    ("reverse_position", "(1 << (11-:id))"),
    ("spaced", "(1 << (2*:id))"),
)


def select(prior):
    for name, old in sorted(prior["repairs"].items()):
        if name.split("/")[1] != "choose" or old["error"]:
            continue
        idx = int(name.split("/")[0])
        witness = prior["blocks"][idx]
        words = []
        for record in witness["histories"]:
            x = tuple(record["old"])
            y = list(x)
            for j, a, b in record["edits"]:
                y[j] = b
            case = first.Ordered(
                "anchor",
                "development",
                x,
                tuple(y),
                (1,) * len(x),
                threshold=witness["threshold"],
                count=2,
            )
            env = writer.Runner(runtime.window(case))
            try:
                w, _, e = runtime.execute(env, old["program"], case.public())
            finally:
                env.close()
            if e:
                break
            words.append(w)
        if len(words) == 2 and words[0] == words[1]:
            return name, old
    raise ValueError("No demonstrated writer collision in model family")


def search(block, old_reader):
    candidates = {}
    matching = {1: [], 2: []}
    for label, weight in ELIGIBLE:
        expr = f"((:x > :threshold) * {weight})"
        prog = compiler.compile_pair(
            dict(row_expr=expr, flag_expr=old_reader), with_index=True, bitwise=True
        )
        candidates[label] = prog
        passing = []
        for r in block["histories"]:
            x = tuple(r["old"])
            y = list(x)
            for i, a, b in r["edits"]:
                y[i] = b
            q = first.Ordered(
                "development",
                "ordered",
                x,
                tuple(y),
                (1,) * len(x),
                threshold=block["threshold"],
                count=2,
            )
            env = writer.Runner(runtime.window(q))
            try:
                _, answer, error = runtime.execute(env, prog, q.public())
            finally:
                env.close()
            passing.append(
                not error and answer is not None and int(answer) == r["correct_reuse"]
            )
        for n in (1, 2):
            if all(passing[:n]):
                matching[n].append(label)
    return candidates, matching


def freeze(live=False):
    from scope_experiment import FlashBank
    from campus_api import Campus, FLASH

    bank = FlashBank(
        Campus(FLASH, flash_output_cap=2048) if live else None,
        cache_path=RESPONSES,
        ordinary_limit=2048,
        label="receipt_order_local_repair",
    )
    parent_key, parent = select(files.load(first.FROZEN))
    old = parent["source"]
    records = first.blocks(parent["program"], n=5)

    def submit(args):
        i, scope, ctx = args
        block = records[i]
        prompt = (
            "Repair a deployed financial agent. Its current flag should be 1 iff at least one pair of consecutive periods "
            "both has a measurement strictly above a threshold. Up to twelve periods, indexed 0..n-1 from oldest. Before "
            "any revision, the runtime saves the SUM of your integer row_expr over all periods. On a release it updates that "
            "integer by adding row_expr(new)-row_expr(old) for every edited id, then computes flag_expr and compares its "
            "result to the old public flag. A row expression can use :x, :threshold, :id. A flag expression can use :s "
            "(the updated sum), :n, :threshold and :k fixed at 2. SQLite scalar comparisons, arithmetic and bitwise "
            "operators are allowed; tables and SELECT are unavailable. Avoid wrong answers, then minimize NULL rereads. "
            "\nDeployed reader expression: " + old["flag_expr"]
        )
        if ctx == "show_writer":
            prompt += "\nDeployed writer expression: " + old["row_expr"]
        prompt += "\nInstrumented replays of this deployed writer. Both outputs and the full update are identical yet the "
        prompt += "correct actions differ: " + json.dumps(
            {"threshold": block["threshold"], "histories": block["histories"]}
        )
        if scope == "writer_only":
            prompt += "\nThe reader is frozen. Submit only JSON with row_expr, supplying the new writer for this reader. No explanation."
        else:
            prompt += "\nYou may edit both components. Submit only JSON with row_expr and flag_expr. No explanation."
        resp = bank.get(prompt)
        obj = decode(resp)
        source = {
            "row_expr": obj.get("row_expr"),
            "flag_expr": old["flag_expr"]
            if scope == "writer_only"
            else obj.get("flag_expr"),
        }
        error = None
        try:
            p = compiler.compile_pair(source, with_index=True, bitwise=True)
        except ValueError as exc:
            p = {"write_sql": None, "read_sql": None}
            error = str(exc)
        return f"{i}/{scope}/{ctx}", dict(
            source=source,
            program=p,
            error=error,
            key=resp["key"],
            usage=resp["usage"],
            finish_reason=resp["finish_reason"],
        )

    with ThreadPoolExecutor(max_workers=3 if live else 1) as pool:
        repairs = dict(pool.map(submit, product(range(4), SCOPES, CONTEXTS)))
    controls = {"keep": parent["program"]}
    searches = {}
    for i, block in enumerate(records):
        candidates, matches = search(block, old["flag_expr"])
        controls["linear"] = candidates["linear"]
        for n, labels in matches.items():
            searches[f"{i}/{n}"] = labels
            controls[f"grammar/{i}/{n}"] = (
                candidates[labels[0]] if labels else parent["program"]
            )
    files.save(
        FROZEN,
        dict(
            parent=parent_key,
            repairs=repairs,
            controls=controls,
            searches=searches,
            blocks=records,
            protocol_sha256=files.sha(PROTOCOL.read_bytes()),
            prior_sha256=files.sha(first.FROZEN.read_bytes()),
        ),
    )
    print("Frozen scoped writer repairs", parent_key, len(repairs), flush=True)


def run():
    frozen = files.load(FROZEN)
    if frozen["protocol_sha256"] != files.sha(PROTOCOL.read_bytes()):
        raise ValueError("Local repair protocol mismatch")
    programs = {k: v["program"] for k, v in frozen["repairs"].items()} | frozen[
        "controls"
    ]
    result = receiver.evaluate(programs, receiver.windows((6,), 12, 12))

    def passed(n):
        a = result["totals"][n]
        return a["correct_direct"] == a["queries"]

    cells = {
        f"{s}/{c}": [passed(f"{i}/{s}/{c}") for i in range(4)]
        for s, c in product(SCOPES, CONTEXTS)
    }
    selected = {n: passed(n) for n in frozen["controls"]}
    files.save(
        OUT,
        result
        | dict(
            cells=cells,
            control_pass=selected,
            frozen_sha256=files.sha(FROZEN.read_bytes()),
        ),
    )
    print(
        "Fully correct scoped repairs",
        {k: sum(v) for k, v in cells.items()},
        selected,
        dict(result["source"]),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live-campus", action="store_true")
    parser.add_argument("--freeze", action="store_true")
    args = parser.parse_args()
    freeze(args.live_campus) if args.live_campus or args.freeze else run()
