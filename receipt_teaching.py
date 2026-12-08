"""Select equally sound old-writer failures by the executable repairs they eliminate."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import chain, combinations, product
import json
import hashlib
import random

from notice_scope_evolution import decode
import quantlib_calendar_data as files
import receipt_interface_repair as compiler
import receipt_new_vintages as new
import receipt_order_bench as receiver
import receipt_order_graph as graph
import receipt_order_local as local
import receipt_order_model as ordered
import receipt_stream_model as runtime
import receipt_writer_agent as writer

PROTOCOL = new.PROTOCOL
FROZEN = local.FROZEN.parent / "receipt_teaching_policies.json"
RESPONSES = local.FROZEN.parent / "receipt_teaching_responses.jsonl"
OUT = local.FROZEN.parent / "receipt_teaching_benchmark.json"


def training(rows=None, action_signatures=None):
    _, parent = local.select(files.load(ordered.FROZEN))
    flag = parent["source"]["flag_expr"]
    if rows is None:
        rows = {n: f"((:x > :threshold) * {w})" for n, w in local.ELIGIBLE}
    prog = {
        n: compiler.compile_pair(
            dict(row_expr=exp, flag_expr=flag), with_index=True, bitwise=True
        )
        for n, exp in rows.items()
    }
    stats = Counter()
    examples = []
    full = (1 << len(prog)) - 1
    traces = (
        {n: hashlib.sha256() for n in rows} if action_signatures is not None else {}
    )
    for n in (4, 5, 6):
        observations = {}
        for x, i in product(range(1 << n), range(n)):
            old = graph.bits(x, n)
            new_rows = graph.bits(x ^ (1 << i), n)
            c = ordered.Ordered(
                "dev", "teaching", old, new_rows, (1,) * n, threshold=0, count=2
            )
            target = c.truth(old) == c.truth(new_rows)
            env = writer.Runner(runtime.window(c))
            try:
                params = c.public()
                word, err = env.call(
                    parent["program"]["write_sql"], params, "old_rows", 1
                )
                if err:
                    raise ValueError(err)
                passed = 0
                for j, (label, p) in enumerate(prog.items()):
                    _, a, e = runtime.execute(env, p, params)
                    if action_signatures is not None:
                        traces[label].update(receiver.action_symbol(a, e))
                    if not e and a is not None and a == target:
                        passed |= 1 << j
                    stats["candidate_pair_executions"] += 1
            finally:
                env.close()
            rec = dict(
                old=old,
                old_flag=int(c.truth(old)),
                word=word[0],
                edits=c.edits,
                correct_reuse=int(target),
            )
            observations[x, i] = (rec, passed)
            stats["parent_writer_executions"] += 1
        for x, y in combinations(range(1 << n), 2):
            if x.bit_count() != y.bit_count() or graph.flag(x) != graph.flag(y):
                continue
            for i in range(n):
                a, p = observations[x, i]
                b, q = observations[y, i]
                if (
                    a["edits"] != b["edits"]
                    or a["word"] != b["word"]
                    or a["correct_reuse"] == b["correct_reuse"]
                ):
                    continue
                examples.append(
                    dict(
                        key=f"{n}/{x}/{y}/{i}",
                        evidence=[a, b],
                        eliminates=full ^ (p & q),
                    )
                )
    stats.update(
        verified_examples=len(examples),
        distinct_elimination_masks=len({r["eliminates"] for r in examples}),
    )
    if action_signatures is not None:
        action_signatures.update({label: h.hexdigest() for label, h in traces.items()})
    return parent, rows, prog, examples, stats


def choose(examples, seed, budget, strategy):
    entries = examples.copy()
    random.Random(f"receipt-teaching/{seed}").shuffle(entries)
    if strategy == "random":
        return entries[:budget]
    by_mask = {}
    for item in entries:
        by_mask.setdefault(item["eliminates"], item)
    pool = list(by_mask.values())
    if budget == 1:
        return [max(pool, key=lambda e: e["eliminates"].bit_count())]
    if len(pool) == 1:
        return entries[:budget]
    return list(
        max(
            combinations(pool, 2),
            key=lambda pair: (
                pair[0]["eliminates"] | pair[1]["eliminates"]
            ).bit_count(),
        )
    )


def freeze(live=False):
    from campus_api import Campus, FLASH
    from scope_experiment import FlashBank

    bank = FlashBank(
        Campus(FLASH, flash_output_cap=1500) if live else None,
        cache_path=RESPONSES,
        ordinary_limit=1500,
        label="receipt_counterexample_teaching",
    )
    parent, rows, programs, examples, stats = training()
    flag = parent["source"]["flag_expr"]
    curricula = {}
    controls = {}
    for seed, q, strategy in product(range(16), (1, 2), ("random", "targeted")):
        selected = choose(examples, seed, q, strategy)
        eliminated = 0
        for ex in selected:
            eliminated |= ex["eliminates"]
        survivors = [n for j, n in enumerate(rows) if not (eliminated >> j) & 1]
        key = f"{seed}/{q}/{strategy}"
        curricula[key] = dict(
            examples=[e["key"] for e in selected],
            survivors=survivors,
            selected=survivors[0],
        )
        controls["first/" + key] = programs[survivors[0]]
    by_key = {r["key"]: r["evidence"] for r in examples}

    def submit(args):
        seed, strategy, mode = args
        key = f"{seed}/{strategy}/{mode}"
        selection = curricula[f"{seed}/1/{strategy}"]["examples"]
        evidence = by_key[selection[0]]
        menu = list(rows)
        random.Random(f"teaching-menu/{seed}").shuffle(menu)
        prompt = (
            "Replace the writer of a financial agent that answers whether ANY adjacent pair of its periods are both "
            "strictly above :threshold. Indices :id=0..n-1 run oldest to newest, n<=12. The runtime saves the sum of "
            "your per-period integer row_expr(:x,:id,:threshold), then updates the sum using indexed changes of "
            "the rows. Its existing fixed reader turns the updated sum :s into a flag with this exact SQLite "
            "expression: "
            + flag
            + ". On equal old and new flag the correct reuse label is 1.\n"
            "Below are actual old-writer replays, same word and edits but opposite correct actions. Threshold is 0. "
            + json.dumps(evidence)
        )
        if mode == "menu":
            prompt += (
                "\nThese are indexed candidates for the new row expression: "
                + json.dumps({i + 1: rows[label] for i, label in enumerate(menu)})
            )
            prompt += '\nSelect one program for all future cases. Return JSON {"choice": integer}. No explanation.'
        else:
            prompt += '\nWrite one scalar SQLite row expression. Arithmetic, CASE, comparisons, &, |, <<, >> allowed. Return JSON {"row_expr": string}. No explanation.'
        response = bank.get(prompt)
        obj = decode(response)
        error = None
        try:
            if mode == "menu":
                i = obj.get("choice")
                if type(i) is not int or not 1 <= i <= len(menu):
                    raise ValueError("No valid candidate selection")
                expr = rows[menu[i - 1]]
            else:
                expr = obj.get("row_expr")
            pr = compiler.compile_pair(
                dict(row_expr=expr, flag_expr=flag), with_index=True, bitwise=True
            )
        except ValueError as exc:
            pr = {"write_sql": None, "read_sql": None}
            error = str(exc)
        return key, dict(
            program=pr,
            source=obj,
            menu=menu if mode == "menu" else None,
            error=error,
            key=response["key"],
            finish_reason=response["finish_reason"],
            usage=response["usage"],
        )

    with ThreadPoolExecutor(max_workers=3 if live else 1) as pool:
        responses = dict(
            pool.map(
                submit, product(range(4), ("random", "targeted"), ("open", "menu"))
            )
        )
    used = {k for cur in curricula.values() for k in cur["examples"]}
    files.save(
        FROZEN,
        dict(
            repairs=responses,
            curricula=curricula,
            controls=controls,
            candidates=programs,
            examples={k: by_key[k] for k in sorted(used)},
            training=stats,
            protocol_sha256=files.sha(PROTOCOL.read_bytes()),
            predecessor=files.sha(ordered.FROZEN.read_bytes()),
        ),
    )
    print("Teaching development", dict(stats), flush=True)


def run():
    f = files.load(FROZEN)
    if f["protocol_sha256"] != files.sha(PROTOCOL.read_bytes()):
        raise ValueError("Teaching protocol mismatch")
    programs = (
        f["controls"]
        | {"candidate/" + k: p for k, p in f["candidates"].items()}
        | {k: r["program"] for k, r in f["repairs"].items()}
    )
    source = {}
    result = receiver.evaluate(
        programs, chain(receiver.binary_windows((7,)), new.windows(source))
    )

    def passed(n):
        m = result["totals"][n]
        return m["correct_direct"] == m["queries"]

    controls = {
        f"{q}/{s}": [passed(f"first/{i}/{q}/{s}") for i in range(16)]
        for q, s in product((1, 2), ("random", "targeted"))
    }
    model = {
        f"{s}/{m}": [passed(f"{i}/{s}/{m}") for i in range(4)]
        for s, m in product(("random", "targeted"), ("open", "menu"))
    }
    files.save(
        OUT,
        result
        | dict(
            controls=controls,
            model=model,
            archives=source,
            frozen_sha256=files.sha(FROZEN.read_bytes()),
            sources_sha256=files.sha(new.MANIFEST.read_bytes()),
        ),
    )
    print("New indicators", dict(result["source"]), source, flush=True)
    print(
        "Successful extrapolation",
        {k: sum(v) for k, v in controls.items()},
        {k: sum(v) for k, v in model.items()},
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live-campus", action="store_true")
    parser.add_argument("--freeze", action="store_true")
    args = parser.parse_args()
    freeze(args.live_campus) if args.live_campus or args.freeze else run()
