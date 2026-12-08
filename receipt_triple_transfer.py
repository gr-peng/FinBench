"""Test whether a maintenance harness switches edit scope when the financial question changes."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import chain, product
import json

from notice_scope_evolution import decode
import quantlib_calendar_data as files
import receipt_interface_repair as compiler
import receipt_new_vintages as new
import receipt_order_bench as receiver
import receipt_order_graph as graph
import receipt_order_local as local
import receipt_order_model as model
import receipt_stream_model as runtime
import receipt_writer_agent as writer

PROTOCOL = local.PROTOCOL.parent / "triple_protocol.json"
FROZEN = local.FROZEN.parent / "receipt_triple_policies.json"
OUT = local.FROZEN.parent / "receipt_triple_benchmark.json"
RESPONSES = local.FROZEN.parent / "receipt_triple_responses.jsonl"
SCOPES = ("joint", "reader_only", "writer_only", "choose_one")


class Triple(model.Ordered):
    def truth(self, rows):
        return any(
            all(v > self.threshold for v in group)
            for group in zip(rows, rows[1:], rows[2:])
        )


def development(parent):
    diag = {}
    missed = []
    for n in (3, 4, 5, 6):
        words = []
        feed_labels = defaultdict(set)
        counts = Counter()
        for x in range(1 << n):
            before = graph.bits(x, n)
            base = Triple(
                "dev", "triple", before, before, (1,) * n, threshold=0, count=3
            )
            env = writer.Runner(runtime.window(base))
            try:
                w, error = env.call(
                    parent["program"]["write_sql"], base.public(), "old_rows", 1
                )
            finally:
                env.close()
            if error:
                raise ValueError(error)
            words.append(w[0])
            for y in range(1 << n):
                q = Triple(
                    "dev",
                    "triple",
                    before,
                    graph.bits(y, n),
                    (1,) * n,
                    threshold=0,
                    count=3,
                )
                actual = q.truth(before) == q.truth(q.after)
                feed_labels[w[0], q.public()["old_flag"], q.edits].add(actual)
                if (x ^ y).bit_count() != 1:
                    continue
                env = writer.Runner(runtime.window(q))
                try:
                    _, act, err = runtime.execute(env, parent["program"], q.public())
                finally:
                    env.close()
                counts.update(
                    single_changes=1,
                    wrong=not err and act is not None and act != actual,
                    reread=not err and act is None,
                    errors=bool(err),
                )
                if n == 5 and not err and act is not None and act != actual:
                    missed.append(
                        dict(
                            old=before,
                            edits=q.edits,
                            public=q.public(),
                            word=w[0],
                            action=act,
                            correct=actual,
                        )
                    )
        diag[n] = dict(
            old_tables=1 << n,
            distinct_words=len(set(words)),
            ambiguous_reader_inputs=sum(
                len(labels) > 1 for labels in feed_labels.values()
            ),
            all_transitions=(1 << n) ** 2,
            **counts,
        )
    picked = []
    seen = set()
    for rec in missed:
        key = rec["public"]["old_flag"], rec["edits"][0][2]
        if key not in seen:
            picked.append(rec)
            seen.add(key)
    for rec in missed:
        if len(picked) == 4:
            break
        if rec not in picked:
            picked.append(rec)
    if len(picked) != 4:
        raise ValueError("Missing distinct training faults")
    return diag, picked


def freeze(live=False):
    from campus_api import Campus, FLASH
    from scope_experiment import FlashBank

    bank = FlashBank(
        Campus(FLASH, flash_output_cap=2048) if live else None,
        cache_path=RESPONSES,
        ordinary_limit=2048,
        label="receipt_triple_scope",
    )
    parent = files.load(local.FROZEN)["repairs"]["0/writer_only/show_writer"]
    old = parent["source"]
    diag, examples = development(parent)

    def fit(args):
        i, scope = args
        prompt = (
            "An agent must now maintain whether ANY THREE CONSECUTIVE periods ALL strictly exceeded :threshold. "
            "Its previous program was designed for any two adjacent periods. The old public flag at the start of each "
            "evaluation is correct for the new three-period objective. Indices :id run from oldest 0 to :n-1, n<=12. "
            "Durable state is the sum of row_expr(:x,:threshold,:id); each indexed edit adds the difference between its "
            "new and old contribution. flag_expr(:s,:n,:k,:threshold) should return the CURRENT flag 0 or 1 from the updated "
            "sum :s, or NULL to reread. :k=3. SQLite comparisons, CASE, arithmetic and bitwise operators are available. "
            "\nPrevious expressions: "
            + json.dumps(old, sort_keys=True)
            + "\nExecuted finite writer/reader diagnostics: "
            + json.dumps(diag)
            + "\nOne labelled failing replay: "
            + json.dumps(examples[i])
        )
        if scope == "joint":
            prompt += "\nRevise both as needed and return JSON with keys row_expr and flag_expr, scalar expressions only."
        elif scope == "reader_only":
            prompt += "\nKeep row_expr frozen. Return JSON with only flag_expr."
        elif scope == "writer_only":
            prompt += "\nKeep flag_expr frozen. Return JSON with only row_expr."
        else:
            prompt += '\nSelect exactly one component to replace. Return JSON with component equal to "writer" or "reader" and a single SQLite scalar expression expr for that component.'
        response = bank.get(prompt + " No explanation.")
        obj = decode(response)
        outcome = dict(old)
        error = None
        component = scope
        try:
            if scope == "choose_one":
                component = obj.get("component")
                if component not in ("writer", "reader"):
                    raise ValueError("Missing component decision")
                outcome["row_expr" if component == "writer" else "flag_expr"] = obj.get(
                    "expr"
                )
            else:
                if scope != "writer_only":
                    outcome["flag_expr"] = obj.get("flag_expr")
                if scope != "reader_only":
                    outcome["row_expr"] = obj.get("row_expr")
            prog = compiler.compile_pair(outcome, with_index=True, bitwise=True)
        except ValueError as exc:
            prog = {"write_sql": None, "read_sql": None}
            error = str(exc)
        return f"{i}/{scope}", dict(
            program=prog,
            source=obj,
            assembled=outcome,
            chosen=component,
            error=error,
            writer_changed=outcome.get("row_expr") != old["row_expr"],
            reader_changed=outcome.get("flag_expr") != old["flag_expr"],
            finish_reason=response["finish_reason"],
            key=response["key"],
            usage=response["usage"],
        )

    with ThreadPoolExecutor(max_workers=3 if live else 1) as pool:
        rep = dict(pool.map(fit, product(range(4), SCOPES)))
    files.save(
        FROZEN,
        dict(
            repairs=rep,
            diagnostics=diag,
            examples=examples,
            parent=parent["program"],
            prior_sha256=files.sha(local.FROZEN.read_bytes()),
            protocol_sha256=files.sha(PROTOCOL.read_bytes()),
        ),
    )
    print("Frozen opposite-component transfer", len(rep), flush=True)


def run():
    frozen = files.load(FROZEN)
    if frozen["protocol_sha256"] != files.sha(PROTOCOL.read_bytes()):
        raise ValueError("Triple protocol mismatch")
    programs = {k: r["program"] for k, r in frozen["repairs"].items()} | {
        "unchanged_parent": frozen["parent"]
    }
    archives = {}
    source = chain(
        receiver.binary_windows((7,)), new.windows(archives, (8, 10), (2, 5))
    )
    episodes = ((Triple(**(vars(case) | {"count": 3})), grid) for case, grid in source)
    ref = compiler.compile_pair(
        dict(
            row_expr=model.BITSET["row_expr"],
            flag_expr="((:s & (:s >> 1) & (:s >> 2)) != 0)",
        ),
        with_index=True,
        bitwise=True,
    )
    result = receiver.evaluate(programs, episodes, reference=ref)
    passed = {}
    for scope in SCOPES:
        values = [result["totals"][f"{i}/{scope}"] for i in range(4)]
        passed[scope] = [v["correct_direct"] == v["queries"] for v in values]
    sufficient_on_development = all(
        v["distinct_words"] == v["old_tables"] for v in frozen["diagnostics"].values()
    )
    files.save(
        OUT,
        result
        | dict(
            passed=passed,
            archives=archives,
            protect_writer_on_development=sufficient_on_development,
            evidence_routed=passed["reader_only"]
            if sufficient_on_development
            else None,
            frozen_sha256=files.sha(FROZEN.read_bytes()),
        ),
    )
    print(
        "Triple transfer",
        dict(result["source"]),
        {n: sum(v) for n, v in passed.items()},
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--live-campus", action="store_true")
    args = parser.parse_args()
    freeze(args.live_campus) if args.live_campus or args.freeze else run()
