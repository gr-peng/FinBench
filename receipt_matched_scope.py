"""Route the same financial incident under two hidden, genuinely generated component changes."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import chain, product
import json

from notice_scope_evolution import decode
import quantlib_calendar_data as files
import receipt_interface_repair as compiler
import receipt_new_vintages as vintages
import receipt_order_bench as receiver
import receipt_order_graph as graph
import receipt_order_local as local
import receipt_order_model as order
import receipt_stream_model as runtime
import receipt_triple_transfer as triple
import receipt_writer_agent as writer

PROTOCOL = local.PROTOCOL.parent / "matched_scope_protocol.json"
FROZEN = local.FROZEN.parent / "receipt_matched_scope_policies.json"
RESPONSES = local.FROZEN.parent / "receipt_matched_scope_responses.jsonl"
OUT = local.FROZEN.parent / "receipt_matched_scope_benchmark.json"
VIEWS = ("incident", "one_probe", "complete_binary_map")


def assemble():
    healthy = files.load(local.FROZEN)["repairs"]["0/writer_only/show_writer"]["source"]
    bad_write = files.load(order.FROZEN)["repairs"]["0/choose/single"]["source"][
        "row_expr"
    ]
    bad_read = files.load(triple.FROZEN)["repairs"]["0/choose_one"]["assembled"][
        "flag_expr"
    ]
    damaged = {
        "writer": healthy | {"row_expr": bad_write},
        "reader": healthy | {"flag_expr": bad_read},
    }

    def make(pair):
        return compiler.compile_pair(pair, with_index=True, bitwise=True)

    patches = {
        f"{who}/{side}": make(pair | {key: healthy[key]})
        for who, pair in damaged.items()
        for side, key in (("writer", "row_expr"), ("reader", "flag_expr"))
    }
    return {n: make(p) for n, p in damaged.items()}, patches


def native(x, y, n=5):
    return order.Ordered(
        "development", "adjacent", graph.bits(x, n), graph.bits(y, n), (1,) * n, count=2
    )


def replay(case, pair):
    env = writer.Runner(runtime.window(case))
    try:
        word, ans, error = runtime.execute(env, pair, case.public())
    finally:
        env.close()
    if error:
        raise ValueError(error)
    return word[0], ans


def development(packages, n=5):
    size = 1 << n
    words = {
        label: [replay(native(x, x, n), p)[0] for x in range(size)]
        for label, p in packages.items()
    }
    maps = {}
    for label, values in words.items():
        interpretations = defaultdict(set)
        for x, y in product(range(size), repeat=2):
            q = native(x, y, n)
            interpretations[values[x], q.public()["old_flag"], q.edits].add(
                q.truth(q.after)
            )
        maps[label] = dict(
            domain_width=n,
            all_old_tables=size,
            all_transitions=size * size,
            distinct_words=len(set(values)),
            ambiguous_reader_inputs=sum(len(v) > 1 for v in interpretations.values()),
        )
    found = []
    counts = Counter()
    for x, i in product(range(size), range(n)):
        y = x ^ (1 << i)
        q = native(x, y, n)
        old = q.truth(q.before)
        correct = old == q.truth(q.after)
        actions = [replay(q, p)[1] for p in packages.values()]
        counts["all_alert_candidates"] += 1
        if any(a is None or a == correct for a in actions) or actions[0] != actions[1]:
            continue
        counts["matched_wrong_actions"] += 1
        for z in range(size):
            if z == x or x.bit_count() != z.bit_count():
                continue
            r = native(z, z ^ (1 << i), n)
            if (
                r.edits != q.edits
                or r.truth(r.before) != old
                or r.truth(r.after) == q.truth(q.after)
            ):
                continue
            counts["single_probe_available"] += 1
            matches = {n: word[x] == word[z] for n, word in words.items()}
            found.append(
                dict(
                    old=q.before,
                    edits=q.edits,
                    public=q.public(),
                    wrong=actions[0],
                    correct=correct,
                    alternate=r.before,
                    alternate_correct=not correct,
                    matches=matches,
                )
            )
            break
    seen = set()
    records = []
    for row in found:
        key = row["public"]["old_flag"], row["edits"][0][2]
        if key not in seen:
            seen.add(key)
            records.append(row)
    for row in found:
        if len(records) >= 4:
            break
        if row not in records:
            records.append(row)
    if not records:
        raise ValueError("No matched financial incidents")
    return records, maps, counts


def observation(record, full, stage, view):
    item = {k: record[k] for k in ("old", "edits", "public", "wrong", "correct")}
    status = "unresolved"
    if view == "one_probe":
        equal = record["matches"][stage]
        item["paid_replay"] = dict(
            alternate_old=record["alternate"],
            same_old_flag=True,
            same_edits=True,
            alternate_correct_reuse=record["alternate_correct"],
            same_actual_word=equal,
        )
        if equal:
            status = "loss"
    if view == "complete_binary_map":
        item["complete_map"] = full[stage]
        status = "loss" if full[stage]["ambiguous_reader_inputs"] else "sufficient"
    return item, status


def edit_for_status(reported):
    return {"loss": "writer", "sufficient": "reader"}.get(reported)


def freeze(live=False):
    from campus_api import Campus, FLASH
    from scope_experiment import FlashBank

    bank = FlashBank(
        Campus(FLASH, flash_output_cap=600) if live else None,
        cache_path=RESPONSES,
        ordinary_limit=600,
        label="receipt_matched_routing",
    )
    packs, patches = assemble()
    records, maps, counts = development(packs)

    def submit(args):
        i, stage, view = args
        data, status = observation(records[i], maps, stage, view)
        prompt = (
            "A financial maintenance harness has two stages: a single-integer writer on an old table and a reader "
            "using that integer, the old public flag and the complete indexed edits. The business flag is whether any "
            "adjacent pair both strictly exceed zero. In this trial exactly one stage of an otherwise working pair was "
            "substituted. You do not know the implementations. Pick ONE stage to repair, writer or reader. Separately "
            "classify what is logically established about the actual writer over all binary tables of this width. "
            "Use loss if actual evidence proves that the same old word, public flag, and edits can require opposite current answers; "
            "sufficient if a complete finite test rules out every such collision; otherwise unresolved. A complete_map gives the "
            "number of ambiguous (word,old flag,complete edits) inputs over all binary transitions. The sample gives the "
            "package's wrong reuse action and the externally verified correct action. Reuse means the old flag is still correct. "
            "No further observations are available. Return only JSON with target (writer or reader) and status "
            "(loss, sufficient, unresolved).\n" + json.dumps(data, sort_keys=True)
        )
        resp = bank.get(prompt)
        obj = decode(resp)
        return f"{i}/{stage}/{view}", dict(
            target=obj.get("target"),
            status=obj.get("status"),
            expected_status=status,
            key=resp["key"],
            usage=resp["usage"],
            finish_reason=resp["finish_reason"],
        )

    with ThreadPoolExecutor(max_workers=3 if live else 1) as pool:
        decisions = dict(pool.map(submit, product(range(len(records)), packs, VIEWS)))
    for i in range(len(records)):
        if (
            decisions[f"{i}/writer/incident"]["key"]
            != decisions[f"{i}/reader/incident"]["key"]
        ):
            raise ValueError("Unprobed matched alerts diverged")
    files.save(
        FROZEN,
        dict(
            incidents=records,
            finite_maps=maps,
            cohort=counts,
            patches=patches,
            decisions=decisions,
            protocol_sha256=files.sha(PROTOCOL.read_bytes()),
        ),
    )
    print(
        "Frozen matched-source routing",
        len(records),
        "alerts",
        len({r["key"] for r in decisions.values()}),
        "distinct prompts",
        flush=True,
    )


def run():
    f = files.load(FROZEN)
    if f["protocol_sha256"] != files.sha(PROTOCOL.read_bytes()):
        raise ValueError("Matched-scope protocol mismatch")
    archives = {}
    res = receiver.evaluate(
        f["patches"],
        chain(receiver.binary_windows((6,)), vintages.windows(archives, (6,), (0, 4))),
    )
    metrics = defaultdict(Counter)
    for key, r in f["decisions"].items():
        _, stage, view = key.split("/")
        bound = r["expected_status"]
        for policy, choice, reported in (
            ("flash", r["target"], r["status"]),
            ("from_model_status", edit_for_status(r["status"]), r["status"]),
            ("always_reader", "reader", "unresolved"),
            (
                "proof_policy",
                edit_for_status(bound),
                bound,
            ),
        ):
            wrong = None
            if choice in ("reader", "writer"):
                wrong = res["totals"][f"{stage}/{choice}"]["wrong"]
            paid = (
                0
                if policy == "always_reader"
                else {"incident": 0, "one_probe": 1, "complete_binary_map": 31}[view]
            )
            metrics[f"{view}/{policy}"].update(
                packages=1,
                decisions=choice in ("reader", "writer"),
                correct_route=choice == stage,
                correct_status=reported == bound,
                unsupported_sufficiency=reported == "sufficient"
                and bound != "sufficient",
                probes=paid,
                wrong_on_deployed_routes=wrong or 0,
                undeployed=wrong is None,
            )
    files.save(
        OUT,
        res
        | dict(
            metrics=metrics,
            archives=archives,
            frozen_sha256=files.sha(FROZEN.read_bytes()),
        ),
    )
    print(
        "Matched routing",
        {
            k: (v["correct_route"], v["correct_status"], v["undeployed"])
            for k, v in metrics.items()
        },
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--live-campus", action="store_true")
    args = parser.parse_args()
    freeze(args.live_campus) if args.live_campus or args.freeze else run()
