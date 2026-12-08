"""Ask the financial maintenance agent to revise a working count memory for an ordered query."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations, product, zip_longest
import json

from notice_scope_evolution import decode
import quantlib_calendar_data as files
import receipt_breadth_data as breadth
import receipt_interface_repair as old
import receipt_order_graph as graph
import receipt_stream_model as runtime
import receipt_writer_agent as writer

PROTOCOL = old.PROTOCOL.parent / "order_protocol.json"
FROZEN = old.FROZEN.parent / "receipt_order_policies.json"
RESPONSES = old.FROZEN.parent / "receipt_order_responses.jsonl"
BITSET = {
    "row_expr": "((:x > :threshold) << :id)",
    "flag_expr": "((:s & (:s >> 1)) != 0)",
}
SURFACES = ("symmetric", "indexed", "choose")
EVIDENCE = ("single", "twin")


class Ordered(breadth.Breadth):
    def truth(self, rows):
        return any(
            a > self.threshold and b > self.threshold for a, b in zip(rows, rows[1:])
        )


def blocks(previous, n=4):
    groups = defaultdict(list)
    for x, y in combinations(range(1 << n), 2):
        if x.bit_count() != y.bit_count() or graph.flag(x) != graph.flag(y):
            continue
        for i in range(n):
            m = 1 << i
            if ((x ^ y) & m) == 0 and graph.flag(x ^ m) != graph.flag(y ^ m):
                groups[(bool(x & m), graph.flag(x))].append((x, y, i))
    records = []
    for mixed in zip_longest(*(groups[k] for k in sorted(groups))):
        for values in mixed:
            if values is None:
                continue
            x, y, i = values
            if any(item["pair"] == [x, y] for item in records):
                continue
            threshold = (-5, 0, 3, 11)[len(records)]

            def table(a):
                return tuple(threshold + (3 if b else -2) for b in graph.bits(a, n))

            pair = []
            for a in (x, y):
                before, after = table(a), table(a ^ (1 << i))
                case = Ordered(
                    "dev",
                    "adjacent",
                    before,
                    after,
                    (1,) * n,
                    threshold=threshold,
                    count=2,
                )
                env = writer.Runner(runtime.window(case))
                try:
                    word, _, err = runtime.execute(env, previous, case.public())
                finally:
                    env.close()
                if err:
                    raise ValueError(err)
                pair.append(
                    dict(
                        old=before,
                        word=word[0],
                        old_flag=int(case.truth(before)),
                        edits=case.edits,
                        correct_reuse=int(case.truth(before) == case.truth(after)),
                    )
                )
            anchor, twin = pair
            if not (
                anchor["word"] == twin["word"]
                and sorted(anchor["old"]) == sorted(twin["old"])
                and anchor["old_flag"] == twin["old_flag"]
                and anchor["edits"] == twin["edits"]
                and anchor["correct_reuse"] != twin["correct_reuse"]
            ):
                raise ValueError("Invalid permutation certificate")
            records.append(dict(pair=[x, y], threshold=threshold, histories=pair))
            if len(records) == 4:
                return records
    raise ValueError("Could not construct four ordered development examples")


def prompt(block, previous, surface, evidence):
    text = (
        "A financial agent must cache whether the series has ANY TWO CONSECUTIVE periods both STRICTLY greater than "
        ":threshold. Periods are indexed from 0 (oldest) to :n-1. At most twelve periods; types are signed SQLite "
        "integers. The old public flag was correct. A later release gives only the previous one integer and ALL "
        "indexed edits (position, old measurement, new measurement), possibly empty. Avoid wrong assertions and "
        "then avoid rereads. A previously working memory for a different rule, at least two periods above threshold, "
        "used these expressions: "
        + json.dumps(previous, sort_keys=True)
        + ". Your task has changed to adjacency.\n"
        "The runtime implements one integer as sum over old periods of a scalar expression row_expr, updates it by "
        "the sum of row_expr(new) - row_expr(old) at each edited position, then compares flag_expr on the updated "
        "accumulator to the old flag. Output NULL in flag_expr to reread when needed. row_expr sees :x and :threshold; "
        "in indexed mode it can ALSO use the period's :id. flag_expr sees :s (updated integer), :n, :threshold, and "
        ":k fixed at 2. It must return current flag 0, 1, or NULL. SQLite arithmetic, CASE, comparisons and bitwise "
        "operators including &, |, << and >> are available. One JSON object with keys mode, row_expr, flag_expr. "
        "Both expressions are scalars without queries or tables.\n"
    )
    text += (
        "Select symmetric or indexed mode yourself."
        if surface == "choose"
        else "Use " + surface + " mode."
    )
    seen = block["histories"][: 1 if evidence == "single" else 2]
    return (
        text
        + "\nExecuted previous writer on development data; thresholds and verified reuse labels: "
        + json.dumps({"threshold": block["threshold"], "examples": seen})
    )


def freeze(live=False):
    from scope_experiment import FlashBank
    from campus_api import Campus, FLASH

    bank = FlashBank(
        Campus(FLASH, flash_output_cap=1500) if live else None,
        cache_path=RESPONSES,
        ordinary_limit=1500,
        label="receipt_order_induction",
    )
    previous = files.load(old.FROZEN)["repairs"]["0/compiled/same_edits"]["source"]
    records = blocks(old.compile_pair(previous))

    def fit(args):
        i, surface, evidence = args
        response = bank.get(prompt(records[i], previous, surface, evidence))
        obj = decode(response)
        mode = obj.get("mode")
        error = None
        try:
            if mode not in ("symmetric", "indexed") or (
                surface != "choose" and surface != mode
            ):
                raise ValueError("Missing or unavailable mode")
            program = old.compile_pair(obj, with_index=mode == "indexed", bitwise=True)
        except ValueError as exc:
            error = str(exc)
            program = {"write_sql": None, "read_sql": None}
        return f"{i}/{surface}/{evidence}", dict(
            source=obj,
            program=program,
            error=error,
            finish_reason=response["finish_reason"],
            usage=response["usage"],
            key=response["key"],
        )

    with ThreadPoolExecutor(max_workers=3 if live else 1) as pool:
        candidates = dict(pool.map(fit, product(range(4), SURFACES, EVIDENCE)))
    files.save(
        FROZEN,
        dict(
            repairs=candidates,
            blocks=records,
            protocol_sha256=files.sha(PROTOCOL.read_bytes()),
            prior_sha256=files.sha(old.FROZEN.read_bytes()),
        ),
    )
    print("Frozen ordered repair programs", len(candidates), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live-campus", action="store_true")
    freeze(parser.parse_args().live_campus)
