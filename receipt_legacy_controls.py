"""Separate the migration filter contract from the information in each financial release."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import chain, product
import json

from notice_scope_evolution import decode
import quantlib_calendar_data as files
import receipt_legacy_data as data
import receipt_legacy_migration as legacy
import receipt_order_graph as graph

PROTOCOL = legacy.PROTOCOL.parent / "legacy_controls_protocol.json"
RESPONSES = legacy.RESPONSES.parent / "receipt_legacy_controls_responses.jsonl"
FROZEN = legacy.FROZEN.parent / "receipt_legacy_controls_policies.json"
OUT = legacy.OUT.parent / "receipt_legacy_controls_benchmark.json"
CONVENTIONS = {
    "boolean": "The return type of BOTH seed and keep is a strict Boolean: return integer 1 to accept and 0 to reject, including when h is zero. NULL is invalid. Advance returns the next mask.",
    "mask_or_null": "BOTH seed and keep are selection expressions: return the original candidate integer :h when accepted (including zero) and SQL NULL when rejected. Return neither a remapped mask nor a Boolean indicator. Advance returns the next mask.",
}


def freeze(live=False):
    from campus_api import Campus, FLASH
    from scope_experiment import FlashBank

    bank = FlashBank(
        Campus(FLASH, flash_output_cap=1200) if live else None,
        cache_path=RESPONSES,
        ordinary_limit=1200,
        label="receipt_legacy_controls",
    )
    base = files.load(legacy.FROZEN)["programs"]
    archived = {
        r["key"]: r["prompt"]
        for line in legacy.RESPONSES.read_text().splitlines()
        if (r := json.loads(line))
    }

    def ask(cell):
        i, contract = cell
        parent = base[i]["initial"]
        response = bank.get(archived[parent["key"]] + "\n" + CONVENTIONS[contract])
        obj = decode(response)
        return f"{i}/{contract}", dict(
            source={k: obj.get(k) for k in legacy.PARAMETERS},
            key=response["key"],
            parent=parent["key"],
            finish_reason=response["finish_reason"],
            usage=response["usage"],
        )

    with ThreadPoolExecutor(max_workers=3 if live else 1) as pool:
        rows = dict(pool.map(ask, product(base, CONVENTIONS)))
    files.save(
        FROZEN, dict(programs=rows, protocol_sha256=files.sha(PROTOCOL.read_bytes()))
    )
    print("Frozen explicit migration contracts", len(rows), flush=True)


def cheap(ep, rule, view):
    n = len(ep.rows[0])
    initial = ep.mask(ep.rows[0])
    count = initial.bit_count()
    last = graph.flag(initial)
    out = []
    for t, (touched, old, new, actual) in enumerate(ep.changes(), 1):
        crossings = old ^ new
        if view == "crossings_only":
            touched = crossings
            old &= touched
            new &= touched
        count += new.bit_count() - old.bit_count()
        curr = None
        if rule == "hold_seed" or not crossings:
            curr = last
        elif rule == "count_and_neighbors":
            if count < 2 or not graph.flag(((1 << n) - 1) & ~(touched & ~new)):
                curr = False
            elif count > (n + 1) // 2 or graph.flag(new):
                curr = True
        truth = graph.flag(actual)
        last = truth if curr is None else curr
        out.append(
            dict(
                t=t,
                prediction=curr,
                truth=truth,
                lookup=curr is None,
                invalid=False,
                exact_word=False,
            )
        )
    return out


def metrics(steps):
    return dict(
        queries=len(steps),
        correct_direct=sum(
            s["prediction"] is not None and s["prediction"] == s["truth"] for s in steps
        ),
        wrong=sum(
            s["prediction"] is not None and s["prediction"] != s["truth"] for s in steps
        ),
        lookups=sum(s["lookup"] for s in steps),
        abstain=sum(s["prediction"] is None for s in steps),
        invalid=sum(s["invalid"] for s in steps),
        word_at_end=steps[-1]["exact_word"],
    )


def run():
    baseline = files.load(legacy.FROZEN)["programs"]
    new = files.load(FROZEN)
    if new["protocol_sha256"] != files.sha(PROTOCOL.read_bytes()):
        raise ValueError("Legacy controls protocol mismatch")
    methods = {}
    rules = {}
    for i, contract, kind in product(baseline, CONVENTIONS, ("old_prompt", "explicit")):
        item = (
            baseline[i]["initial"]
            if kind == "old_prompt"
            else new["programs"][f"{i}/{contract}"]
        )
        key = contract, json.dumps(item["source"], sort_keys=True)
        if key not in rules:
            rules[key] = legacy.ModelRules(item["source"], contract)
        methods[f"{i}/{contract}/{kind}"] = key
    controls = defaultdict(lambda: defaultdict(Counter))
    models = defaultdict(lambda: defaultdict(Counter))
    try:
        for ep in chain(data.binary(5), data.history({})):
            for view in ("all_numeric_edits", "crossings_only"):
                for name in (
                    "hold_seed",
                    "on_crossing",
                    "count_and_neighbors",
                    "persistent",
                    "reset_each_time",
                    "no_flag_feedback",
                ):
                    seq = (
                        cheap(ep, name, view)
                        if name in ("hold_seed", "on_crossing", "count_and_neighbors")
                        else legacy.simulate(ep, name, view=view)
                    )
                    controls[ep.group][f"{view}/{name}"].update(metrics(seq))
            scored = {
                k: metrics(legacy.simulate(ep, "model", v)) for k, v in rules.items()
            }
            for label, k in methods.items():
                models[ep.group][label].update(scored[k])
    finally:
        for r in rules.values():
            r.close()
    files.save(
        OUT,
        dict(
            observation_controls=controls,
            model_contracts=models,
            protocol_sha256=files.sha(PROTOCOL.read_bytes()),
            frozen_sha256=files.sha(FROZEN.read_bytes()),
        ),
    )
    for group, methods in controls.items():
        print(
            group,
            {k: (v["wrong"], v["lookups"], v["abstain"]) for k, v in methods.items()},
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--live-campus", action="store_true")
    args = parser.parse_args()
    freeze(args.live_campus) if args.live_campus or args.freeze else run()
