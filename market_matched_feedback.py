"""Separate a counterexample's outcome from the numerical intervention printed alongside it."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import json

from notice_scope_evolution import decode
import market_counterfactual as cf
import market_receipt_bench as bench
import market_receipt_data as data
import quantlib_calendar_data as files

PROTOCOL = data.BASE / "matched_feedback_protocol.json"
RESPONSES = data.RESULTS / "market_matched_feedback_responses.jsonl"
FROZEN = data.RESULTS / "market_matched_feedback_policies.json"
OUT = data.RESULTS / "market_matched_feedback_benchmark.json"
SETTINGS = {"hidden": None, "complete": (2, 50), "incomplete": (2, 100)}


def evidence(query, disclosure):
    fields = cf.public_depletion(100, 100)
    receipt = cf.state(fields)
    i = bench.TASKS.index(query)
    base = str(cf.simulate(receipt, cf.BASE)[i])
    a, b = (str(cf.simulate(receipt, p)[i]) for p in ((2, 50), (2, 100)))
    if a != b or (base != a) != (query == "spread"):
        raise ValueError("Outcome changed with the matched setting disclosure")
    third = SETTINGS[disclosure]
    return dict(
        query=query,
        receipt=fields,
        default_setting=list(cf.BASE),
        parent_setting=list(cf.BASE),
        third_setting=list(third) if third else "withheld",
        answers=[base, base, a],
    )


def freeze(live=False):
    from campus_api import Campus, FLASH
    from scope_experiment import FlashBank

    bank = FlashBank(
        Campus(FLASH, flash_output_cap=900) if live else None,
        cache_path=RESPONSES,
        ordinary_limit=900,
        label="market_matched_feedback",
    )
    parents = files.load(cf.FROZEN)["programs"]

    def ask(cell):
        v, query, disclosure = cell
        parent = parents[f"{v}/initial"]["source"]
        if cf.parse(parent) != cf.BASE:
            raise ValueError("Matched design requires the frozen default parent")
        example = evidence(query, disclosure)
        p = (
            cf.BRIEFS[v]
            + " "
            + cf.CONTRACT
            + " Review your earlier proposal "
            + json.dumps(parent, sort_keys=True)
            + ". Here are three hypothetical executions on the same public receipt, not additional source data. Each setting is [gap in cents, shares]; the three answers correspond in order to default, parent and third. Decide a final reusable pair for all four business queries. "
            + json.dumps(example, sort_keys=True, separators=(",", ":"))
        )
        r = bank.get(p)
        return f"{v}/{query}/{disclosure}", dict(
            source=decode(r),
            key=r["key"],
            usage=r["usage"],
            finish_reason=r["finish_reason"],
            example=example,
        )

    with ThreadPoolExecutor(max_workers=3 if live else 1) as pool:
        proposals = dict(
            pool.map(ask, product(range(len(cf.BRIEFS)), ("spread", "flow"), SETTINGS))
        )
    files.save(
        FROZEN,
        dict(
            programs=proposals,
            protocol_sha256=files.sha(PROTOCOL.read_bytes()),
            parent_sha256=files.sha(cf.FROZEN.read_bytes()),
        ),
    )
    print("Frozen disclosure controls", len(proposals), flush=True)


def run():
    f = files.load(FROZEN)
    if f["protocol_sha256"] != files.sha(PROTOCOL.read_bytes()) or f[
        "parent_sha256"
    ] != files.sha(cf.FROZEN.read_bytes()):
        raise ValueError("Changed matched controls")
    base = files.load(cf.OUT)["proposals"]
    known = {tuple(r["pair"]): r["by_group"] for r in base.values() if r["valid"]}
    out = {}
    for key, row in f["programs"].items():
        try:
            pair = cf.parse(row["source"])
        except ValueError as exc:
            out[key] = dict(
                valid=False, universal=False, error=str(exc), pair=None, copied=False
            )
            continue
        out[key] = dict(
            pair=pair,
            valid=True,
            universal=cf.universal(pair),
            copied=pair == SETTINGS[key.split("/")[-1]],
            witness=cf.witness(pair),
        )
    missing = {tuple(r["pair"]) for r in out.values() if r["valid"]} - known.keys()
    if missing:
        extra, _ = cf.evaluate_pairs(sorted(missing))
        known.update(extra)
    for row in out.values():
        if row["valid"]:
            row["by_group"] = known[tuple(row["pair"])]
        else:
            row["by_group"] = {
                k: dict(
                    queries=v["queries"],
                    reads=v["queries"],
                    wrong=0,
                    unsafe_direct=0,
                    unnecessary_reads=v["queries"] - v["necessary"],
                    necessary=v["necessary"],
                    invalid=v["queries"],
                )
                for k, v in known[cf.BASE].items()
            }
    files.save(OUT, dict(results=out, frozen_sha256=files.sha(FROZEN.read_bytes())))
    print(
        "Matched outcome and disclosure",
        {k: r["pair"] for k, r in out.items()},
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--freeze", action="store_true")
    g.add_argument("--live-campus", action="store_true")
    args = p.parse_args()
    freeze(args.live_campus) if args.freeze or args.live_campus else run()
