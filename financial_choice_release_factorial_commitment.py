"""Measure the effect of committing purchases while holding the planning policy fixed."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from financial_choice_client import Wire
from financial_choice_release_factorial_bench import (
    BALANCED_OUT, ROOT, SETTLEMENT_KEYS, TRANSFER_JOINT, TRANSFER_TASKS, billing, commitment, encode, save_or_check,
    transfer_fixtures,
)
from financial_choice_release_factorial_notice import (
    CROSS_FAMILY, EARLY, OUT as NOTICE, cross_family_reference, simulate,
)
from financial_choice_release_factorial_serve import play_plan
from financial_choice_supplier import DIALECTS, provision

OUT = ROOT / "financial_choice_release_factorial_transfer_commitment.json"
CROSS_OUT = ROOT / "financial_choice_release_factorial_transfer_commitment_cross_family.json"
ARMS = (EARLY, "notice-1-wait", "notice-3-wait", "notice-3-neutral", "notice-3-stale", "notice-4-stale")


def split(row, blocked, arm):
    paid, active = row["receipts"][arm], row["decisions"][arm]
    alternative = blocked["decisions"][arm]
    first = paid[0][0] if paid else len(active)
    if not paid and blocked["summary"][arm] != row["summary"][arm]:
        raise ValueError("Blocking payment changed a trajectory that never bought evidence")
    if alternative[:first] != active[:first] or blocked["receipts"][arm]:
        raise ValueError("The two policies took different actions before the first payment")
    base = row["summary"][arm + "-passive"]["net"]
    planned = blocked["summary"][arm]["net"]
    final = row["summary"][arm]["net"]
    return {"option": final - base, "planning": planned - base, "committing": final - planned, "purchased": bool(paid)}


def panel(cases, source, timing, cards, *, output=OUT, arms=ARMS, interventions=None, layout=None,
          assemble=False, record=False):
    if commitment(source) != timing["joint"] or commitment(cards) != source["notes"]:
        raise ValueError("The blocked-purchase replay requires the original timings and note extractions")
    indexed = {row["id"]: row for row in source["rows"]}
    names = sorted({row["layout"] for row in timing["rows"]})
    if layout:
        if layout not in names:
            raise ValueError("Layout is absent from the input timing panel")
        names = [layout]
    directory = output.with_name(output.stem + "_parts")
    rows, totals = [], defaultdict(Counter)
    notice_id = commitment(timing)
    for name in names:
        expected = [row for row in timing["rows"] if row["layout"] == name]
        ids = [row["id"] for row in expected]
        metadata = {"notice": notice_id, "selection": commitment(ids), "arms": list(arms)}
        path = directory / f"{name}.json"
        if assemble or (record and path.exists()):
            shard = billing.load(path)
        else:
            bank = {}
            shard = {**metadata, "rows": []}
            for row in expected:
                task = indexed[row["id"]]
                blocked = simulate(cases[name], task, task, cards, bank, selected=arms, interventions=interventions,
                                   block_purchases=True)
                shard["rows"].append({"id": row["id"], "blocked": blocked})
            if record:
                directory.mkdir(exist_ok=True)
            save_or_check(path, shard, record)
        if [row["id"] for row in shard["rows"]] != ids or any(shard.get(key) != item for key, item in metadata.items()):
            raise ValueError("The blocked-purchase checkpoint belongs to a different or incomplete study")
        for row, shard_row in zip(expected, shard["rows"], strict=True):
            measured = {arm: split(row, shard_row["blocked"], arm) for arm in arms}
            rows.append({"id": row["id"], "layout": name, "depth": row["depth"], "effects": measured})
            for arm, result in measured.items():
                for cohort in ("all", f"depth-{row['depth']}"):
                    totals[f"{cohort}/{arm}"].update(result)
                    if not result["purchased"]:
                        totals[f"{cohort}/{arm}"].update(planning_without_purchase=result["planning"],
                                                         changed_without_purchase=result["planning"] != 0)
    return {"notice": notice_id, "scopes": len(rows), "selection": commitment([r["id"] for r in rows]),
            "summary": totals, "rows": rows}


def add_forecast(timing, forecast):
    if forecast["notice"] != commitment(timing):
        raise ValueError("The anticipatory run used a different source timing report")
    predicted = {row["id"]: row for row in forecast["rows"]}
    fields = ("summary", "receipts", "decisions")
    rows = [{**row, **{key: row[key] | predicted[row["id"]][key] for key in fields}} for row in timing["rows"]]
    return {**timing, "rows": rows}


def native(cases, source, timing, result):
    if commitment(source) != timing["joint"] or commitment(timing) != result["notice"]:
        raise ValueError("The signed commitment witness requires the matching timing study")
    examples = [(abs(effect["planning"]), row["id"], arm) for row in result["rows"]
                for arm, effect in row["effects"].items() if not effect["purchased"]]
    gain, task_id, arm = max(examples)
    if not gain:
        raise ValueError("The selected panel has no nonzero planning-only witness")
    observed = next(row for row in timing["rows"] if row["id"] == task_id)
    task = next(row for row in source["rows"] if row["id"] == task_id)
    public = billing.load(TRANSFER_TASKS)
    published = next(row for row in public["tasks"] if row["id"] == task_id)
    case = cases[task["layout"]]
    at = int(arm.split("-")[1])

    def signed(root, dialect):
        for index, name in enumerate((arm, arm + "-passive")):
            plan = [(decision[0], -1) for decision in observed["decisions"][name]]
            directory = root / f"{dialect}-{index}"
            with Wire(directory, f"commitment-{dialect}-{index}", dialect,
                      provision(directory), response_timeout=60) as wire:
                score, events = play_plan(case, task, published, public["interface"], plan, notice_at=at, wire=wire)
            if ({metric: score[metric] for metric in SETTLEMENT_KEYS} != observed["summary"][name]
                    or any(event["type"] == "receipt" for event in events)):
                raise ValueError("A non-purchasing witness diverged from its signed public execution")

    with TemporaryDirectory(prefix="release-commitment-") as scratch, ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(signed, Path(scratch), dialect) for dialect in DIALECTS]
        for job in jobs:
            job.result()
    return {"notice": result["notice"], "task": task_id, "arm": arm, "dialects": list(DIALECTS),
            "net": observed["summary"][arm]["net"], "passive_net": observed["summary"][arm + "-passive"]["net"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--layout")
    modes.add_argument("--assemble", action="store_true")
    modes.add_argument("--native", action="store_true")
    parser.add_argument("--cross-family", action="store_true")
    parser.add_argument("--anticipation", action="store_true")
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    cases = transfer_fixtures()
    source = cross_family_reference(cases) if args.cross_family else billing.load(TRANSFER_JOINT)
    timing = billing.load(CROSS_FAMILY if args.cross_family else NOTICE)
    output = CROSS_OUT if args.cross_family else OUT
    arms, interventions = ARMS, None
    if args.anticipation:
        from financial_choice_release_factorial_anticipation import ARM, AT, CROSS_OUT as FORECAST_CROSS, OUT as FORECAST

        timing = add_forecast(timing, billing.load(FORECAST_CROSS if args.cross_family else FORECAST))
        output = output.with_name(output.stem + "_anticipation.json")
        arms, interventions = (ARM,), ((ARM, AT, "anticipate"),)
    if args.native:
        verification = native(cases, source, timing, billing.load(output))
        save_or_check(output.with_name(output.stem + "_native.json"), verification, args.record)
        print(encode(verification))
    else:
        result = panel(cases, source, timing, billing.load(BALANCED_OUT)["cards"], output=output, arms=arms,
                       interventions=interventions, layout=args.layout, assemble=args.assemble, record=args.record)
        if args.assemble:
            save_or_check(output, result, args.record)
        print(encode({"scopes": result["scopes"], "selection": result["selection"]}))
