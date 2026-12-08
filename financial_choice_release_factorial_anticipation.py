"""Compare pricing a scheduled version confirmation with spending or waiting without it."""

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
from financial_choice_release_factorial_serve import play_plan
from financial_choice_supplier import DIALECTS, provision
from financial_choice_release_factorial_notice import (
    CROSS_FAMILY, EARLY, OUT as NOTICE, acquisition, cross_family_reference, simulate,
)

OUT = ROOT / "financial_choice_release_factorial_transfer_anticipation.json"
PARTS = ROOT / "financial_choice_release_factorial_transfer_anticipation_parts"
CROSS_OUT = ROOT / "financial_choice_release_factorial_transfer_anticipation_cross_family.json"
CROSS_PARTS = ROOT / "financial_choice_release_factorial_transfer_anticipation_cross_family_parts"
AT = 3
ARM = f"notice-{AT}-anticipate"
COMPARATORS = (EARLY, *(f"notice-{AT}-{mode}" for mode in ("stale", "neutral", "wait")))


def check_blindness(rows):
    groups = defaultdict(list)
    for row in rows:
        key = tuple(row[field] for field in ("layout", "scope", "seed", "fee", "reuse"))
        groups[key].append(row)
    for members in groups.values():
        for arm in (ARM, ARM + "-passive"):
            requests = set()
            for row in members:
                first = next(iter(row["receipts"][arm]), None)
                prefix = tuple(tuple(step) for step in row["decisions"][arm][:min(first[0] + 1 if first else AT, AT)])
                if first and first[0] < AT:
                    # The ordinary action in the first purchase round may use its authentic answer.
                    prefix = (*prefix[:-1], prefix[-1][1:])
                    request = tuple(first[:2])
                else:
                    request = None
                requests.add((prefix, request))
            if len(requests) != 1:
                raise ValueError("The projection saw the future note before the first authentic receipt")


def summarize(rows, timing):
    totals = defaultdict(Counter)
    baseline = {row["id"]: row for row in timing}
    for row in rows:
        old = baseline[row["id"]]
        for arm in (ARM, *COMPARATORS):
            observed = row if arm == ARM else old
            result = observed["summary"][arm]
            gain = acquisition(observed, arm)
            for cohort in ("all", f"depth-{row['depth']}"):
                # Count payments before the common comparison round, including for the early-information comparator.
                totals[f"{cohort}/{arm}"].update(tasks=1, audited=result["audited"], pairs=result["audited"] == 2,
                                                pre_release=sum(t < AT for t, _, _ in observed["receipts"][arm]),
                                                acquisition=gain, net=result["net"], positive=gain > 0, negative=gain < 0)
    return totals


def panel(cases, joint, timing, cards, *, layout=None, assemble=False, record=False, cross_family=False):
    if commitment(joint) != timing["joint"] or commitment(cards) != joint["notes"]:
        raise ValueError("The notice timing controls use a different frozen corpus")
    frozen = {row["id"]: row for row in joint["rows"]}
    names = sorted({row["layout"] for row in timing["rows"]})
    if layout is not None:
        if layout not in names:
            raise ValueError("Layout is absent from the frozen notice study")
        names = [layout]
    notice_id = commitment(timing)
    directory = CROSS_PARTS if cross_family else PARTS
    rows = []
    for name in names:
        specs = [row for row in timing["rows"] if row["layout"] == name]
        ids = [row["id"] for row in specs]
        path = directory / f"{name}.json"
        metadata = {"notice": notice_id, "selection": commitment(ids), "arrival": AT}
        if assemble or (record and path.exists()):
            shard = billing.load(path)
        else:
            bank = {}
            shard = {**metadata, "rows": []}
            for row in specs:
                task = frozen[row["id"]]
                report = simulate(cases[name], task, task, cards, bank, interventions=((ARM, AT, "anticipate"),))
                fields = ("id", "layout", "scope", "seed", "fee", "rule", "depth", "reuse")
                shard["rows"].append({**{field: row[field] for field in fields}, **report})
            if record:
                directory.mkdir(exist_ok=True)
            save_or_check(path, shard, record)
        if [row["id"] for row in shard["rows"]] != ids or any(shard.get(key) != value for key, value in metadata.items()):
            raise ValueError("The forecast checkpoint belongs to a different or incomplete task set")
        check_blindness(shard["rows"])
        rows.extend(shard["rows"])
    return {"notice": notice_id, "selection": commitment([row["id"] for row in rows]), "arrival": AT,
            "scopes": len(rows), "summary": summarize(rows, timing["rows"]), "rows": rows}


def native(cases, source, timing, result):
    if commitment(source) != timing["joint"] or commitment(timing) != result["notice"]:
        raise ValueError("The signed witnesses require the original tasks and forecasts")
    neutral = f"notice-{AT}-neutral"
    tasks = {row["id"]: row for row in source["rows"]}
    baseline = {row["id"]: row for row in timing["rows"]}
    public = billing.load(TRANSFER_TASKS)
    published = {row["id"]: row for row in public["tasks"]}

    def delta(row):
        return row["summary"][ARM]["net"] - baseline[row["id"]]["summary"][neutral]["net"]

    positive = max((row for row in result["rows"] if row["depth"] == 2),
                   key=lambda row: (row["summary"][ARM]["audited"] - baseline[row["id"]]["summary"][neutral]["audited"],
                                    delta(row)))
    negative = max((row for row in result["rows"] if row["depth"] is None),
                   key=lambda row: (baseline[row["id"]]["summary"][neutral]["audited"] - row["summary"][ARM]["audited"],
                                    delta(row)))

    def signed(root, dialect):
        for index, row in enumerate((positive, negative)):
            task = tasks[row["id"]]
            case = cases[task["layout"]]
            for label, execution in ((ARM, row), (neutral, baseline[row["id"]])):
                probes = {step: history for step, history, _ in execution["receipts"][label]}
                plan = [(step[0], probes.get(turn, -1)) for turn, step in enumerate(execution["decisions"][label])]
                directory = root / f"{dialect}-{index}-{label}"
                with Wire(directory, f"anticipation-{dialect}-{index}-{label}", dialect,
                          provision(directory), response_timeout=60) as wire:
                    score, events = play_plan(case, task, published[row["id"]], public["interface"], plan,
                                              notice_at=AT, wire=wire)
                receipts = [[e["round"], *e["receipt"][-2:]] for e in events if e["type"] == "receipt"]
                if ({key: score[key] for key in SETTLEMENT_KEYS} != execution["summary"][label]
                        or receipts != execution["receipts"][label]):
                    raise ValueError("A signed replay changed the online planning result")

    with TemporaryDirectory(prefix="release-anticipation-") as scratch, ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(signed, Path(scratch), dialect) for dialect in DIALECTS]
        for job in jobs:
            job.result()
    return {"notice": result["notice"], "selection": result["selection"], "dialects": list(DIALECTS),
            "confirmed": [{"id": row["id"], "delta": delta(row)} for row in (positive, negative)]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--layout")
    modes.add_argument("--assemble", action="store_true")
    modes.add_argument("--native", action="store_true")
    parser.add_argument("--cross-family", action="store_true")
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    cases = transfer_fixtures()
    source = cross_family_reference(cases) if args.cross_family else billing.load(TRANSFER_JOINT)
    timing = billing.load(CROSS_FAMILY if args.cross_family else NOTICE)
    output = CROSS_OUT if args.cross_family else OUT
    if args.native:
        verification = native(cases, source, timing, billing.load(output))
        save_or_check(output.with_name(output.stem + "_native.json"), verification, args.record)
        print(encode(verification))
    else:
        result = panel(cases, source, timing, billing.load(BALANCED_OUT)["cards"], layout=args.layout,
                       assemble=args.assemble, record=args.record, cross_family=args.cross_family)
        if args.assemble:
            save_or_check(output, result, args.record)
        print(encode({"scopes": result["scopes"], "selection": result["selection"],
                      "summary": result["summary"]["all/" + ARM]}))
