"""Plan receipt capacity as a state transition, and compare a cap applied only at execution."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from financial_choice_client import Wire
from financial_choice_release_factorial_bench import (
    BALANCED_OUT, LIMIT, ROOT, SETTLEMENT_KEYS, TRANSFER_TASKS, WINDOW, billing, commitment, encode, save_or_check,
    transfer_fixtures,
)
from financial_choice_release_factorial_notice import simulate
from financial_choice_release_factorial_notice_transfer import ARM as ANTICIPATE, AT, OUT as MATRIX, WAIT, domain
from financial_choice_release_factorial_release_gate import EVAL_SEED, OUT as GATE
from financial_choice_release_factorial_serve import play_plan
from financial_choice_supplier import DIALECTS, provision

OUT = ROOT / "financial_choice_release_factorial_transfer_bridge_capacity.json"
PARTS = ROOT / "financial_choice_release_factorial_transfer_bridge_capacity_parts"
NATIVE = ROOT / "financial_choice_release_factorial_transfer_bridge_capacity_native.json"
CONTRAST = ROOT / "financial_choice_release_factorial_transfer_bridge_capacity_contrast.json"
PLANNED = "one-planned"
CAPPED = "one-cap"
BLOCKED = "one-blocked"
DECLARED = "anticipate-wait"
POLICIES = (PLANNED, CAPPED, BLOCKED, DECLARED)


def study_arms(arrival):
    return POLICIES if arrival == AT else (*POLICIES, ANTICIPATE, WAIT)


def named_at_close(row, arrival):
    if arrival == AT:
        return row
    aliases = {ANTICIPATE: f"notice-{arrival}-anticipate", WAIT: f"notice-{arrival}-wait"}
    aliases.update({f"{arm}-passive": f"{label}-passive" for arm, label in tuple(aliases.items())})
    return {**row, **{key: {aliases.get(arm, arm): value for arm, value in row[key].items()}
                      for key in ("summary", "receipts", "decisions")}}


def evaluate(case, task, cards, bank, *, wire=None, arms=None, arrival=AT):
    arms = study_arms(arrival) if arms is None else arms
    alternate = {ANTICIPATE: "anticipate", WAIT: "wait"}
    observed = simulate(case, task, task, cards, bank, wire=wire,
                        interventions=tuple((arm, arrival, alternate.get(arm, arm)) for arm in arms))
    if arrival > WINDOW[-1] and (observed["receipts"].get(WAIT) or observed["summary"].get(WAIT, {}).get("audited")):
        raise ValueError("The sale window stayed open after its last round")
    for arm in arms:
        receipts = observed["receipts"][arm]
        early = sum(step < arrival for step, *_ in receipts)
        early_limit = {BLOCKED: 0, DECLARED: 0, WAIT: 0, ANTICIPATE: LIMIT}.get(arm, 1)
        if early > early_limit:
            raise ValueError("The early receipt limit was exceeded")
    if PLANNED in arms and BLOCKED in arms:
        receipts = observed["receipts"][PLANNED]
        first = next((step for step, *_ in receipts if step < arrival), len(task["response_calendar"]))
        if (observed["decisions"][PLANNED][:first] != observed["decisions"][BLOCKED][:first]
                or (first == len(task["response_calendar"]) and
                    any(observed[key][PLANNED] != observed[key][BLOCKED] for key in ("summary", "receipts")))):
            raise ValueError("Interception changed the planner before the first early receipt")
    return observed


def summarize(rows, tasks, opening, arrival=AT):
    totals = defaultdict(Counter)
    for row in rows:
        task = tasks[row["id"]]
        wait = WAIT if arrival == AT else f"notice-{arrival}-wait"
        baseline = (task if arrival == AT else row)["summary"][wait]["net"]
        arm_data = {arm: (row["summary"][arm]["net"], row["receipts"][arm])
                    for arm in row["summary"] if not arm.endswith("-passive")}
        if arrival == AT:
            for arm, original in ((WAIT, WAIT), (ANTICIPATE, ANTICIPATE), ("opening-gate", opening[task["id"]])):
                arm_data[arm] = (task["summary"][original]["net"], task["receipts"][original])
        for arm, (net, receipts) in arm_data.items():
            before = sum(t < arrival for t, *_ in receipts)
            for group in ("all", f"fee-{task['fee']}", domain(task), f"depth-{task['depth']}"):
                totals[f"{group}/{arm}"].update(tasks=1, net=net, gain=net-baseline, paid=len(receipts), early=before,
                                                pairs=len(receipts) == LIMIT, across_release=0 < before < len(receipts),
                                                harmed=net < baseline, helped=net > baseline)
        terms = {arm: arm_data[arm][0] for arm in POLICIES}
        totals["decomposition"].update(execution=terms[PLANNED] - terms[BLOCKED],
                                       early_planning=terms[BLOCKED] - terms[DECLARED],
                                       notice_planning=terms[DECLARED] - baseline)
    return totals


def panel(cases, matrix, gate, cards, *, layout=None, assemble=False, record=False, arrival=AT, parts=PARTS):
    source = commitment(matrix)
    if matrix["notes"] != commitment(cards) or gate["matrix"] != source:
        raise ValueError("The capacity comparison needs the original notes and opening results")
    tasks = {row["id"]: row for row in matrix["rows"] if row["seed"] == EVAL_SEED}
    opening = {row["id"]: row["routes"]["mean"] for row in gate["rows"]}
    names = [layout] if layout else sorted(cases)
    rows = []
    for name in names:
        selected = [task for task in tasks.values() if task["layout"] == name]
        if not selected:
            raise ValueError("Layout is absent from the held-out release matrix")
        ids = [task["id"] for task in selected]
        metadata = {"matrix": source, "selection": commitment(ids)}
        if arrival != AT:
            metadata["arrival"] = arrival
        path = parts / f"{name}.json"
        if assemble or (record and path.exists()):
            shard = billing.load(path)
        else:
            bank = {}
            observed = [{"id": task["id"], **evaluate(cases[name], task, cards, bank, arrival=arrival)} for task in selected]
            shard = {**metadata, "rows": observed}
            if record:
                parts.mkdir(exist_ok=True)
            save_or_check(path, shard, record)
        if [row["id"] for row in shard["rows"]] != ids or any(shard.get(k) != v for k, v in metadata.items()):
            raise ValueError("The capacity checkpoint belongs to another cohort")
        rows.extend(named_at_close(row, arrival) for row in shard["rows"])
    result = {"matrix": source, "tasks": len(rows), "summary": summarize(rows, tasks, opening, arrival), "rows": rows}
    if arrival != AT:
        result["arrival"] = arrival
    return result


def capacity_contrast(matrix, on_sale, after_sale):
    source = commitment(matrix)
    if source != on_sale["matrix"] or source != after_sale["matrix"] or after_sale["arrival"] != len(WINDOW):
        raise ValueError("The timing contrast requires the same tasks and a release after sales")
    tasks = {row["id"]: row for row in matrix["rows"]}
    stats = defaultdict(Counter)
    for prior, late in zip(on_sale["rows"], after_sale["rows"], strict=True):
        task = tasks[prior["id"]]
        if task["id"] != late["id"]:
            raise ValueError("The two schedules have different evaluation tasks")
        for arrival, row in ((AT, prior), (len(WINDOW), late)):
            planned, capped = (row["summary"][arm] for arm in (PLANNED, CAPPED))
            gain = planned["net"] - capped["net"]
            savings = capped["audit_fees"] - planned["audit_fees"]
            for strata in ("all", task["layout"], domain(task), f"fee-{task['fee']}", f"depth-{task['depth']}"):
                stats[f"arrival-{arrival}/{strata}"].update(
                    tasks=1, gain=gain, fees_saved=savings, other_settlement=gain - savings,
                    fewer_receipts=capped["audited"] - planned["audited"], helped=gain > 0, harmed=gain < 0,
                    matched=all(row[key][PLANNED] == row[key][CAPPED] for key in ("summary", "decisions", "receipts")),
                )
    return {"matrix": source, "on_sale": commitment(on_sale), "after_sale": commitment(after_sale), "summary": stats}


def native(cases, matrix, cards, report, *, fee_witness=False):
    if report["matrix"] != commitment(matrix):
        raise ValueError("The signed capacity replay requires the original tasks")
    arrival = report.get("arrival", AT)
    tasks = {row["id"]: row for row in matrix["rows"]}
    public = billing.load(TRANSFER_TASKS)
    public_tasks = {row["id"]: row for row in public["tasks"]}
    candidates = [row for row in report["rows"] if row["receipts"][PLANNED] or row["receipts"][CAPPED]]
    if not candidates:
        candidates = report["rows"]
    different = any(row["summary"][PLANNED]["net"] != row["summary"][CAPPED]["net"] for row in candidates)
    control = CAPPED if different else BLOCKED
    def delta(row):
        return row["summary"][PLANNED]["net"] - row["summary"][control]["net"]

    selected = [max(candidates, key=delta), min(candidates, key=delta)]
    if fee_witness:
        skipped = [row for row in candidates if not row["receipts"][PLANNED] and row["receipts"][CAPPED]]
        if not skipped:
            raise ValueError("There were no avoided payments in the selected release schedule")
        selected = [max(skipped, key=lambda row: row["summary"][CAPPED]["audit_fees"])]
    if selected[0] == selected[-1]:
        selected = selected[:1]

    def run(root, dialect):
        output = {}
        for i, expected in enumerate(selected):
            uid = expected["id"]
            task = tasks[uid]
            case = cases[task["layout"]]
            directory = root / f"{dialect}-{i}"
            with Wire(directory, f"capacity-{dialect}-{i}", dialect, provision(directory), response_timeout=60) as wire:
                observed = evaluate(case, task, cards, {}, wire=wire, arms=(PLANNED, CAPPED), arrival=arrival)
            for key in ("summary", "receipts", "decisions"):
                if any(row != expected[key][arm] for arm, row in observed[key].items()):
                    raise ValueError("The signed capacity trajectory did not reproduce its frozen controls")
            probes = {step: history for step, history, _ in observed["receipts"][PLANNED]}
            plan = [(step[0], probes.get(t, -1)) for t, step in enumerate(observed["decisions"][PLANNED])]
            directory = root / f"{dialect}-public-{i}"
            with Wire(directory, f"capacity-public-{dialect}-{i}", dialect,
                      provision(directory), response_timeout=60) as wire:
                score, events = play_plan(case, task, public_tasks[uid], public["interface"], plan, notice_at=arrival, wire=wire)
            received = [[e["round"], *e["receipt"][-2:]] for e in events if e["type"] == "receipt"]
            if ({key: score[key] for key in SETTLEMENT_KEYS} != observed["summary"][PLANNED]
                    or received != observed["receipts"][PLANNED]):
                raise ValueError("The public capacity replay disagreed with its signed bill")
            output[uid] = {arm: {"net": observed["summary"][arm]["net"], "receipts": observed["receipts"][arm]}
                           for arm in (PLANNED, CAPPED)}
        return output

    with TemporaryDirectory(prefix="financial-bridge-capacity-") as scratch, ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(run, Path(scratch), dialect) for dialect in DIALECTS]
        verified = [job.result() for job in jobs]
    if verified[0] != verified[1]:
        raise ValueError("The signed dialects disagreed on the capacity policy")
    return {"matrix": report["matrix"], "arrival": arrival, "dialects": list(DIALECTS), "confirmed": verified[0]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--layout")
    modes.add_argument("--assemble", action="store_true")
    modes.add_argument("--native", action="store_true")
    modes.add_argument("--native-fee-witness", action="store_true")
    modes.add_argument("--contrast", action="store_true")
    parser.add_argument("--at-close", action="store_true")
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    cases, matrix, cards = transfer_fixtures(), billing.load(MATRIX), billing.load(BALANCED_OUT)["cards"]
    result_path, native_path, parts = OUT, NATIVE, PARTS
    arrival = len(WINDOW) if args.at_close else AT
    if args.at_close:
        result_path = OUT.with_name(OUT.stem + "_at_close.json")
        native_path = NATIVE.with_name(NATIVE.stem + "_at_close.json")
        parts = PARTS.with_name(PARTS.name + "_at_close")
    if args.contrast:
        result = capacity_contrast(matrix, billing.load(OUT), billing.load(OUT.with_name(OUT.stem + "_at_close.json")))
        save_or_check(CONTRAST, result, args.record)
        print(encode({k: v for k, v in result["summary"].items() if k.endswith("/all")}))
    elif args.native or args.native_fee_witness:
        result = native(cases, matrix, cards, billing.load(result_path), fee_witness=args.native_fee_witness)
        if args.native_fee_witness:
            native_path = native_path.with_name(native_path.stem + "_saved_fee.json")
        save_or_check(native_path, result, args.record)
        print(encode(result["confirmed"]))
    else:
        result = panel(cases, matrix, billing.load(GATE), cards, layout=args.layout, assemble=args.assemble,
                       record=args.record, arrival=arrival, parts=parts)
        if args.assemble:
            save_or_check(result_path, result, args.record)
        print(encode({k: value for k, value in result["summary"].items() if k.startswith("all/") or k == "decomposition"}))
