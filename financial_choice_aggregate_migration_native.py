"""Exercise signed aggregate advances and reuse against both deployed references."""

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from financial_choice_access_native import variants
from financial_choice_menu_migration_native import check_path, paired_reads
from financial_choice_menu_recompile_native import OUT as LATEST
from financial_choice_overlap_experiment import widened_filing_panel
from financial_choice_retry import RETRY_MENU_ADVANCE, RETRY_MENU_IDENTITY, RETRY_MENU_RECOVER, RETRY_TERMINAL_PLAN
from financial_choice_retry_experiment import dialect_replay
from financial_choice_rpc_experiment import ROOT
from financial_choice_supplier import DIALECTS
from sqlite_financial_contract_transfer import billing

OUT = ROOT / "financial_choice_aggregate_migration_native.json"
TRACES = OUT.with_name("financial_choice_aggregate_migration_native_traces.json")
MODES = (RETRY_MENU_IDENTITY, RETRY_MENU_ADVANCE)


def ordinary_purchases(step):
    advance = step.get("aggregate_advance")
    orders = [row for row in step["purchases"]
              if (not advance or row[0] != advance[0]) and row[-1] not in ("tail", "tail_permit")]
    for seq, name, lease, fee, reads, status, _ in step.get("aggregate_reused", ()):
        orders.insert(seq, [name, "aggregate", lease, fee, reads, status])
    return orders


def audit_advance(episode, run):
    earlier, final = run["chain"][:-1], run["chain"][-1]
    if any(step.get("aggregate_advance") for step in earlier):
        raise ValueError("An advance consumed a future signed installment")
    advance = final.get("aggregate_advance")
    if not advance:
        if final.get("aggregate_reused"):
            raise ValueError("An unpaid bundle supplied aggregate evidence")
        return
    name, fee, ordinary, premium, cash, ord_res, prem_res, cash_res, covered = advance
    phase = episode.phases[-1]
    catalog = {product: (set(roles), tariff) for product, _, roles, tariff in phase.catalog}
    roles, tariff = catalog[name]
    if final["attempt"] != phase.name or final["reference_menu"][1] != "compatible" or tariff != fee:
        raise ValueError("An advance exceeded the authority's compatible signed menu")
    base = [entry for entry in final["verification_debits"] if entry[1] == "base"]
    known = {r for r, _, _ in base}
    base_spent = sum(charge for _, _, charge in base)
    earlier_buy = sum(order[3] for step in earlier for order in step["purchases"])
    earlier_read = sum(read[2] for step in earlier for read in step["verification_debits"])
    expected = (phase.ordinary - base_spent, episode.premium - earlier_buy,
                episode.ceiling - earlier_buy - earlier_read - base_spent)
    if (ordinary, premium, cash) != expected or any(fee + bound > room or bound < 0
            for bound, room in zip((ord_res, prem_res, cash_res), expected, strict=True)):
        raise ValueError("The advance exceeded ordinary, premium or cash room")
    first = final["purchases"][0]
    if first[:2] != [name, "aggregate"] or first[3:5] != [fee, len(roles - known)]:
        raise ValueError("The advance did not match the first physical purchase and its observed scope")
    for _, target, epoch, cost, reads, _, source in final["aggregate_reused"]:
        target_scope, target_cost = catalog[target]
        if (source != name or target not in covered or epoch != first[2] or target_cost != cost
                or not target_scope - known <= roles - known or reads != len(target_scope - known)):
            raise ValueError("Aggregate reuse lacked a paid scope at the same signed epoch")


def retain(reference, run):
    if reference["correct"] and not run["correct"]:
        raise ValueError("An advance broke the incumbent settlement")
    if len(reference["chain"]) != len(run["chain"]):
        raise ValueError("An advance altered the signed retry order")
    for before, after in zip(reference["chain"], run["chain"], strict=True):
        if paired_reads(before, ("base",)) != paired_reads(after, ("base",)):
            raise ValueError("An advance changed the incumbent base observations")
        if after.get("aggregate_preempted"):
            if not after["posted_action"] or not after["aggregate_advance"]:
                raise ValueError("An advance stopped without its verified signed effect")
            continue
        for kind in ("supplement", "explore"):
            if paired_reads(before, (kind,)) != paired_reads(after, (kind,)):
                raise ValueError("An advance silently changed an incumbent supplemental decision")
        if ordinary_purchases(after) != before["purchases"]:
            raise ValueError("The paid and reused orders no longer replay the incumbent")
        if before["reference_purchases"] != after["reference_purchases"]:
            raise ValueError("An advance changed the incumbent reference projection")


def run():
    episodes = {case.name: case for root in widened_filing_panel() for case in variants(root)
                if case.name.endswith("--expanded-discounted")}
    old = billing.load(OUT.with_name("financial_choice_access_native_terminal_traces.json"))
    baseline = {row["episode"]: row["modes"][RETRY_TERMINAL_PLAN] for row in old}
    latest = {row["episode"]: row["modes"][RETRY_MENU_RECOVER] for row in billing.load(LATEST)["traces"]}
    with TemporaryDirectory(prefix="signed-bundle-advance-") as scratch, ThreadPoolExecutor(max_workers=2) as agents:
        tasks = [agents.submit(dialect_replay, Path(scratch) / dialect, dialect,
                               [case for case in episodes.values() if case.bundle.dialect == dialect], MODES)
                 for dialect in DIALECTS]
        rows = [row for task in tasks for row in task.result()]
    summary = {mode: Counter() for mode in MODES}
    for row in rows:
        name = row["episode"]
        reference = baseline[name.removesuffix("--expanded-discounted") + "--current"]
        for mode, outcome in row["modes"].items():
            audit_advance(episodes[name], outcome)
            check_path(episodes[name], outcome)
            retain(reference, outcome)
            last = outcome["chain"][-1]
            summary[mode].update(cases=1, correct=outcome["correct"], cost=outcome["total_fee"],
                                 baseline_retained=reference["correct"] and outcome["correct"],
                                 latest_retained=latest[name]["correct"] and outcome["correct"],
                                 latest_lost=latest[name]["correct"] and not outcome["correct"],
                                 latest_gained=outcome["correct"] and not latest[name]["correct"],
                                 advances=bool(last.get("aggregate_advance")),
                                 preempted=bool(last.get("aggregate_preempted")),
                                 reused_orders=len(last.get("aggregate_reused", ())),
                                 reuse_credit=sum(entry[3] for entry in last.get("aggregate_reused", ())),
                                 capacity=last.get("terminal_probe") == "capacity")
    return json.loads(json.dumps(summary)), json.loads(json.dumps(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    results, rows = run()
    if args.record:
        billing.save(OUT, results)
        billing.save(TRACES, rows)
    elif results != billing.load(OUT) or rows != billing.load(TRACES):
        raise ValueError("The frozen aggregate migration changed")
    print(json.dumps(results))
