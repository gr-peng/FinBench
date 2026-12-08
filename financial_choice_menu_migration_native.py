"""Audit pointwise reference retention across signed read-menu migrations."""

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from financial_choice_access_native import variants
from financial_choice_overlap_experiment import widened_filing_panel
from financial_choice_retry import RETRY_MENU_EARLY, RETRY_MENU_TAIL, RETRY_TERMINAL_PLAN
from financial_choice_retry_experiment import dialect_replay
from financial_choice_rpc_experiment import ROOT
from financial_choice_supplier import DIALECTS
from sqlite_financial_contract_transfer import billing

OUT = ROOT / "financial_choice_menu_migration_native.json"
TRACES = OUT.with_name("financial_choice_menu_migration_native_traces.json")
MODES = (RETRY_MENU_TAIL, RETRY_MENU_EARLY)
OPTIONS = ("current", "discounted", "expanded", "expanded-discounted")


def cases():
    for episode in widened_filing_panel():
        yield from variants(episode)
        if int(episode.name.split("-")[1]) % 4:
            continue
        roles = tuple(sorted(episode.rates))
        for label, change in (
            ("revoked", {role: fee for role, fee in episode.rates.items() if role not in roles[:2]}),
            ("raised", episode.rates | {roles[0]: episode.rates[roles[0]] + 1}),
        ):
            retry = replace(episode.phases[-1], coverage=change)
            yield replace(episode, name=f"{episode.name}--{label}", phases=(*episode.phases[:-1], retry))


def paired_reads(step, kinds):
    rebate = dict(step.get("reference_tariffs", ()))
    return [[role, kind, actual + rebate.get(i, 0)] for i, (role, kind, actual) in
            enumerate(step["verification_debits"]) if kind in kinds]


def check_path(episode, result):
    paid_total = 0
    status = None
    for i, step in enumerate(result["chain"]):
        phase = episode.phases[i]
        live = phase.coverage if phase.coverage is not None else episode.rates
        target = ("revoked" if episode.rates.keys() - live.keys() else
                  "price_increase" if any(live[role] > fee for role, fee in episode.rates.items()) else
                  "unchanged" if live == episode.rates else "compatible")
        _, status = step["reference_menu"]
        if status != target:
            raise ValueError("The signed menu receipt disagrees with authority coverage")
        paid_total += sum(row[3] for row in step["purchases"] if row[-1] not in ("tail", "tail_permit"))
        probes = []
        for role, kind, fee in step["verification_debits"]:
            if live.get(role) != fee:
                raise ValueError("A migrated quote charged a role outside the live signed tariff")
            if kind == "menu_probe":
                probes.append((role, fee, episode.ceiling - paid_total))
            paid_total += fee
        paid_total += sum(row[3] for row in step["purchases"] if row[-1] in ("tail", "tail_permit"))
        if probes != [tuple(row[:3]) for row in step.get("menu_reserves", ())]:
            raise ValueError("The certified probe room disagrees with billed evidence")
        for _, fee, before, bounds in step.get("menu_reserves", ()):
            if min(bounds) < 0 or fee + max(bounds) > before:
                raise ValueError("A probe was admitted without funding the worst branch")
    if paid_total != result["total_fee"]:
        raise ValueError("The reported total disagrees with the migrated evidence charges")
    return status


def check_retention(reference, actual):
    if reference["correct"] and not actual["correct"]:
        raise ValueError("A compatible menu migration regressed an incumbent success")
    if len(reference["chain"]) != len(actual["chain"]):
        raise ValueError("The migration altered the incumbent retry boundary")
    kinds = ("base", "supplement", "explore")
    for old, new in zip(reference["chain"], actual["chain"], strict=True):
        for key in ("purchases", "reference_purchases", "reference_supplement_fee", "reference_allowances"):
            if old.get(key) != new.get(key):
                raise ValueError(f"The migration altered the incumbent reference {key}")
        if paired_reads(old, kinds) != paired_reads(new, kinds):
            raise ValueError("The incumbent planned different reads under the live menu")
        previous = [[role, fee] for role, kind, fee in old["verification_debits"] if kind == "terminal"]
        if not new.get("menu_early") and previous != new.get("menu_reference_terminal", []):
            raise ValueError("The migration changed the incumbent terminal fallback")


def run():
    all_cases = {case.name: case for case in cases()}
    original = billing.load(OUT.with_name("financial_choice_access_native_terminal_traces.json"))
    anchors = {row["episode"]: row["modes"][RETRY_TERMINAL_PLAN] for row in original}
    with TemporaryDirectory(prefix="reference-menu-native-") as scratch, ThreadPoolExecutor(max_workers=2) as workers:
        tasks = [workers.submit(dialect_replay, Path(scratch) / dialect, dialect,
                                [case for case in all_cases.values() if case.bundle.dialect == dialect], MODES)
                 for dialect in DIALECTS]
        rows = [row for task in tasks for row in task.result()]
    summary = defaultdict(Counter)
    for row in rows:
        case, arm = row["episode"].rsplit("--", 1)
        source = anchors[f"{case}--current"]
        for mode in MODES:
            deployed = row["modes"][mode]
            status = check_path(all_cases[row["episode"]], deployed)
            if arm in OPTIONS:
                check_retention(source, deployed)
            elif status not in ("price_increase", "revoked") and len(deployed["chain"]) != 1:
                raise ValueError("The incumbent menu was incorrectly accepted")
            summary[f"{arm}/{mode}"].update(
                cases=1, correct=deployed["correct"], retained=source["correct"] and deployed["correct"],
                lost=source["correct"] and not deployed["correct"],
                gained=deployed["correct"] and not source["correct"],
                fee=deployed["total_fee"], early=any(s.get("menu_early") for s in deployed["chain"]),
                probes=sum(len(s.get("menu_reserves", ())) for s in deployed["chain"]),
                capacity=deployed["chain"][-1].get("terminal_probe") == "capacity",
                action_changes=source["correct"] and deployed["correct"] and
                source["chain"][-1]["posted_action"] != deployed["chain"][-1]["posted_action"],
            )
    return json.loads(json.dumps(dict(summary))), json.loads(json.dumps(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    report, rows = run()
    if args.record:
        billing.save(OUT, report)
        billing.save(TRACES, rows)
    elif report != billing.load(OUT) or rows != billing.load(TRACES):
        raise ValueError("The frozen menu migration changed")
    print(json.dumps(report))
