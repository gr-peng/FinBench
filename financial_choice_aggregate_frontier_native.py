"""Compare signed bundle strategies against a finite optimal coverage frontier."""

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

from financial_choice_aggregate_migration_native import audit_advance, retain
from financial_choice_budget_reference_experiment import bundle_for
from financial_choice_exact_bundles import ExactBundles
from financial_choice_menu_witness import configs
from financial_choice_proof import UNKNOWN
from financial_choice_retry import RETRY_MENU_ADVANCE, RETRY_MENU_RECOVER, RETRY_TERMINAL_PLAN
from financial_choice_retry_experiment import Episode, Phase, dialect_replay
from financial_choice_rpc_experiment import ROOT
from financial_choice_supplier import DIALECTS
from sqlite_financial_contract_transfer import billing

OUT = ROOT / "financial_choice_aggregate_frontier_native.json"
TRACES = OUT.with_name("financial_choice_aggregate_frontier_native_traces.json")


def panel():
    for quote, original, before, room in configs(8, start=350):
        index = int(quote.name.rsplit("-", 1)[1])
        if room != 3 + index % 4:
            continue
        roles = quote.required
        hidden = next(r for r in roles if r not in original.reference)
        known = tuple(r for r in roles if r != hidden)
        catalog = (
            ("anchor", "aggregate", (hidden, known[0]), 2),
            ("satellite", "aggregate", known[1:3], 2),
            ("bundle", "aggregate", (hidden, *known[:2], known[3]) if index % 2 == 0
             else (hidden, *known[1:]), 3),
        )
        live = {r: original.live[r] for r in original.reference}
        if live == original.reference:
            live[hidden] = original.live[hidden]
        dialect = tuple(DIALECTS)[(index // 2) % len(DIALECTS)]
        for i, world in enumerate(product((0, 1), repeat=len(before))):
            phase = Phase("settle", room, catalog, (1,) * len(roles), world, coverage=live)
            case = Episode(f"bundle-{index}-{i}--live", bundle_for(quote, dialect), "finite",
                           original.reference, quote.actions, 4, 2, (phase,))
            yield case
            yield replace(case, name=f"bundle-{index}-{i}--current", phases=(replace(phase, coverage=original.reference),))


def run():
    cases = {case.name: case for case in panel()}
    with TemporaryDirectory(prefix="bundle-frontier-") as scratch, ThreadPoolExecutor(max_workers=2) as pool:
        tasks = []
        for dialect in DIALECTS:
            for arm, modes in (("current", (RETRY_TERMINAL_PLAN,)), ("live", (RETRY_MENU_RECOVER, RETRY_MENU_ADVANCE))):
                batch = [c for c in cases.values() if c.name.endswith(f"--{arm}") and c.bundle.dialect == dialect]
                tasks.append(pool.submit(dialect_replay, Path(scratch) / f"{dialect}-{arm}", dialect, batch, modes))
        rows = [row for task in tasks for row in task.result()]
    pairs, masks, templates = defaultdict(dict), defaultdict(Counter), {}
    for row in rows:
        name, arm = row["episode"].rsplit("--", 1)
        for mode, outcome in row["modes"].items():
            pairs[name][arm, mode] = outcome
    summary = Counter()
    for name, options in pairs.items():
        layout, i = name.rsplit("-", 1)
        case = cases[f"{name}--live"]
        templates.setdefault(layout, case)
        current = options["current", RETRY_TERMINAL_PLAN]
        later = options["live", RETRY_MENU_RECOVER]
        advance = options["live", RETRY_MENU_ADVANCE]
        audit_advance(case, advance)
        retain(current, advance)
        for label, outcome in (("reference", current), ("later", later), ("advance", advance)):
            if outcome["correct"]:
                masks[layout][label] |= 1 << int(i)
            summary[f"{label}_fee"] += outcome["total_fee"]
    details = {}
    for name, case in templates.items():
        phase = case.phases[0]
        arguments = (case.bundle.quote, case.choices, (UNKNOWN,) * len(phase.after), phase.coverage)
        active = ExactBundles(*arguments, phase.catalog)
        raw = ExactBundles(*arguments, ())
        caps = (case.ceiling, phase.ordinary, case.premium)
        masks_for_layout = masks[name]
        for label in ("reference", "later", "advance"):
            summary[f"{label}_correct"] += masks_for_layout[label].bit_count()
        old = masks_for_layout["reference"]
        optimum = active.best(caps, required=old)
        if optimum is None or optimum[0].bit_count() < masks_for_layout["advance"].bit_count():
            raise ValueError("The finite oracle contradicted an actual verified strategy")
        only_raw = raw.best(caps, required=old)
        summary.update(cases=len(active.worlds), optimum=optimum[0].bit_count(), optimum_fee=optimum[1],
                       raw_only_infeasible=only_raw is None)
        details[name] = {"caps": caps, "reference": old.bit_count(),
                         "advance": masks_for_layout["advance"].bit_count(), "optimum": optimum[0].bit_count(),
                         "raw_only": None if only_raw is None else only_raw[0].bit_count()}
    return json.loads(json.dumps({"summary": dict(summary), "layouts": details})), json.loads(json.dumps(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    report, rows = run()
    if args.record:
        billing.save(OUT, report)
        billing.save(TRACES, rows)
    elif report != billing.load(OUT) or rows != billing.load(TRACES):
        raise ValueError("The frozen aggregate coverage frontier changed")
    print(json.dumps(report))
