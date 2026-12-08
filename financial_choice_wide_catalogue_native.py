"""Run exact branch screening with wider signed catalogues and paid evidence."""

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from financial_choice_branch_native import ARMS as PRIOR_ARMS
from financial_choice_branch_native import TRACES, terminal_snapshot
from financial_choice_catalog_shocks_native import read_policy
from financial_choice_catalog_shocks_verify import Worlds
from financial_choice_certificate_core import structural_priority
from financial_choice_market import Product
from financial_choice_proof import UNKNOWN
from financial_choice_retry import RETRY_MENU_BUNDLE_MINIMUM
from financial_choice_retry_experiment import dialect_replay
from financial_choice_route_transfer import save_or_check
from financial_choice_route_transfer_native import panel
from financial_choice_rpc_experiment import ROOT
from financial_choice_supplier import DIALECTS
from financial_choice_wide_catalogue import exhaustive_worlds, products, protected_worlds, unobserved
from sqlite_financial_contract_transfer import billing

OUT = ROOT / "financial_choice_wide_catalogue_native.json"
ARMS = "exact", "screen"


def design():
    labels = ("fixed", *PRIOR_ARMS)
    prior = {(r["episode"], r["arm"]): r["modes"][RETRY_MENU_BUNDLE_MINIMUM]
             for r in billing.load(TRACES) if r["arm"] in (*labels, "adaptive_all")}
    groups = Counter()
    for case in panel(terminal_evidence=True):
        if groups[case.group] >= 4:
            continue
        groups[case.group] += 1
        source = terminal_snapshot(case, prior[case.name, "adaptive_all"])
        old_prefix = set(source.quote.required) - unobserved(source)
        policies = [read_policy(prior[case.name, label]) for label in labels]
        history = {"cap": min(source.caps), "prefix": sorted(old_prefix), "policies": policies}
        table = Worlds(source)
        mask = protected_worlds(table, source.offers, policies, history["cap"])
        old_worlds = {world for index, world in enumerate(table.worlds) if mask & (1 << index)}
        phase = case.phases[0]
        extra = max(unobserved(source), key=structural_priority(source.quote))
        for expanded in (False, True):
            wide = products(source, "distinct" if expanded else "overlap", int(expanded))
            rates = {**case.rates, extra: 2} if expanded else case.rates
            live = {**phase.coverage, extra: 1} if expanded else phase.coverage
            current = replace(phase, catalog=tuple(p.body for p in wide), coverage=live,
                              ordinary=phase.ordinary + int(expanded))
            for dialect in DIALECTS:
                core = replace(case, name=f"{case.name}-{dialect}-{int(expanded)}",
                               bundle=replace(case.bundle, dialect=dialect), rates=rates, phases=(current,),
                               initial_catalogue=phase.catalog, catalogue_history=history)
                yield core, source, old_worlds, expanded


def verify(case, source, historical, signed, *, must_observe=frozenset()):
    phase = case.phases[0]
    final = signed["chain"][-1]
    contents = final.get("bundle_symbolic", {})
    migration = contents.get("migration", {})
    state = migration.get("status", "settled_before_search")
    bought = final["purchases"]
    debits = final["verification_debits"]
    products_by_id = {p[0]: Product(*p) for p in phase.catalog}
    if any(lease != 1 or products_by_id[product].fee != fee for product, _, lease, fee, _, _ in bought):
        raise ValueError("The signed worker used a stale catalogue term")
    actual_fee = sum(fee for _, _, _, fee, _, _ in bought) + sum(fee for _, _, fee in debits)
    if actual_fee != signed["total_fee"]:
        raise ValueError("The signed worker's total does not reconcile to paid evidence")
    known = {role for role, kind, fee in debits}
    expected = None
    if state in ("certified", "infeasible"):
        ordinary = phase.ordinary - sum(fee for _, kind, fee in debits if kind == "base")
        cash = case.ceiling - sum(fee for _, _, fee in debits)
        cap = min(ordinary, cash, case.premium)
        observed = tuple(bit if role in known else UNKNOWN
                         for role, bit in zip(source.quote.required, phase.after, strict=True))
        snapshot = replace(source, state=observed)
        worlds = Worlds(snapshot)
        target = sum(1 << i for i, world in enumerate(worlds.worlds) if world in historical)
        expected = exhaustive_worlds(worlds, tuple(products_by_id.values()), cap, target, unobserved(snapshot),
                                     must_observe=must_observe)
        reported = contents.get("protected", migration.get("protected"))
        if reported != target.bit_count():
            raise ValueError("The signed worker changed the old success set after paying a new prefix")
        if state == "certified":
            coverage, fee = worlds.check_plan(tuple(products_by_id.values()), migration["policy"], cap,
                                              must_observe=must_observe)
            if (coverage.bit_count(), fee) != expected or target & ~coverage:
                raise ValueError("The signed worker chose a nonoptimal or regressive route")
        elif expected is not None or bought:
            raise ValueError("A feasible or unapproved signed case was recorded as infeasible")
    return {"status": state, "objective": list(expected) if expected else None,
            "checked": migration.get("checked", 0), "paid_prefix": sorted(known),
            "fee": actual_fee, "correct": signed["correct"], "screening": contents.get("screening")}


def run():
    requests = {case.name: (case, source, historical, expanded) for case, source, historical, expanded in design()}
    with TemporaryDirectory(prefix="signed-wide-catalogue-") as scratch, ThreadPoolExecutor(max_workers=2) as pool:
        def replay(dialect):
            rows = []
            for arm in ARMS:
                episodes = [case if arm == "exact" else replace(
                    case, catalogue_history={**case.catalogue_history, "screen_exact": True}
                ) for case, _, _, _ in requests.values() if case.bundle.dialect == dialect]
                result = dialect_replay(Path(scratch) / f"{dialect}-{arm}", dialect, episodes,
                                        (RETRY_MENU_BUNDLE_MINIMUM,), response_timeout=45)
                rows.extend(dict(row, arm=arm) for row in result)
            return rows
        rows = [row for batch in pool.map(replay, DIALECTS) for row in batch]
    if len(rows) != 2 * len(requests) or {(r["episode"], r["arm"]) for r in rows} != {
        (name, arm) for name in requests for arm in ARMS
    }:
        raise ValueError("The signed wide panel is missing an arm")
    results = defaultdict(dict)
    totals = defaultdict(lambda: defaultdict(Counter))
    for row in rows:
        name, arm = row["episode"], row["arm"]
        case, source, historical, expanded = requests[name]
        record = verify(case, source, historical, row["modes"][RETRY_MENU_BUNDLE_MINIMUM])
        if arm == "screen" and record["status"] in ("certified", "infeasible") and not record["screening"]:
            raise ValueError("The registered signed screening arm skipped its checks")
        results[name][arm] = record
        bucket = totals["expanded" if expanded else "reference"][arm]
        bucket.update(cases=1, settled=record["correct"], fee=record["fee"], checked=record["checked"],
                      newly_paid=len(set(record["paid_prefix"]) & unobserved(source)))
        bucket[record["status"]] += 1
    paired = defaultdict(Counter)
    for name, row in results.items():
        source = row["exact"]
        screened = row["screen"]
        for key in ("status", "objective", "paid_prefix"):
            if source[key] != screened[key]:
                raise ValueError(f"{name} changed the signed {key} in the screening arm")
        key = "expanded" if requests[name][3] else "reference"
        paired[key].update(same_fee=source["fee"] == screened["fee"], same_result=source["correct"] == screened["correct"])
    return {"summary": totals, "paired": paired, "replays": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    data = run()
    save_or_check(OUT, data, args.record)
    print(json.dumps({"summary": data["summary"], "paired": data["paired"]}))
