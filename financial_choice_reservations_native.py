"""Audit paid term reservations and expiry through both signed supplier interfaces."""

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from itertools import combinations
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

from financial_choice_branch_native import ARMS, TRACES as BEFORE, terminal_snapshot
from financial_choice_catalog_migration import historical_support, migrate
from financial_choice_catalog_shocks import SHOCKS, change, republish, selected_offer
from financial_choice_catalog_shocks_native import read_policy
from financial_choice_proof import UNKNOWN
from financial_choice_reservation_ledger import OPTION_PREFIX
from financial_choice_retry import RETRY_MENU_BUNDLE_MINIMUM
from financial_choice_retry_experiment import dialect_replay
from financial_choice_route_transfer import compile_snapshot, save_or_check
from financial_choice_route_transfer_native import panel
from financial_choice_rpc_experiment import ROOT
from financial_choice_supplier import DIALECTS
from sqlite_financial_contract_transfer import billing

OUT = ROOT / "financial_choice_reservations_native.json"
TRACES = OUT.with_name(f"{OUT.stem}_traces.json")
BUFFER = 1
PREMIUM = 1
ARM_LABELS = ("buffer", "single_cover", "joint_cover", "expired")


def reinstate(snapshot, catalogue, holds):
    issued = tuple(p for p in snapshot.offers if p.name in holds)
    return republish(issued, catalogue)


def portfolio_design(snapshot, planner, protected, caps):
    def survives(offers):
        return migrate(planner, offers, caps, snapshot.rates, protected)[1] is not None

    single = {p.name for p in snapshot.offers
              if any(not survives(change(snapshot, p.name, shape)) for shape in SHOCKS)}
    products = tuple(p.name for p in snapshot.offers)
    subsets = {}
    hardest = []
    for a, b in combinations(products, 2):
        offers = tuple(p for p in snapshot.offers if p.name not in (a, b))
        if survives(offers):
            continue
        choices = [frozenset((p,)) for p in (a, b) if survives(reinstate(snapshot, offers, {p}))]
        subsets[a, b] = choices or [frozenset((a, b))]
        if not any(f <= single for f in subsets[a, b]):
            hardest.append((a, b))
    for k in range(len(single), len(products) + 1):
        for choice in combinations(products, k):
            reserved = set(choice)
            if single <= reserved and all(any(f <= reserved for f in patterns) for patterns in subsets.values()):
                return single, reserved, hardest
    raise ValueError("Historical purchases cannot be preserved with full reservations")


def panel_requests():
    cases = {case.name: case for case in panel(terminal_evidence=True)}
    earlier = {(r["episode"], r["arm"]): r["modes"][RETRY_MENU_BUNDLE_MINIMUM] for r in billing.load(BEFORE)
               if r["episode"] in cases and r["arm"] != "heuristic"}
    for name, case in cases.items():
        full = earlier[name, "adaptive_all"]
        old_success = any(earlier[name, arm]["correct"] for arm in ("fixed", *ARMS))
        snapshot = terminal_snapshot(case, full)
        policies = [read_policy(earlier[name, arm]) for arm in ("fixed", *ARMS)]
        prefix = [r for r, bit in zip(snapshot.quote.required, snapshot.state, strict=True) if bit != UNKNOWN]
        history = {"cap": min(snapshot.caps), "prefix": prefix, "policies": policies}
        planner = compile_snapshot(snapshot)
        protected = historical_support(planner, snapshot.offers, policies, history["cap"], prefix)
        caps = tuple(cap + BUFFER for cap in snapshot.caps)
        single, joint, hardest = portfolio_design(snapshot, planner, protected, caps)
        focus = selected_offer(read_policy(full), snapshot.offers)
        named = {f"single-{shape.replace('_', '-')}": change(snapshot, focus, shape) for shape in SHOCKS}
        pairs = tuple(combinations((p.name for p in snapshot.offers), 2))
        typical = Random(f"joint-replay-{name}").choice(pairs)
        named["joint-sample"] = tuple(p for p in snapshot.offers if p.name not in typical)
        if hardest:
            named["joint-witness"] = tuple(p for p in snapshot.offers if p.name not in hardest[0])
        if single:
            nominated = min(single)
            shape = next(shape for shape in SHOCKS if migrate(
                planner, change(snapshot, nominated, shape), caps, snapshot.rates, protected,
            )[1] is None)
            named["expiry-witness"] = change(snapshot, nominated, shape)
        for regime, shifted in named.items():
            original = case.phases[0]
            after = replace(original, catalog=tuple(p.body for p in shifted), ordinary=original.ordinary + BUFFER)
            base = replace(case, name=f"{name}-{regime}", phases=(after,), premium=case.premium + BUFFER,
                           initial_catalogue=original.catalog, catalogue_history=history)
            arms = {"buffer": (set(), 1), "single_cover": (single, 1), "joint_cover": (joint, 1)}
            if regime == "expiry-witness":
                arms = {"single_cover": (single, 1), "expired": (single, 2)}
            for arm, (holds, revisions) in arms.items():
                actual_catalogue = reinstate(snapshot, shifted, holds) if revisions == 1 else shifted
                possible = migrate(planner, actual_catalogue, caps, snapshot.rates, protected)[1] is not None
                configured = replace(base, initial_revisions=revisions, reserved_products=tuple(sorted(holds)),
                                     reservation_terms={"premium": PREMIUM, "ttl": 1, "cap": PREMIUM * len(holds)})
                yield regime, arm, configured, possible, old_success, planner.count(protected)


def run():
    cases = {(case.name, arm): (regime, case, possible, old, strength)
             for regime, arm, case, possible, old, strength in panel_requests()}
    with TemporaryDirectory(prefix="signed-priced-reservations-") as scratch, ThreadPoolExecutor(max_workers=2) as pool:
        def by_dialect(dialect):
            rows = []
            for arm in ARM_LABELS:
                selected = [case for (_, label), (_, case, _, _, _) in cases.items()
                            if label == arm and case.bundle.dialect == dialect]
                if selected:
                    rows.extend(dict(row, arm=arm) for row in dialect_replay(
                        Path(scratch) / f"{dialect}-{arm}", dialect, selected, (RETRY_MENU_BUNDLE_MINIMUM,),
                        response_timeout=45,
                    ))
            return rows

        rows = json.loads(json.dumps([row for result in pool.map(by_dialect, DIALECTS) for row in result]))
    if {(row["episode"], row["arm"]) for row in rows} != cases.keys() or len(rows) != len(cases):
        raise ValueError("Missing paid-reservation replay")
    totals = defaultdict(lambda: defaultdict(Counter))
    for row in rows:
        arm = row["arm"]
        regime, case, possible, historical, strength = cases[row["episode"], arm]
        paid = row["modes"][RETRY_MENU_BUNDLE_MINIMUM]
        final = paid["chain"][-1]
        trace = final["bundle_symbolic"]
        status = trace["migration"]["status"]
        if status != ("certified" if possible else "infeasible") or trace.get(
            "protected", trace["migration"].get("protected")
        ) != strength:
            raise ValueError(f"{case.name} signed a different result from the reservation feasibility oracle")
        if status == "certified" and historical and not paid["correct"]:
            raise ValueError(f"{case.name} lost an archived success after exercising a reservation")
        if not possible and (paid["correct"] or final["purchases"]):
            raise ValueError(f"{case.name} paid for an infeasible migration")
        exercised = sum(row[-2] is not None for row in paid["reservations"])
        if exercised != sum(p[0].startswith(OPTION_PREFIX) for p in final["purchases"]):
            raise ValueError("Reserved evidence exercise disagreed with the terminal payment log")
        if arm == "expired" and (possible or exercised):
            raise ValueError("An expired reservation allowed a revoked offer to settle")
        totals[regime][arm].update(cases=1, old=historical, settled=paid["correct"], blocked=not possible,
                                  evidence_fee=paid["total_fee"], premium_fee=paid["reservation_fee"],
                                  all_in_fee=paid["all_in_fee"], exercised=exercised)
    return {"summary": totals}, rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    report, traces = run()
    save_or_check(OUT, report, args.record)
    save_or_check(TRACES, traces, args.record)
    print(json.dumps(report["summary"]))
