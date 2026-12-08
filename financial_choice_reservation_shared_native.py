"""Signed comparisons of the same and reoptimized reservations in a common cash wallet."""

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
from financial_choice_catalog_shocks import SHOCKS, change, republish, selected_offer
from financial_choice_catalog_shocks_native import read_policy
from financial_choice_catalog_shocks_verify import Worlds
from financial_choice_proof import UNKNOWN
from financial_choice_reservation_shared_budget import BUFFER, optimize_portfolios
from financial_choice_retry import RETRY_MENU_BUNDLE_MINIMUM
from financial_choice_retry_experiment import dialect_replay
from financial_choice_route_transfer import save_or_check
from financial_choice_route_transfer_native import panel
from financial_choice_rpc_experiment import ROOT
from financial_choice_supplier import DIALECTS
from sqlite_financial_contract_transfer import billing

OUT = ROOT / "financial_choice_reservation_shared_native.json"
TRACES = OUT.with_name(f"{OUT.stem}_traces.json")
ARMS_AFTER = ("buffer", "separate", "shared_same", "shared_optimized")


def scenarios(snapshot, complete, table, protected, portfolios):
    target = selected_offer(complete, snapshot.offers)
    single = {f"single-{m.replace('_', '-')}": change(snapshot, target, m) for m in SHOCKS}
    sampled = Random(f"joint-replay-{snapshot.name}").choice(tuple(combinations(snapshot.offers, 2)))
    joint = tuple(p for p in snapshot.offers if p not in sampled)
    yield from single.items()
    yield "joint-sample", joint
    yield "unchanged", snapshot.offers
    separate = set(portfolios["separate"]["reserved"])
    holds = tuple(p for p in snapshot.offers if p.name in separate)
    cash, ordinary, premium = tuple(cap + BUFFER for cap in snapshot.caps)
    shared_cap = min(cash - len(holds), ordinary, premium)
    separate_cap = min(cash, ordinary, premium)
    if shared_cap == separate_cap:
        return
    for a, b in combinations(snapshot.offers, 2):
        changed = tuple(p for p in snapshot.offers if p not in (a, b))
        effective = republish(holds, changed)
        if table.possible(effective, separate_cap, protected) and not table.possible(effective, shared_cap, protected):
            yield "joint-cash-witness", changed
            break


def design():
    original = {case.name: case for case in panel(terminal_evidence=True)}
    history = {(row["episode"], row["arm"]): row["modes"][RETRY_MENU_BUNDLE_MINIMUM]
               for row in billing.load(BEFORE) if row["episode"] in original and row["arm"] != "heuristic"}
    for name, case in original.items():
        earlier = history[name, "adaptive_all"]
        snap = terminal_snapshot(case, earlier)
        table = Worlds(snap)
        policies = [read_policy(history[name, label]) for label in ("fixed", *ARMS)]
        anchor = 0
        prior_cap = min(snap.caps)
        for policy in policies:
            covers, _ = table.check_plan(snap.offers, policy, prior_cap)
            anchor |= covers
        old_effect = any(history[name, label]["correct"] for label in ("fixed", *ARMS))
        choices = optimize_portfolios(snap, table, anchor)["coverage"]
        prefix = [r for r, bit in zip(snap.quote.required, snap.state, strict=True) if bit != UNKNOWN]
        sealed = {"cap": prior_cap, "prefix": prefix, "policies": policies}
        cash, ordinary, premium = tuple(c + BUFFER for c in snap.caps)
        by_name = {p.name: p for p in snap.offers}
        holds = {"buffer": (), "separate": choices["separate"]["reserved"],
                 "shared_same": choices["separate"]["reserved"], "shared_optimized": choices["shared"]["reserved"]}
        for regime, changed in scenarios(snap, read_policy(earlier), table, anchor, choices):
            phase = replace(case.phases[0], ordinary=case.phases[0].ordinary + BUFFER, catalog=tuple(p.body for p in changed))
            for label in ARMS_AFTER:
                names = holds[label]
                shared = label.startswith("shared_")
                cap = min(cash - (len(names) if shared else 0), ordinary, premium)
                issued = tuple(by_name[p] for p in names)
                expected = table.possible(republish(issued, changed), cap, anchor)
                terms = {"premium": 1, "ttl": 1, "cap": len(names)}
                if shared:
                    terms["shared_cash"] = True
                episode = replace(case, name=f"{name}-{regime}", phases=(phase,), premium=case.premium + BUFFER,
                                  initial_catalogue=case.phases[0].catalog, catalogue_history=sealed,
                                  reserved_products=names, reservation_terms=terms)
                yield label, regime, episode, expected, old_effect, anchor.bit_count()


def run():
    requests = {(episode.name, arm): (regime, episode, possible, old, protected)
                for arm, regime, episode, possible, old, protected in design()}
    with TemporaryDirectory(prefix="signed-shared-wallet-") as scratch, ThreadPoolExecutor(max_workers=2) as pool:
        def for_dialect(dialect):
            rows = []
            for arm in ARMS_AFTER:
                cases = [c for (_, group), (_, c, _, _, _) in requests.items()
                         if arm == group and c.bundle.dialect == dialect]
                rows.extend(dict(row, arm=arm) for row in dialect_replay(
                    Path(scratch) / f"{dialect}-{arm}", dialect, cases, (RETRY_MENU_BUNDLE_MINIMUM,), response_timeout=45,
                ))
            return rows

        rows = json.loads(json.dumps([r for result in pool.map(for_dialect, DIALECTS) for r in result]))
    if len(rows) != len(requests) or {(r["episode"], r["arm"]) for r in rows} != requests.keys():
        raise ValueError("The shared-wallet replay is missing signed cases")
    totals = defaultdict(lambda: defaultdict(Counter))
    for row in rows:
        arm = row["arm"]
        regime, case, possible, old, protected = requests[row["episode"], arm]
        result = row["modes"][RETRY_MENU_BUNDLE_MINIMUM]
        last = result["chain"][-1]
        trace = last["bundle_symbolic"]
        record = trace["migration"]
        if record["status"] != ("certified" if possible else "infeasible") or trace.get(
            "protected", record.get("protected")
        ) != protected:
            raise ValueError(f"{case.name} disagreed with independent shared-wallet feasibility in {arm}")
        if (possible and old and not result["correct"]) or (not possible and (last["purchases"] or result["correct"])):
            raise ValueError("An uncertified migration spent at the terminal checkpoint or a certified migration regressed")
        use = totals[regime][arm]
        use.update(cases=1, old=old, settled=result["correct"], blocked=not possible,
                   exercise_fee=result["total_fee"], reservation_fee=result["reservation_fee"],
                   all_in_fee=result["all_in_fee"])
    return {"summary": totals}, rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    report, traces = run()
    save_or_check(OUT, report, args.record)
    save_or_check(TRACES, traces, args.record)
    print(json.dumps(report["summary"]))
