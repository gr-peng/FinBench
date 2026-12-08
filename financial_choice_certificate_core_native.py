"""Replay validated portable routes and rejected candidates through signed tools."""

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from financial_choice_branch_native import ARMS as PRIOR_ARMS
from financial_choice_branch_native import TRACES, terminal_snapshot
from financial_choice_catalog_proof_transfer import transport
from financial_choice_catalog_shocks_native import read_policy
from financial_choice_catalog_shocks_verify import Worlds
from financial_choice_certificate_core import anchor_proof, future, procure_core, structural_priority
from financial_choice_proof import UNKNOWN
from financial_choice_retry import RETRY_MENU_BUNDLE_MINIMUM
from financial_choice_retry_experiment import dialect_replay
from financial_choice_route_transfer import save_or_check
from financial_choice_route_transfer_native import panel
from financial_choice_rpc_experiment import ROOT
from financial_choice_supplier import DIALECTS
from sqlite_financial_contract_transfer import billing

OUT = ROOT / "financial_choice_certificate_core_native.json"
ARMS = ("exact", "portable", "stale", "undercovered")


def live_route(witness, menu, unknown):
    products = {}
    for p in sorted(menu, key=lambda product: product.name):
        products.setdefault((unknown.intersection(p.roles), p.fee), p.name)

    def name(term):
        return None if term is None else products[term.scope, term.fee]

    if witness.guard is None:
        return {"fixed": [name(p) for p in (witness.first, witness.low) if p is not None]}
    return {"first": name(witness.first), "condition": witness.guard,
            "no": name(witness.low), "yes": name(witness.high)}


def requests():
    cases = list(panel(terminal_evidence=True))
    labels = ("fixed", *PRIOR_ARMS)
    old = {(r["episode"], r["arm"]): r["modes"][RETRY_MENU_BUNDLE_MINIMUM]
           for r in billing.load(TRACES) if r["arm"] in (*labels, "adaptive_all")}
    for case in cases:
        snapshot = terminal_snapshot(case, old[case.name, "adaptive_all"])
        policies = [read_policy(old[case.name, label]) for label in labels]
        table = Worlds(snapshot)
        protected = 0
        for policy in policies:
            covered, _ = table.check_plan(snapshot.offers, policy, min(snapshot.caps))
            protected |= covered
        undecided = protected & ~table.support(frozenset())
        if not undecided:
            continue
        unknown = frozenset(r for r, bit in zip(snapshot.quote.required, snapshot.state, strict=True) if bit == UNKNOWN)
        original, proof = anchor_proof(snapshot, table, protected, unknown)
        reduced, _ = proof.greedy(structural_priority(snapshot.quote))
        core = proof.as_core(reduced)
        selected = None
        for menu, terms, cap in future(snapshot, unknown, seed="certificate-core-native-v1"):
            if cap > min(snapshot.caps[:2]) or transport(original, terms, cap) is not None:
                continue
            planned = procure_core(core, terms, cap)
            if planned is not None:
                selected = menu, cap, planned
                break
        if selected is None:
            continue
        menu, cap, planned = selected
        truth = table.worlds[(undecided & -undecided).bit_length() - 1]
        prefix = [role for role in snapshot.quote.required if role not in unknown]
        published = tuple(p.body for p in menu)
        phase = replace(case.phases[0], after=truth, catalog=published)
        history = {"cap": min(snapshot.caps), "prefix": prefix, "policies": policies}
        policy = live_route(planned, menu, unknown)
        for dialect in DIALECTS:
            episode = replace(case, name=f"{snapshot.name}-{dialect}", bundle=replace(case.bundle, dialect=dialect),
                              premium=cap, phases=(phase,), catalogue_history=history,
                              initial_catalogue=case.phases[0].catalog)
            candidates = {"exact": None, "portable": policy, "stale": {"fixed": ["stale-offer"]},
                          "undercovered": {"fixed": []}}
            for label, candidate in candidates.items():
                replay = episode if candidate is None else replace(episode, catalogue_history={**history, "proposal": candidate})
                yield replay, label, protected.bit_count()


def run():
    jobs = {(episode.name, label): (episode, protected) for episode, label, protected in requests()}
    if not jobs:
        raise ValueError("The signed witness replay has no discriminating cases")
    with TemporaryDirectory(prefix="signed-core-transfer-") as scratch, ThreadPoolExecutor(max_workers=2) as pool:
        def replay(dialect):
            return [dict(row, arm=arm) for arm in ARMS for row in dialect_replay(
                Path(scratch) / f"{dialect}-{arm}", dialect,
                [episode for (_, label), (episode, _) in jobs.items() if label == arm and episode.bundle.dialect == dialect],
                (RETRY_MENU_BUNDLE_MINIMUM,), response_timeout=45,
            )]
        rows = [row for part in pool.map(replay, DIALECTS) for row in part]
    if len(rows) != len(jobs) or {(row["episode"], row["arm"]) for row in rows} != jobs.keys():
        raise ValueError("Signed proof transfer omitted a registered replay")
    totals, details = defaultdict(Counter), defaultdict(dict)
    for row in rows:
        name, arm = row["episode"], row["arm"]
        episode, protected = jobs[name, arm]
        result = row["modes"][RETRY_MENU_BUNDLE_MINIMUM]
        final = result["chain"][-1]
        trace = final["bundle_symbolic"]
        status = trace["migration"]
        expectation = {"portable": "accepted", "stale": "fallback", "undercovered": "fallback"}.get(arm)
        if (status.get("proposal") != expectation or status["status"] != "certified"
                or trace["protected"] != protected or not result["correct"]):
            raise ValueError(f"{name} {arm} expected proposal {expectation}, protected {protected} and settlement; "
                             f"got {status}, protected {trace.get('protected')} and settlement {result['correct']}")
        prices = {offer[0]: offer[-1] for offer in episode.phases[0].catalog}
        if any(lease != 1 or prices.get(product) != fee for product, _, lease, fee, _, _ in final["purchases"]):
            raise ValueError(f"{name} charged for a product outside the signed current catalogue")
        if arm == "portable" and status["checked"] != 0:
            raise ValueError("An accepted nominated route started full branch search")
        totals[arm].update(cases=1, correct=result["correct"], fee=result["total_fee"], covered=trace["covered"],
                           contingent_candidates=status["checked"], conditional="condition" in status["policy"])
        details[name][arm] = {"fee": result["total_fee"], "covered": trace["covered"],
                              "policy": status["policy"], "proposal": status.get("proposal")}
    return {"summary": totals, "cases": details}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    result = run()
    save_or_check(OUT, result, args.record)
    print(json.dumps(result["summary"]))
