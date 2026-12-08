"""Audit worldwise history when a new paid prefix omits old observations."""

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

from financial_choice_catalog_shocks_verify import Worlds
from financial_choice_proof import UNKNOWN
from financial_choice_retry import RETRY_MENU_BUNDLE_MINIMUM
from financial_choice_retry_experiment import dialect_replay
from financial_choice_route_transfer import save_or_check
from financial_choice_rpc_experiment import ROOT
from financial_choice_supplier import DIALECTS
from financial_choice_wide_catalogue import protected_worlds
from financial_choice_wide_catalogue_native import OUT as BASELINE
from financial_choice_wide_catalogue_native import design, verify
from sqlite_financial_contract_transfer import billing

OUT = ROOT / "financial_choice_counterfactual_prefix_native.json"


def counterfactual_worlds(source, history):
    relevant = history["prefix"]
    retained = set()
    for assignment in product((0, 1), repeat=len(relevant)):
        readout = dict(zip(relevant, assignment, strict=True))
        old = replace(source, state=tuple(readout.get(role, UNKNOWN) for role in source.quote.required))
        table = Worlds(old)
        cover = protected_worlds(table, source.offers, history["policies"], history["cap"])
        retained.update(world for i, world in enumerate(table.worlds) if cover & (1 << i))
    return retained


def run():
    prior = billing.load(BASELINE)["replays"]
    episodes = {}
    worlds = {}
    for case, source, old, expanded in design():
        if not expanded:
            continue
        history = case.catalogue_history
        if source.name not in worlds:
            worlds[source.name] = counterfactual_worlds(source, history)
        retained = worlds[source.name]
        known = set(prior[case.name]["screen"]["paid_prefix"])
        if set(history["prefix"]) <= known:
            if set(Worlds(source).worlds) & retained != old:
                raise ValueError("The worldwise definition changed a fully observed old promise")
        episodes[case.name] = (replace(case, catalogue_history={**history, "screen_exact": True,
                                                               "counterfactual_prefix": True}), source, retained)
    with TemporaryDirectory(prefix="signed-counterfactual-history-") as scratch, ThreadPoolExecutor(max_workers=2) as pool:
        def replay(dialect):
            cases = [case for case, _, _ in episodes.values() if case.bundle.dialect == dialect]
            return dialect_replay(Path(scratch) / dialect, dialect, cases, (RETRY_MENU_BUNDLE_MINIMUM,), response_timeout=45)

        rows = [row for part in pool.map(replay, DIALECTS) for row in part]
    if len(rows) != len(episodes) or {r["episode"] for r in rows} != episodes.keys():
        raise ValueError("The counterfactual signed replay is incomplete")
    totals, cases = Counter(), {}
    for row in rows:
        name = row["episode"]
        case, source, retained = episodes[name]
        old = prior[name]["screen"]
        signed = row["modes"][RETRY_MENU_BUNDLE_MINIMUM]
        new = verify(case, source, retained, signed)
        if old["paid_prefix"] != new["paid_prefix"] or old["correct"] > new["correct"]:
            raise ValueError(f"{name} changed the paid prefix or lost a previously signed settlement")
        if old["status"] != "prefix_missing" and old != new:
            raise ValueError(f"{name} changed a replay with no historical observation gap")
        target_truth = case.phases[0].after in retained
        if new["status"] == "certified" and target_truth and not new["correct"]:
            raise ValueError(f"{name} lost a certified historical success")
        readback = None
        if old["status"] == "prefix_missing":
            final = signed["chain"][-1]
            trace = final["bundle_symbolic"]
            semantic = trace["historical_prefix"]["counterfactual"]
            if set(semantic) != set(case.catalogue_history["prefix"]) - set(new["paid_prefix"]):
                raise ValueError("The signed worker used an unpaid fact without marking the counterfactual prefix")
            signed_scopes = {name: set(roles) for name, _, roles, _ in case.phases[0].catalog}
            newly_purchased = [p[0] for p in final["purchases"]]
            disclosed = set().union(*(signed_scopes[name] for name in newly_purchased))
            readback = {"omitted": semantic, "purchased": newly_purchased, "reread": sorted(disclosed.intersection(semantic))}
            totals.update(missing=1, certified=new["status"] == "certified", recovered=new["correct"],
                          actual_historical_success=target_truth, added_fee=new["fee"] - old["fee"],
                          recovered_without_full_reread=new["correct"] and not set(semantic) <= disclosed)
        totals.update(cases=1, previous_settled=old["correct"], counterfactual_settled=new["correct"])
        cases[name] = {"reference": old, "counterfactual": new, "historical_success": target_truth}
        if readback is not None:
            cases[name]["readback"] = readback
    return {"summary": totals, "replays": cases}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    report = run()
    save_or_check(OUT, report, args.record)
    print(json.dumps(report["summary"]))
