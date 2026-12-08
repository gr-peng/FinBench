"""Compare mandatory historical observations to preserving historical outcomes."""

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from financial_choice_counterfactual_prefix_native import OUT as GAP_REPAIRS
from financial_choice_counterfactual_prefix_native import counterfactual_worlds
from financial_choice_retry import RETRY_MENU_BUNDLE_MINIMUM
from financial_choice_retry_experiment import dialect_replay
from financial_choice_route_transfer import save_or_check
from financial_choice_rpc_experiment import ROOT
from financial_choice_supplier import DIALECTS
from financial_choice_wide_catalogue_native import design, verify
from sqlite_financial_contract_transfer import billing

OUT = ROOT / "financial_choice_prefix_recovery_native.json"
ARMS = "stop", "reread", "bundle", "reprove"
SUFFIXES = {"nominal": "nominal", "old_fields_withdrawn": "withdrawn", "one_less_cash": "less-cash"}


def versions(case, omitted):
    yield "nominal", case
    if omitted:
        phase = case.phases[0]
        current = tuple(row for row in phase.catalog if not set(row[2]) & omitted)
        yield "old_fields_withdrawn", replace(case, phases=(replace(phase, catalog=current),))
        if case.headroom > 0:
            yield "one_less_cash", replace(case, headroom=case.headroom - 1)
        elif phase.ordinary > 1:
            yield "one_less_cash", replace(case, phases=(replace(phase, ordinary=phase.ordinary - 1),))


def requests():
    original = billing.load(GAP_REPAIRS)["replays"]
    target = {}
    for case, source, _, expanded in design():
        if not expanded:
            continue
        key = source.name
        if key not in target:
            target[key] = counterfactual_worlds(source, case.catalogue_history)
        omitted = set(original[case.name].get("readback", {}).get("omitted", ()))
        for label, episode in versions(case, omitted):
            for arm in ARMS:
                history = {**episode.catalogue_history, "screen_exact": True}
                if arm in ("reread", "bundle"):
                    history["prefix_recovery"] = arm
                if arm == "reprove":
                    history["counterfactual_prefix"] = True
                name = f"{case.name}-{SUFFIXES[label]}"
                yield label, arm, replace(episode, name=name, catalogue_history=history), source, target[key]


def evaluate(case, source, historical, arm, signed):
    final = signed["chain"][-1]
    trace = final.get("bundle_symbolic", {})
    repair = trace.get("historical_prefix", {})
    must = frozenset(repair.get("required", ()))
    fields = set(case.catalogue_history["prefix"])
    raw = {role for role, _, _ in final["verification_debits"]}
    required_reread = set(repair.get("reread", ()))
    original = raw - required_reread
    if (arm == "bundle" and trace and must != fields - original
            or arm == "reread" and required_reread and (required_reread != fields - original
                                                         or repair["fee"] != sum(case.phases[0].coverage[r] for r in required_reread))):
        raise ValueError("The forced strategy did not request all missing historical fields at their signed prices")
    result = verify(case, source, historical, signed, must_observe=must)
    scope = {row[0]: set(row[2]) for row in case.phases[0].catalog}
    disclosed = raw.union(*(scope[row[0]] for row in final["purchases"]))
    if ((arm == "bundle" and result["status"] == "certified" or arm == "reread" and required_reread)
            and not fields <= disclosed):
        raise ValueError("A forced recovery finished without observing the complete historical prefix")
    result.update(prefix_gap=len(fields - original), historical_fee=repair.get("fee", 0),
                  full_observation=fields <= disclosed, before_recovery=sorted(original),
                  revealed_from_orders=sorted(disclosed - raw))
    return result


def run():
    episodes = {(case.name, arm): (label, case, source, historical)
                for label, arm, case, source, historical in requests()}
    with TemporaryDirectory(prefix="signed-mandatory-prefix-") as scratch, ThreadPoolExecutor(max_workers=2) as pool:
        def replay(dialect):
            rows = []
            for arm in ARMS:
                cases = [case for (_, group), (_, case, _, _) in episodes.items()
                         if group == arm and case.bundle.dialect == dialect]
                batch = dialect_replay(Path(scratch) / f"{dialect}-{arm}", dialect, cases,
                                       (RETRY_MENU_BUNDLE_MINIMUM,), response_timeout=45)
                rows.extend((arm, record) for record in batch)
            return rows

        rows = [entry for batch in pool.map(replay, DIALECTS) for entry in batch]
    if len(rows) != len(episodes) or {(r["episode"], arm) for arm, r in rows} != episodes.keys():
        raise ValueError("The mandatory prefix experiments have a missing arm")
    totals, replays = defaultdict(lambda: defaultdict(Counter)), defaultdict(dict)
    for arm, entry in rows:
        name = entry["episode"]
        label, case, source, historical = episodes[name, arm]
        current = evaluate(case, source, historical, arm, entry["modes"][RETRY_MENU_BUNDLE_MINIMUM])
        replays[name][arm] = current
        for group in (label, f"{label}_gap") if current["prefix_gap"] else (label,):
            counts = totals[group][arm]
            counts.update(episodes=1, settled=current["correct"], fee=current["fee"],
                          supplemental_old_fee=current["historical_fee"], full_observation=current["full_observation"],
                          old_success=case.phases[0].after in historical)
            counts[current["status"]] += 1
    for name, arms in replays.items():
        prefix = arms["stop"]["before_recovery"]
        if any(row["before_recovery"] != prefix for row in arms.values()):
            raise ValueError(f"{name} changed paid observations before the matched comparison")
    return {"summary": totals, "replays": replays}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    report = run()
    save_or_check(OUT, report, args.record)
    print(json.dumps(report["summary"]))
