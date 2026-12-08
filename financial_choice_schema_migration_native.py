"""Signed counterfactuals for historical commitments under changed field meanings."""

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory

from financial_choice_budget_reference_experiment import bundle_for
from financial_choice_catalog_shocks_verify import Worlds
from financial_choice_counterfactual_prefix_native import counterfactual_worlds
from financial_choice_market import Product
from financial_choice_proof import UNKNOWN, Alternative, Quote, Tier
from financial_choice_retry import RETRY_MENU_BUNDLE_MINIMUM
from financial_choice_retry_experiment import Episode, Phase, dialect_replay
from financial_choice_route_transfer import save_or_check
from financial_choice_route_transfer_panel import Snapshot
from financial_choice_rpc_experiment import ROOT
from financial_choice_supplier import DIALECTS
from financial_choice_wide_catalogue import exhaustive_worlds, unobserved

OUT = ROOT / "financial_choice_schema_migration_native.json"
ARMS = "legacy", "version", "universal", "signed_bridge"


@dataclass(frozen=True)
class Scenario:
    name: str
    old: Quote
    new: Quote
    historical_product: str | None
    prefix: tuple[str, ...]
    translation: dict
    current_products: tuple[str, ...]
    truth: tuple[int, ...]
    cap: int

    @property
    def source(self):
        return (("old-available", "aggregate", (self.historical_product,), 1),) if self.historical_product else ()

    @property
    def old_history(self):
        return {"cap": int(self.historical_product is not None), "prefix": list(self.prefix),
                "policies": [{"fixed": ["old-available"] if self.historical_product else []}]}


def offer(name, roles, rule, schema):
    return Quote(name, roles, 20, (Alternative("claim", 2, (Tier(3, len(rule),
                 tuple(int(role in rule) for role in roles)),)),), evidence_schema=schema)


def identity(quote):
    return {role: ((role, True),) for role in quote.required}


def scenarios():
    basics = ("x", "y", "anchor")
    source = offer("price-rule", basics, ("x",), "v1")
    revised = offer("price-rule", basics, ("y",), "v1")
    yield Scenario("terms-missing", source, revised, "x", (), identity(source), ("x",), (0, 1, 0), 1)
    yield Scenario("terms-restored", source, revised, "x", (), identity(source), ("x", "y"), (0, 1, 0), 2)
    old = offer("conditional", basics, ("x", "y"), "v1")
    flip = replace(old, evidence_schema="v2-flipped")
    inverted = {**identity(old), "x": (("x", False),)}
    yield Scenario("polarity-missing", old, flip, None, ("x",), inverted, ("x",), (1, 1, 0), 1)
    yield Scenario("polarity-restored", old, flip, None, ("x",), inverted, ("x", "y"), (1, 1, 0), 2)
    renamed = offer("conditional", ("b", "c", "anchor"), ("b", "c"), "v2-renamed")
    alias = {"x": (("b", True),), "y": (("c", True),), "anchor": (("anchor", True),)}
    yield Scenario("alias", old, renamed, None, ("x",), alias, ("b",), (0, 1, 0), 1)
    yield Scenario("alias-archive", old, renamed, "x", (), alias, ("b",), (0, 1, 0), 1)
    divided = offer("conditional", ("b", "c", "y", "anchor"), ("b", "c", "y"), "v2-split")
    split = {"x": (("b", True), ("c", True)), "y": (("y", True),), "anchor": (("anchor", True),)}
    yield Scenario("split", old, divided, None, ("x",), split, ("b", "c", "y"), (1, 0, 1, 0), 2)
    yield Scenario("split-missing", old, divided, None, ("x",), split, ("b",), (1, 0, 1, 0), 2)
    yield Scenario("stable", old, old, None, ("x",), identity(old), ("x",), (0, 1, 0), 1)


def legacy_scope(scenario):
    return {role: clauses[0][0] for role, clauses in scenario.translation.items()}


def episode(scenario, arm, dialect):
    h = {**scenario.old_history, "counterfactual_prefix": True, "screen_exact": True}
    current = job_catalogue(scenario)
    if arm == "legacy":
        columns = legacy_scope(scenario)
        h["prefix"] = [columns[role] for role in h["prefix"]]
        initial = tuple((name, kind, tuple(columns[r] for r in roles), fee) for name, kind, roles, fee in scenario.source)
    else:
        h["source_quote"] = scenario.old.body
        h["source_catalogue"] = scenario.source
        if arm == "signed_bridge":
            h["role_bridge"] = scenario.translation
        elif arm == "universal":
            h["universal_semantics"] = True
        initial = current
    return Episode(scenario.name, bundle_for(scenario.new, dialect), scenario.name, {"anchor": 5},
                   scenario.new.actions, scenario.cap, 0,
                   (Phase("settle", scenario.cap, current, (1,) * len(scenario.truth), scenario.truth,
                          coverage={"anchor": 5}),),
                   defer_aggregate=True, catalogue_history=h, initial_catalogue=initial)


def snapshot(quote, products, cap, observed):
    return Snapshot(quote.name, "scenario", quote, quote.actions,
                    tuple(observed.get(role, UNKNOWN) for role in quote.required), {},
                    tuple(Product(*row) for row in products), (cap,) * 3)


def true_target(scenario, worlds, old):
    result = 0
    for i, world in enumerate(worlds.worlds):
        current = dict(zip(scenario.new.required, world, strict=True))
        projection = tuple(int(all(bool(current[role]) == positive for role, positive in scenario.translation[name]))
                           for name in scenario.old.required)
        if projection in old:
            result |= 1 << i
    return result


def audit(scenario, run, arm, original):
    job = run["chain"][-1]
    trace = job.get("bundle_symbolic", {})
    migration = trace.get("migration", {})
    state = migration.get("status")
    paid_rows = job["verification_debits"]
    paid = {role for role, _, _ in paid_rows}
    observed = {r: value for r, value in zip(scenario.new.required, scenario.truth, strict=True) if r in paid}
    cap = scenario.cap - sum(fee for _, _, fee in paid_rows)
    current = snapshot(scenario.new, job_catalogue(scenario), cap, observed)
    table = Worlds(current)
    protected = true_target(scenario, table, original)
    target = table.all if arm == "universal" and scenario.name != "stable" else protected
    feasible = exhaustive_worlds(table, current.offers, cap, target, unobserved(current))
    dropped = 0
    if state == "certified":
        achieved, fee = table.check_plan(current.offers, migration["policy"], cap)
        dropped = (protected & ~achieved).bit_count()
        if arm != "legacy" and (dropped or (achieved.bit_count(), fee) != feasible
                                or trace["protected"] != target.bit_count() or target & ~achieved):
            raise ValueError(f"{scenario.name} did not preserve and optimize the original signed promise")
    if arm == "signed_bridge":
        if state != ("certified" if feasible is not None else "infeasible") or trace.get("historical_semantics") != "signed_bridge":
            raise ValueError(f"{scenario.name} failed to evaluate a signed semantic bridge")
        if state == "certified" and not run["correct"]:
            raise ValueError(f"{scenario.name} never executed its certified historical success")
    if arm == "universal" and scenario.name != "stable":
        if state != ("certified" if feasible is not None else "infeasible") or trace.get("historical_semantics") != "universal":
            raise ValueError(f"{scenario.name} changed the observation-independent fallback guarantee")
        if (state == "certified") != bool(run["correct"]):
            raise ValueError(f"{scenario.name} did not follow its universal proof")
    if arm == "version":
        if scenario.name != "stable" and (state != "semantic_mismatch" or job["purchases"] or run["correct"]):
            raise ValueError("Unbridged historical semantics were used for an effect")
        if scenario.name == "stable" and (state != "certified" or not run["correct"]):
            raise ValueError("Version checking blocked an unchanged historical contract")
    return {"state": state, "settled": run["correct"], "fee": run["total_fee"], "dropped": dropped,
            "protected": protected.bit_count(), "feasible": feasible is not None}


def job_catalogue(scenario):
    return tuple((f"current-{role}", "aggregate", (role,), 1) for role in scenario.current_products)


def run():
    designs = {case.name: case for case in scenarios()}
    histories = {name: counterfactual_worlds(snapshot(case.old, case.source, case.old_history["cap"], {}),
                                             case.old_history) for name, case in designs.items()}
    with TemporaryDirectory(prefix="signed-schema-migration-") as storage, ThreadPoolExecutor(max_workers=2) as pool:
        def replay(dialect):
            rows = []
            for arm in ARMS:
                cases = [episode(case, arm, dialect) for case in designs.values()]
                trial = dialect_replay(Path(storage) / f"{dialect}-{arm}", dialect, cases,
                                       (RETRY_MENU_BUNDLE_MINIMUM,), response_timeout=45)
                rows.extend((dialect, arm, row) for row in trial)
            return rows

        signed = [candidate for batch in pool.map(replay, DIALECTS) for candidate in batch]
    if len(signed) != len(designs) * len(ARMS) * len(DIALECTS):
        raise ValueError("The signed semantics panel skipped an intervention")
    totals, reports = defaultdict(Counter), {}
    for dialect, arm, row in signed:
        name = row["episode"]
        result = audit(designs[name], row["modes"][RETRY_MENU_BUNDLE_MINIMUM], arm, histories[name])
        counts = totals[arm]
        counts.update(cases=1, settled=result["settled"], fee=result["fee"],
                      false_certificate=result["state"] == "certified" and result["dropped"] > 0,
                      dropped=result["dropped"])
        counts[result["state"]] += 1
        reports[f"{name}-{dialect}-{arm}"] = result
    return {"summary": totals, "replays": reports}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    report = run()
    save_or_check(OUT, report, args.record)
    print(json.dumps(report["summary"]))
