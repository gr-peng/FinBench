"""Audit paid semantic policies using the two signed verification interfaces."""

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from financial_choice_budget_reference_experiment import bundle_for
from financial_choice_catalog_shocks_verify import Worlds
from financial_choice_counterfactual_prefix_native import counterfactual_worlds
from financial_choice_retry import RETRY_MENU_BUNDLE_MINIMUM
from financial_choice_retry_experiment import Episode, Phase, dialect_replay
from financial_choice_route_transfer import save_or_check
from financial_choice_rpc_experiment import ROOT
from financial_choice_schema_migration_native import Scenario, offer, snapshot, true_target
from financial_choice_supplier import DIALECTS
from financial_choice_wide_catalogue import exhaustive_worlds, unobserved

OUT = ROOT / "financial_choice_paid_semantics_native.json"
ARMS = "union", "always", "adaptive"


@dataclass(frozen=True)
class Example:
    name: str
    clause: tuple
    offers: tuple
    funding: int
    live: dict
    truth_by_schema: dict
    tests: dict


def documents():
    binary = {"b": (("b", True),), "c": (("c", True),)}
    outcomes = {"b": {"b": 0, "c": 1}, "c": {"b": 1, "c": 0}}
    test = {"review": {"fee": 1, "answers": {"b": False, "c": True}}}
    b = ("b-document", "aggregate", ("b",), 2)
    c = ("c-document", "aggregate", ("c",), 2)
    both = ("combined", "aggregate", ("b", "c"), 2)
    yield Example("query-unlocks", ("b", "c"), (b, c), 3, binary, outcomes, test)
    yield Example("query-crowds-out", ("b", "c"), (both,), 2, binary, outcomes, test)
    yield Example("one-outcome-stranded", ("b", "c"), (b,), 3, binary, outcomes, test)
    yield Example("neither-outcome-funded", ("b", "c"), (b, c), 2, binary, outcomes, test)
    yield Example("coverage-prefers-union", ("b", "c"), (b, c), 4, binary, outcomes, test)
    masked = {**binary, "joint": (("b", True), ("c", True))}
    grouped = {"b": {"b": 0, "c": 0, "y": 1}, "joint": {"b": 1, "c": 0, "y": 1}}
    yield Example("union-without-mapping", ("b", "c", "y"), (both,), 2,
                  {key: masked[key] for key in grouped}, grouped,
                  {"review": {"fee": 1, "answers": {"b": False, "joint": True}}})
    group_fields = {**binary, "joint": (("b", True), ("d", True))}
    outcomes = {
        "b": {"b": 0, "c": 1, "d": 1, "y": 1},
        "c": {"b": 1, "c": 0, "d": 1, "y": 1},
        "joint": {"b": 1, "c": 1, "d": 0, "y": 1},
    }
    tests = {
        "identify-joint": {"fee": 1, "answers": {"b": False, "c": False, "joint": True}},
        "route-class": {"fee": 1, "answers": {"b": False, "c": True, "joint": False}},
    }
    d = ("b-d-document", "aggregate", ("b", "d"), 2)
    yield Example("choose-actionable-query", ("b", "c", "d", "y"), (d, c), 3,
                  group_fields, outcomes, tests)


def make(example, actual, dialect, arm):
    new = offer("revised-price", (*example.clause, "anchor"), example.clause, "source-v2")
    # The old empty route could settle whenever its already paid x was false.
    old = offer("historic-price", ("x", "y", "anchor"), ("x", "y"), "source-v1")
    unused = next(role for role in example.clause if role != "b")
    bridges = {name: {"x": literals, "y": (("y" if "y" in example.clause else unused, True),),
                      "anchor": (("anchor", True),)} for name, literals in example.live.items()}
    truth = tuple(example.truth_by_schema[actual].get(role, 0) for role in new.required)
    history = {"cap": 0, "prefix": ["x"], "policies": [{"fixed": []}], "counterfactual_prefix": True,
               "source_quote": old.body, "source_catalogue": (),
               "semantic_uncertainty": {"bridges": bridges, "probes": example.tests, "policy": arm}}
    phase = Phase("settle", example.funding, example.offers, (1,) * len(new.required), truth,
                  coverage={"anchor": 9})
    name = f"{example.name}-{actual}"
    row = Episode(name, bundle_for(new, dialect), example.name, {"anchor": 9}, new.actions, example.funding,
                  0, (phase,), defer_aggregate=True, initial_catalogue=example.offers,
                  catalogue_history=history, semantic_truth=actual)
    return row, old, bridges


def masks_for(example, row, old, bridges):
    history = row.catalogue_history
    archive = snapshot(old, (), 0, {})
    retained = counterfactual_worlds(archive, history)
    current = snapshot(row.bundle.quote, example.offers, example.funding, {})
    worlds = Worlds(current)
    masks = {}
    for name, mapping in bridges.items():
        semantic = Scenario(example.name, old, current.quote, None, ("x",), mapping, (), (), example.funding)
        masks[name] = true_target(semantic, worlds, retained)
    return current, worlds, masks


def oracle(example, row, old, bridges, arm):
    current, worlds, masks = masks_for(example, row, old, bridges)
    cap = example.funding

    def check(names, cash):
        protected = 0
        for key in names:
            protected |= masks[key]
        plan = exhaustive_worlds(worlds, current.offers, cash, protected, unobserved(current))
        return protected, plan

    choice = "union"
    result = check(tuple(masks), cap)
    answer = None
    if arm != "union":
        probes = sorted(example.tests.items(), key=lambda item: (item[1]["fee"], item[0]))
        score = (-1, 0) if result[1] is None else (result[1][0], -result[1][1])
        for name, probe in probes:
            if probe["fee"] > cap:
                continue
            separated = {bit: check(tuple(key for key, item in probe["answers"].items() if item is bit),
                                    cap - probe["fee"]) for bit in (False, True)}
            if arm != "always":
                if any(plan is None for _, plan in separated.values()):
                    continue
                rank = (min(plan[0] for _, plan in separated.values()),
                        -max(plan[1] for _, plan in separated.values()) - probe["fee"] * len(worlds.worlds))
                if rank <= score:
                    continue
                score = rank
            choice = name
            answer = probe["answers"][row.semantic_truth]
            result = separated[answer]
            if arm == "always":
                break
    return choice, answer, result, current, worlds


def audit(example, row, old, bridges, arm, signed):
    choice, answer, (protected, optimum), current, worlds = oracle(example, row, old, bridges, arm)
    final = signed["chain"][-1]
    trace = final.get("bundle_symbolic", {})
    state = trace.get("migration", {})
    selected = trace.get("semantic_decision", {})
    fee = 0 if answer is None else example.tests[choice]["fee"]
    ledger = [] if answer is None else [[choice, 1, fee, answer]]
    if final["semantic_observations"] != ledger or final["verification_debits"]:
        raise ValueError(f"{row.name} did not pay exactly for its declared semantic evidence")
    if selected.get("decision") != choice or selected.get("answer") != answer:
        raise ValueError(f"{row.name} did not select the robust decision certified across both outcomes")
    if state.get("protected", trace.get("protected")) != protected.bit_count():
        raise ValueError(f"{row.name} changed the set required by the unresolved or paid mapping")
    if optimum is None:
        if state.get("status") != "infeasible" or final["purchases"] or signed["correct"]:
            raise ValueError(f"{row.name} spent outside a proof or retained a false contract")
    else:
        coverage, cost = worlds.check_plan(current.offers, state["policy"], example.funding - fee)
        if state["status"] != "certified" or (coverage.bit_count(), cost) != optimum or protected & ~coverage:
            raise ValueError(f"{row.name} signed an economically invalid semantic route")
        if not signed["correct"]:
            raise ValueError(f"{row.name} missed a protected settlement after proof")
    return {"choice": choice, "answer": answer, "query_fee": fee, "total_fee": signed["total_fee"],
            "settled": signed["correct"], "certified": optimum is not None, "protected": protected.bit_count(),
            "planning_runs": selected["planning_runs"]}


def run():
    programs = {(dialect, arm): [(example, *make(example, actual, dialect, arm)) for example in documents()
                                for actual in example.live] for dialect in DIALECTS for arm in ARMS}
    with TemporaryDirectory(prefix="signed-semantic-wallet-") as scratch, ThreadPoolExecutor(max_workers=2) as pool:
        def worker(dialect):
            outcomes = []
            for arm in ARMS:
                cases = programs[dialect, arm]
                records = dialect_replay(Path(scratch) / f"{dialect}-{arm}", dialect, [r for _, r, _, _ in cases],
                                         (RETRY_MENU_BUNDLE_MINIMUM,), response_timeout=45)
                if len(cases) != len(records):
                    raise ValueError("A signed semantic arm lost an episode")
                for (example, row, old, bridges), record in zip(cases, records, strict=True):
                    if record["episode"] != row.name:
                        raise ValueError("The signed semantic ledger was attributed to a different case")
                    report = audit(example, row, old, bridges, arm, record["modes"][RETRY_MENU_BUNDLE_MINIMUM])
                    outcomes.append((example.name, f"{row.name}-{dialect}-{arm}", arm, report))
            return outcomes

        rows = [r for dialect_run in pool.map(worker, DIALECTS) for r in dialect_run]
    data, totals = {}, defaultdict(lambda: defaultdict(Counter))
    for family, label, arm, row in rows:
        data[label] = row
        for group in (family, "all"):
            totals[group][arm].update(cases=1, settled=row["settled"], query_fee=row["query_fee"], fee=row["total_fee"],
                                      planning_runs=row["planning_runs"])
    return {"summary": totals, "replays": data}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    output = run()
    save_or_check(OUT, output, args.record)
    print(json.dumps(output["summary"]))
