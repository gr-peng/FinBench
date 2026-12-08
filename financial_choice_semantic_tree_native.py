"""Replay multistep semantic choices with overlapping, signed responses."""

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import cache
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

from financial_choice_budget_reference_experiment import bundle_for
from financial_choice_catalog_shocks_verify import Worlds
from financial_choice_counterfactual_prefix_native import counterfactual_worlds
from financial_choice_proof import Quote
from financial_choice_retry import RETRY_MENU_BUNDLE_MINIMUM
from financial_choice_retry_experiment import Episode, Phase, dialect_replay
from financial_choice_route_transfer import save_or_check
from financial_choice_rpc_experiment import ROOT
from financial_choice_schema_migration_native import Scenario, offer, snapshot, true_target
from financial_choice_supplier import DIALECTS

OUT = ROOT / "financial_choice_semantic_tree_native.json"
ARMS = ("union", "always", "greedy", "single", "tree")


@dataclass(frozen=True)
class Trial:
    name: str
    fields: tuple
    offers: tuple
    probes: dict
    cash: int
    hypothesis: tuple
    historical_x: dict | None = None
    horizon: int = 2
    pricing: Quote | None = None


def fixture(name, scopes, groups, cash, fields="abcd", hypotheses=None, historical_x=None, horizon=2, pricing=None):
    offered = tuple((f"record-{scope}", "aggregate", tuple(scope), fee) for scope, fee in scopes)
    probes = {name: {"fee": fee, "answers": {role: tuple(out == "1" for out in answers) for role, answers in zip(
        (hypotheses or fields), pattern, strict=True
    )}} for name, fee, pattern in groups}
    return Trial(name, tuple(fields), offered, probes, cash, tuple(hypotheses or fields), historical_x, horizon, pricing)


def trials():
    singles = (("a", 2), ("b", 2), ("c", 2), ("d", 2))
    split = (("half", 1, ("0", "0", "1", "1")), ("cross", 1, ("0", "1", "0", "1")))
    yield fixture("two-required", singles, split, 4)
    yield fixture("affordable-overlap", (("ab", 2), ("bc", 2)), (("window", 1, ("0", "01", "1")),), 3, fields="abc")
    yield fixture("overlap-stalls", (("ab", 2), ("bc", 2)), (("window", 1, ("0", "01", "01")),), 3, fields="abc")
    yield fixture("conditional-depth", singles[:3],
                  (("a-first", 1, ("0", "1", "1")), ("b-later", 1, ("1", "0", "1"))), 4, fields="abc")
    yield fixture("double-overlap", (*singles, ("bd", 2)),
                  (("left", 1, ("0", "01", "1", "1")), ("parity", 1, ("0", "1", "0", "1"))), 4)
    yield fixture("costly-decoy", singles, (("a-no-progress", 1, ("01",) * 4), *split), 4)
    yield fixture("query-not-worth-it", (*singles, ("abcd", 3)), split, 3)
    yield fixture("shared-coverage-floor", (("ade", 1), ("bc", 1), ("f", 1), ("adeg", 2)),
                  (("clarify", 1, ("0", "1")),), 4, fields="abcdefg", hypotheses="ab",
                  historical_x={"a": (("a", True),), "b": (("b", True), ("c", True), ("f", True))})


def ep(trial, actual, answers, dialect, arm):
    old = offer("historical-disclosure", ("x", "y"), ("x", "y"), "signed-v1")
    new = trial.pricing or offer("current-disclosure", (*trial.fields, "anchor"), trial.fields, "signed-v2")
    roles = trial.historical_x if trial.historical_x is not None else {name: ((name, True),) for name in trial.hypothesis}
    bridges = {name: {"x": roles[name], "y": (("anchor", True),)} for name in trial.hypothesis}
    terms = {"policy": "adaptive" if arm in ("single", "tree") else arm, "bridges": bridges,
             "probes": trial.probes, "max_queries": 1 if arm == "single" else min(trial.horizon, len(trial.probes))}
    history = {"cap": 0, "prefix": ["x"], "policies": [{"fixed": []}], "counterfactual_prefix": True,
               "source_quote": old.body, "source_catalogue": (), "semantic_uncertainty": terms}
    truth = tuple(int(role != actual) for role in new.required)
    phase = Phase("settle", trial.cash, trial.offers, (1,) * len(truth), truth, coverage={"anchor": 9})
    suffix = "".join(str(int(answer)) for answer in answers.values())
    row = Episode(f"{trial.name}-{actual}-{suffix}", bundle_for(new, dialect), trial.name, {"anchor": 9}, new.actions,
                  trial.cash, 0, (phase,), defer_aggregate=True, catalogue_history=history,
                  initial_catalogue=phase.catalog, semantic_truth={"bridge": actual, "answers": answers})
    return row, old, bridges


def pareto(points):
    best = float("inf")
    frontier = []
    for covered, fee in sorted(set(points), key=lambda value: (-value[0], value[1])):
        if fee < best:
            best = fee
            frontier.append((covered, fee))
    return tuple(frontier)


def terminal_points(worlds, offers, limit, target):
    options = [{"fixed": []}]
    for first in offers:
        if first.fee > limit:
            continue
        options.append({"fixed": [first.name]})
        seconds = [p.name for p in offers if p != first and p.fee + first.fee <= limit]
        options.extend({"fixed": [first.name, name]} for name in seconds)
        for role, low, high in product(first.roles, (None, *seconds), (None, *seconds)):
            if low != high:
                options.append({"first": first.name, "condition": role, "no": low, "yes": high})
    points = []
    for policy in options:
        scope, fee = worlds.check_plan(offers, policy, limit)
        if not target & ~scope:
            points.append((scope.bit_count(), fee))
    return pareto(points)


def oracle(trial, row, old, bridges):
    history = row.catalogue_history
    archive = counterfactual_worlds(snapshot(old, (), 0, {}), history)
    current = snapshot(row.bundle.quote, trial.offers, trial.cash, {})
    worlds = Worlds(current)
    masks = {name: true_target(Scenario(trial.name, old, current.quote, None, ("x",), bridge, (), (), trial.cash),
                               worlds, archive) for name, bridge in bridges.items()}

    def retained(candidates):
        scope = 0
        for name in candidates:
            scope |= masks[name]
        return scope

    @cache
    def terminal(target, cash):
        return terminal_points(worlds, current.offers, cash, target)

    @cache
    def search(candidates, probes, cash, depth):
        result = list(terminal(retained(candidates), cash))
        for name in probes if depth else ():
            probe = trial.probes[name]
            if probe["fee"] > cash:
                continue
            future = tuple(other for other in probes if other != name)
            options = []
            for outcome in (False, True):
                group = tuple(c for c in candidates if outcome in probe["answers"][c])
                if group:
                    options.append(search(group, future, cash - probe["fee"], depth - 1))
            for responses in product(*options):
                result.append((min(value[0] for value in responses),
                               max(value[1] for value in responses) + probe["fee"] * len(worlds.worlds)))
        return pareto(result)

    depth = history["semantic_uncertainty"]["max_queries"]
    candidates = tuple(bridges)
    return search(candidates, tuple(trial.probes), trial.cash, depth), retained, worlds, current.offers, terminal


def audit(trial, arm, row, old, bridges, signed):
    levels, retained, worlds, offers, terminal = oracle(trial, row, old, bridges)
    final = signed["chain"][-1]
    trace = final.get("bundle_symbolic", {})
    decision = trace.get("semantic_decision", {})
    verdict = trace.get("migration", {})
    observed = final["semantic_observations"]
    used, cost = set(), 0
    remaining = tuple(bridges)
    for name, lease, price, value in observed:
        if (name in used or lease != 1 or price != trial.probes[name]["fee"]
                or value != row.semantic_truth["answers"][name]):
            raise ValueError("A semantic observation was repeated, unauthenticated or mispriced")
        remaining = tuple(c for c in remaining if value in trial.probes[name]["answers"][c])
        used.add(name)
        cost += price
    signed_candidates = decision["remaining_candidates"]
    if (row.semantic_truth["bridge"] not in remaining or len(used) > row.catalogue_history[
        "semantic_uncertainty"
    ]["max_queries"] or sorted(remaining) != sorted(signed_candidates)):
        raise ValueError("The paid semantic path excluded an allowed meaning")
    target = retained(remaining)
    if verdict.get("protected", trace.get("protected")) != target.bit_count():
        raise ValueError("The proof targeted a different historical world set")
    if arm in ("single", "tree"):
        expected = {"coverage": levels[0][0], "cost": levels[0][1]} if levels else None
        if decision["worst_case"] != expected or bool(levels) != bool(signed["correct"]):
            raise ValueError(f"{trial.name} disagreed with the complete tree enumeration")
    covered, portfolio_fee = 0, 0
    if verdict["status"] == "certified":
        achieved, portfolio_fee = worlds.check_plan(offers, verdict["policy"], trial.cash - cost)
        covered = achieved.bit_count()
        if (target & ~achieved or covered != trace["covered"] or not signed["correct"]
                or (covered, portfolio_fee) not in terminal(target, trial.cash - cost)):
            raise ValueError("A purchased leaf was regressive or dominated")
    elif signed["correct"] or final["purchases"]:
        raise ValueError("An uncertified transition executed a terminal purchase")
    return {"settled": signed["correct"], "observations": len(observed), "fee": signed["total_fee"],
            "query_fee": cost, "plan_runs": decision["planning_runs"], "candidates": len(remaining),
            "covered": covered, "portfolio_cost": portfolio_fee, "oracle": levels[0] if levels else None,
            "path": [r[0] for r in observed]}


def run():
    programs = {}
    for dialect, arm in product(DIALECTS, ARMS):
        entries = []
        for trial in trials():
            for actual in trial.hypothesis:
                names = tuple(trial.probes)
                for values in product(*(trial.probes[name]["answers"][actual] for name in names)):
                    entries.append((trial, *ep(trial, actual, dict(zip(names, values, strict=True)), dialect, arm)))
        programs[dialect, arm] = entries
    with TemporaryDirectory(prefix="signed-semantic-trees-") as scratch, ThreadPoolExecutor(max_workers=2) as pool:
        def replay(dialect):
            results = []
            for arm in ARMS:
                entries = programs[dialect, arm]
                rows = dialect_replay(Path(scratch) / f"{dialect}-{arm}", dialect, [r for _, r, _, _ in entries],
                                      (RETRY_MENU_BUNDLE_MINIMUM,), response_timeout=45)
                for (trial, row, old, bridges), record in zip(entries, rows, strict=True):
                    if record["episode"] != row.name:
                        raise ValueError("A semantic path receipt was attributed to the wrong episode")
                    result = audit(trial, arm, row, old, bridges, record["modes"][RETRY_MENU_BUNDLE_MINIMUM])
                    results.append((trial.name, arm, f"{row.name}-{dialect}-{arm}", result))
            return results

        rows = [row for part in pool.map(replay, DIALECTS) for row in part]
    totals, detailed = defaultdict(lambda: defaultdict(Counter)), {}
    for family, arm, tag, result in rows:
        detailed[tag] = result
        for group in (family, "all"):
            totals[group][arm].update(cases=1, settled=result["settled"], fee=result["fee"],
                                      observations=result["observations"], query_fee=result["query_fee"],
                                      plan_runs=result["plan_runs"],
                                      paid_then_ambiguous=result["settled"] and result["observations"] > 0
                                      and result["candidates"] > 1)
    floor_trial = next(row for row in trials() if row.name == "shared-coverage-floor")
    row, old, bridges = ep(floor_trial, "a", {"clarify": False}, "invoice", "tree")
    options, retained, worlds, _, terminal = oracle(floor_trial, row, old, bridges)
    local_cost = len(worlds.worlds) + max(terminal(retained((key,)), floor_trial.cash - 1)[0][1] for key in bridges)
    if options[0] != (224, 576) or local_cost != 640:
        raise ValueError("The shared coverage floor no longer improves on branch-local lexicographic optimization")
    return {"summary": totals, "replays": detailed, "floor_witness": {"coverage": options[0][0],
                                                                   "shared_cost": options[0][1], "local_cost": local_cost}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    report = run()
    save_or_check(OUT, report, args.record)
    print(json.dumps(report["summary"]["all"]))
