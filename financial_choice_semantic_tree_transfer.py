"""Test min-max multistep proof search on held-out pricing rules and noisy probes."""

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from itertools import combinations
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

from financial_choice_bundle_symbolic import SymbolicBundles
from financial_choice_catalog_migration import historical_support, migrate
from financial_choice_proof import Alternative, Quote, Tier, UNKNOWN
from financial_choice_retry import RETRY_MENU_BUNDLE_MINIMUM
from financial_choice_retry_experiment import dialect_replay
from financial_choice_route_transfer import save_or_check
from financial_choice_rpc_experiment import ROOT
from financial_choice_semantic_purchase import SemanticProbe
from financial_choice_semantic_tree import certify_unqueried, semantic_tree
from financial_choice_semantic_tree_native import audit, ep, fixture, oracle, trials
from financial_choice_supplier import DIALECTS

OUT = ROOT / "financial_choice_semantic_tree_transfer.json"
NATIVE_OUT = ROOT / "financial_choice_semantic_tree_transfer_native.json"
SCREEN_OUT = ROOT / "financial_choice_semantic_tree_screen.json"
FAMILIES = "price-tier", "liquidity", "collateral", "credit"


def cases():
    combinations_by_width = [list(combinations("abcd", size)) for size in (1, 2, 3)]
    for family in FAMILIES:
        for i in range(24):
            rng = Random(f"semantic-tree-transfer-v1:{family}:{i}")
            terms = {
                "price-tier": ((2, 1, (1, 0, 0, 1, 0), ()), (7, 2, (1, 1, 1, 0, 0), ())),
                "liquidity": ((3, 3, (1, 2, 1, 0, 0), ()), (5, 1, (0, 1, 0, 1, 0), ("d",))),
                "collateral": ((2, 2, (1, 0, 1, 1, 0), ("a",)), (9, 1, (0, 1, 1, 0, 0), ("d",))),
                "credit": ((2, 1, (1, 1, 0, 0, 0), ("c",)), (11, 2, (0, 1, 1, 1, 0), ())),
            }[family]
            quote = Quote(family, (*"abcd", "anchor"), 20, tuple(
                Alternative(f"claim-{j}", 2, (Tier(*row),)) for j, row in enumerate(terms)
            ), evidence_schema="unseen-v2")
            packages = list(combinations_by_width[0]) if i % 3 == 0 else rng.sample(
                [group for rows in combinations_by_width for group in rows], rng.randrange(3, 7)
            )
            scopes = [("".join(row), rng.randint(1, 3)) for row in packages]
            names = tuple(rng.sample("abcd", 4))
            tests = (("group", 1, ("0", "0", "1", "1")), ("overlap", 1, ("0", "01", "0", "1")),
                     ("clarifier", rng.randint(1, 2), ("0", "1", "1", "0")))
            budget = 3 + i % 4
            yield fixture(f"{family}-{i:02d}", scopes, tests, budget, hypotheses=names, horizon=3, pricing=quote)


def experiment(case):
    actual = case.hypothesis[0]
    row, old, bridges = ep(case, actual, {name: test["answers"][actual][0] for name, test in case.probes.items()},
                           "invoice", "tree")
    optimum, retained, _, offers, world_frontier = oracle(case, row, old, bridges)
    probes, world_count, portfolios = portfolio_problem(case, row, old, bridges, offers)
    return optimum, retained, world_frontier, probes, world_count, portfolios


def portfolio_problem(case, row, old, bridges, offers):
    """Compile the proof problem without consulting the exhaustive reference."""
    quote = row.bundle.quote
    planner = SymbolicBundles(quote, quote.actions, (UNKNOWN,) * len(quote.required), minimum=True, max_nodes=250000)
    roots = {name: historical_support(planner, (), row.catalogue_history["policies"], 0, ("x",),
                                      actions=old.actions, counterfactual_prefix=True, source_quote=old, role_bridge=bridge)
             for name, bridge in bridges.items()}
    probes = {name: SemanticProbe(name, p["fee"], {key: frozenset(bits) for key, bits in p["answers"].items()})
              for name, p in case.probes.items()}

    def portfolios():
        @cache
        def terminal(candidates, cash, floor=None):
            union = 0
            for name in candidates:
                union = planner.diagram.unite(union, roots[name])
            reference, plan, _ = migrate(planner, offers, (cash, case.cash, case.cash), {}, union, coverage_floor=floor)
            return union, reference, plan

        return terminal

    return probes, planner.worlds, portfolios


def check(case):
    optimum, retained, world_frontier, probes, world_count, portfolios = experiment(case)
    terminal = portfolios()
    result, states = semantic_tree(probes, case.hypothesis, (), case.cash, case.horizon, world_count, terminal)
    single, _ = semantic_tree(probes, case.hypothesis, (), case.cash, 1, world_count, terminal)
    observed = (result.coverage, result.cost) if result is not None else None
    required = optimum[0] if optimum else None
    if observed != required:
        raise ValueError(f"The exact search disagreed with exhaustive policies for {case.name}")
    checks = terminal.cache_info().misses
    zero_fee = {name: SemanticProbe(name, 0, probe.answers) for name, probe in probes.items()}
    free, _ = semantic_tree(zero_fee, case.hypothesis, (), case.cash, case.horizon, world_count, terminal)
    observed_free = (free.coverage, free.cost) if free is not None else None
    no_query_frontier = world_frontier(retained(case.hypothesis), case.cash)
    direct = no_query_frontier[0] if no_query_frontier else None
    known = tuple(world_frontier(retained((name,)), case.cash) for name in case.hypothesis)
    perfect = None
    if all(known):
        floor = min(frontier[0][0] for frontier in known)
        perfect = floor, max(min(cost for coverage, cost in frontier if coverage >= floor) for frontier in known)
    ceiling = [(-1, 0) if value is None else (value[0], -value[1])
               for value in (direct, observed, observed_free, perfect)]
    if ceiling != sorted(ceiling):
        raise ValueError(f"The information or cash ablations reversed the upper bound for {case.name}")
    return {"oracle": required, "single": (single.coverage, single.cost) if single else None,
            "direct": direct, "free": observed_free, "perfect": perfect,
            "query": result.probe if result else None, "states": states, "portfolio_checks": checks}


def run():
    stats = defaultdict(Counter)
    details = {}
    for case in cases():
        row = check(case)
        details[case.name] = row
        group = stats[case.name.rsplit("-", 1)[0]]
        group.update(cases=1, feasible=row["oracle"] is not None, single_feasible=row["single"] is not None,
                     differs_from_single=row["oracle"] != row["single"], queried=row["query"] is not None,
                     free_feasible=row["free"] is not None, perfect_feasible=row["perfect"] is not None,
                     paid_improves_direct=row["oracle"] != row["direct"], free_improves_paid=row["free"] != row["oracle"],
                     perfect_improves_free=row["perfect"] != row["free"],
                     states=row["states"], portfolio_checks=row["portfolio_checks"])
    summary = sum(stats.values(), Counter())
    return {"summary": summary, "families": stats, "cases": details}


def screen_transfer():
    """Compare exact computation with and without a sufficient stopping proof."""
    totals, details = defaultdict(Counter), {}
    for panel, scenarios in (("mechanisms", trials()), ("holdout", cases())):
        for case in scenarios:
            optimum, _, _, probes, world_count, portfolios = experiment(case)
            plain, screened = portfolios(), portfolios()
            depth = min(case.horizon, len(probes))
            problem = probes, case.hypothesis, (), case.cash, depth, world_count
            exact, states = semantic_tree(*problem, plain)
            sufficient, direct = certify_unqueried(probes, case.hypothesis, case.cash, depth, world_count, screened)
            selected, visited = (direct[-1], 0) if sufficient else semantic_tree(*problem, screened)
            target = optimum[0] if optimum else None
            for plan in (exact, selected):
                value = (plan.coverage, plan.cost) if plan is not None else None
                if value != target:
                    raise ValueError(f"The stopping proof changed the full-policy objective for {case.name}")
            result = {"cases": 1, "certified_without_queries": int(sufficient), "baseline_states": states,
                      "screen_states": visited, "baseline_checks": plain.cache_info().misses,
                      "screen_checks": screened.cache_info().misses}
            totals[panel].update(result)
            details[case.name] = result
    return {"summary": totals, "cases": details}


def signed_transfer():
    """Replay one manifest-compatible answer path per catalogue and tool dialect."""
    panel = tuple(cases())
    with TemporaryDirectory(prefix="semantic-tree-transfer-") as scratch, ThreadPoolExecutor(max_workers=2) as pool:
        def replay(dialect):
            entries = []
            for index, case in enumerate(panel):
                actual = case.hypothesis[index % len(case.hypothesis)]
                answers = {}
                for name, probe in case.probes.items():
                    supported = probe["answers"][actual]
                    answers[name] = supported[(index // len(case.hypothesis)) % len(supported)]
                entries.append((case, *ep(case, actual, answers, dialect, "tree")))
            rows = dialect_replay(Path(scratch) / dialect, dialect, [r for _, r, _, _ in entries],
                                  (RETRY_MENU_BUNDLE_MINIMUM,), response_timeout=45)
            checked = {}
            for (case, row, old, bridges), receipt in zip(entries, rows, strict=True):
                if receipt["episode"] != row.name:
                    raise ValueError("The signed transfer receipt belonged to another contract")
                checked[case.name] = audit(case, "tree", row, old, bridges, receipt["modes"][RETRY_MENU_BUNDLE_MINIMUM])
            return dialect, checked

        records = dict(pool.map(replay, DIALECTS))
    first, second = DIALECTS
    if records[first] != records[second]:
        raise ValueError("The signed transfer differed across tool dialects")
    totals = {dialect: {"cases": len(rows), "settled": sum(row["settled"] for row in rows.values()),
                        "queries": sum(row["observations"] for row in rows.values()),
                        "fee": sum(row["fee"] for row in rows.values())} for dialect, rows in records.items()}
    return {"summary": totals, "cases": records[first]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--native", action="store_true")
    mode.add_argument("--screen", action="store_true")
    args = parser.parse_args()
    if args.native:
        result, path = signed_transfer(), NATIVE_OUT
    elif args.screen:
        result, path = screen_transfer(), SCREEN_OUT
    else:
        result, path = run(), OUT
    save_or_check(path, result, args.record)
    print(json.dumps(result["summary"]))
