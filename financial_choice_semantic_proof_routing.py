"""Select the order of exact proofs from prior contract versions."""

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from itertools import combinations
from pathlib import Path
from random import Random
from statistics import median
from tempfile import TemporaryDirectory
from time import process_time_ns

from financial_choice_market import Product
from financial_choice_proof import Alternative, Quote, Tier
from financial_choice_retry import RETRY_MENU_BUNDLE_MINIMUM
from financial_choice_retry_experiment import dialect_replay
from financial_choice_route_transfer import save_or_check
from financial_choice_rpc_experiment import ROOT
from financial_choice_semantic_purchase import SemanticProbe
from financial_choice_semantic_tree import certify_unqueried, semantic_tree
from financial_choice_semantic_tree_native import audit, ep, fixture
from financial_choice_semantic_tree_transfer import experiment, portfolio_problem
from financial_choice_supplier import DIALECTS

OUT = ROOT / "financial_choice_semantic_proof_routing.json"
STRESS_OUT = OUT.with_name(f"{OUT.stem}_stress.json")
NATIVE_OUT = OUT.with_name(f"{OUT.stem}_native.json")
DOUBLE_OUT = OUT.with_name(f"{OUT.stem}_double_holdout.json")
REUSE_OUT = OUT.with_name(f"{OUT.stem}_version_reuse.json")
# Each row describes a different synthetic quote family. All catalogue revisions stay with it.
FAMILIES = {
    "receivables": ("abcd", ((3, 4, (1, 1, 1, 1, 0), ""),)),
    "trade-credit": ("abcd", ((2, 4, (1, 1, 1, 1, 0), ""), (6, 3, (1, 1, 1, 1, 0), "ac"))),
    "margin": ("abcde", ((3, 4, (1, 1, 1, 1, 0, 0), "abcde"),)),
    "collateral": ("abcdef", ((2, 4, (1, 1, 1, 1, 1, 1, 0), "abcd"), (7, 5, (1, 1, 1, 1, 1, 1, 0), "ef"))),
    "returns": ("abcde", ((2, 3, (2, 1, 1, 1, 0, 0), "c"), (5, 4, (1, 1, 1, 1, 1, 0), "de"))),
    "reserve": ("abcd", ((3, 5, (1, 2, 1, 1, 0), "abd"),)),
    "discount": ("abcde", ((2, 5, (1, 1, 1, 1, 1, 0), ""), (6, 5, (2, 1, 0, 1, 1, 0), "be"))),
    "settlement": ("abcdef", ((2, 6, (1, 1, 1, 1, 1, 1, 0), ""), (5, 5, (1, 0, 1, 1, 1, 1, 0), "cd"))),
}


def versions(*, stress=False):
    for family, (fields, tiers) in FAMILIES.items():
        quote = Quote(family, (*fields, "anchor"), 20, (Alternative("claim", 2, tuple(
            Tier(price, floor, weights, tuple(required)) for price, floor, weights, required in tiers
        )),), evidence_schema="current-v2")
        for index in range(6):
            rng = Random(f"proof-routing-v1:{family}:{index}")
            labels = tuple(rng.sample(fields, len(fields)))
            split = (len(labels) + 1) // 2
            left, right = labels[:split], labels[split:]
            fee = rng.randint(1, 2)
            base_cash = 3 + index % 3
            scopes = {"".join(sorted(cell)): fee + index % 2 for cell in (left, right)}
            extra = [("".join(group), rng.randint(1, 4)) for width in (1, 2, 3) for group in combinations(fields, width)]
            for group, price in rng.sample(extra, index + 1):
                scopes.setdefault(group, price)
            probes = [
                ("group", fee, ("0",) * split + ("1",) * (len(labels) - split)),
                ("alternating", 1, tuple(str(i % 2) for i in range(len(labels)))),
                ("vendor-window", 1 + index % 2, ("01",) + tuple(str((i // 2) % 2) for i in range(1, len(labels)))),
            ]
            original = fixture(f"{family}-{index}-original", tuple(scopes.items()), probes, base_cash, fields,
                               hypotheses=labels, horizon=1 + index % 3, pricing=quote)
            if stress:
                price = 2 + index % 2
                exclusive = fixture(original.name, tuple(("".join(group), price) for group in (left, right)),
                                    [(name, 1, branches) for name, _, branches in probes], price + 1, fields,
                                    hypotheses=labels, horizon=original.horizon, pricing=quote)
                fee_shock = {name: {**details, "fee": 2} for name, details in exclusive.probes.items()}
                yield family, "split-products", replace(exclusive, name=f"{family}-{index}-split-products")
                yield family, "split-fee-shock", replace(exclusive, name=f"{family}-{index}-split-fee-shock", probes=fee_shock)
                continue
            repriced = tuple((name, kind, roles, value + (i % 2 == 0))
                             for i, (name, kind, roles, value) in enumerate(original.offers))
            higher_fees = {name: {**details, "fee": details["fee"] + 1} for name, details in original.probes.items()}
            large = ("record-shared", "aggregate", tuple(fields), base_cash - index % 2)
            for revision, scenario in (
                ("original", original),
                ("evidence-fee", replace(original, offers=repriced)),
                ("probe-fee", replace(original, probes=higher_fees)),
                ("withdrawal", replace(original, offers=original.offers[1:])),
                ("shared-product", replace(original, offers=(*original.offers, large))),
            ):
                yield family, revision, replace(scenario, name=f"{family}-{index}-{revision}")


def features(case, probes):
    """Only use public input before either proof runs."""
    names, depth, cash, offers = case.hypothesis, case.horizon, case.cash, case.offers
    views = [(probe.fee, probe.possible(False, names), probe.possible(True, names))
             for probe in probes.values() if probe.fee <= cash]
    splits = [(low, high) for _, low, high in views if low != names and high != names]
    cash_after_probe = cash - min((fee for fee, _, _ in views), default=cash + 1)
    payable = [set(roles) for _, _, roles, fee in offers if fee <= cash]
    remaining = [set(roles) for _, _, roles, fee in offers if fee <= cash_after_probe]
    return {
        "depth": depth, "cash": cash, "candidates": len(names), "eligible_probes": len(splits),
        "first_groups": len({frozenset(group) for pair in splits for group in pair}),
        "overlap": sum(len(set(low) & set(high)) for low, high in splits),
        "post_query_cash": cash_after_probe, "offers": len(payable), "post_query_offers": len(remaining),
        "post_query_roles": len(set().union(*remaining)), "fields": len(case.fields),
        "largest_current_scope": max(map(len, payable), default=0),
        "largest_post_query_scope": max(map(len, remaining), default=0),
    }


def measure(family, revision, case):
    frontier, retained, terminal_points, probes, world_count, portfolios = experiment(case)
    target = frontier[0] if frontier else None
    plain, screened = portfolios(), portfolios()
    names, depth, cash = case.hypothesis, case.horizon, case.cash
    args = probes, names, (), cash, depth, world_count
    exact, _ = semantic_tree(*args, plain)
    proved, direct = certify_unqueried(probes, names, cash, depth, world_count, screened)
    screened_plan = direct[-1] if proved else semantic_tree(*args, screened)[0]
    for plan in (exact, screened_plan):
        quality = (plan.coverage, plan.cost) if plan is not None else None
        if quality != target:
            raise ValueError(f"Incorrect proof for {case.name}")
    direct_frontier = terminal_points(retained(names), cash)
    return {
        "family": family, "revision": revision, "proof": target, "helpful_query": exact is not None and exact.probe is not None,
        "direct": direct_frontier[0] if direct_frontier else None, "certified_by_screen": proved,
        "features": features(case, probes),
        "exact": plain.cache_info().misses, "screen": screened.cache_info().misses,
    }


def assess(rule, row):
    if type(rule) is str:
        return rule
    value = row["features"][rule[0]]
    return assess(rule[2] if value <= rule[1] else rule[3], row)


def choices(rows):
    for key in next(iter(rows))["features"]:
        levels = sorted({row["features"][key] for row in rows})
        yield from ((key, cut) for cut in levels[:-1])


def fit(rows, depth):
    terminal = min((sum(r[label] for r in rows), label) for label in ("exact", "screen"))
    incumbent = terminal[0], 0, terminal[1]
    if depth == 0:
        return incumbent
    for key, cut in choices(rows):
        low = [row for row in rows if row["features"][key] <= cut]
        high = [row for row in rows if row["features"][key] > cut]
        a, b = fit(low, depth - 1), fit(high, depth - 1)
        option = a[0] + b[0], 1 + a[1] + b[1], (key, cut, a[2], b[2])
        if option[:2] < incumbent[:2]:
            incumbent = option
    return incumbent


def structure(row):
    values = row["features"]
    # Estimate whether the singleton upper bound is cheaper than the likely first layer.
    return "screen" if values["depth"] > 1 and values["first_groups"] >= values["candidates"] else "exact"


def evaluate(panel):
    totals, folds = defaultdict(Counter), {}
    for family in FAMILIES:
        train = [row for row in panel.values() if row["family"] != family]
        test = {name: row for name, row in panel.items() if row["family"] == family}
        rules = {f"learned_{depth}": fit(train, depth)[2] for depth in (1, 2)}
        table = defaultdict(Counter)
        for row in test.values():
            picked = {"always_exact": "exact", "always_screen": "screen", "structure": structure(row),
                      "hindsight": min((row[arm], arm) for arm in ("exact", "screen"))[1]}
            picked.update({label: assess(rule, row) for label, rule in rules.items()})
            for label, choice in picked.items():
                table[label].update(cases=1, checks=row[choice], proof_regressions=0, screen=int(choice == "screen"),
                                    slower_than_exact=int(row[choice] > row["exact"]))
            row["chosen"] = picked
        folds[family] = {"rules": rules, "counts": table}
        for name, counts in table.items():
            totals[name].update(counts)
    return {"summary": totals, "family_folds": folds, "cases": panel,
            "useful_query_cases": sum(row["helpful_query"] for row in panel.values())}


def run():
    return evaluate({case.name: measure(family, version, case) for family, version, case in versions()})


def stress_test(panel):
    proven, result = Counter(), {}
    gates = {family: info["rules"]["learned_2"] for family, info in panel["family_folds"].items()}
    for family, version, case in versions(stress=True):
        row = measure(family, version, case)
        trigger = assess(gates[family], row)
        proven.update(cases=1, useful_query=row["helpful_query"], feasible=row["proof"] is not None,
                      exact=row["exact"], screen=row["screen"], learned=row[trigger], learned_screen=trigger == "screen")
        result[case.name] = row
    return {"summary": proven, "cases": result}


def double_holdout(panel):
    """Hold out both the underlying contract family and the type of change."""
    rows = tuple(panel["cases"].values())
    revisions = sorted({row["revision"] for row in rows})
    totals, by_revision = defaultdict(Counter), defaultdict(lambda: defaultdict(Counter))
    for family in FAMILIES:
        for revision in revisions:
            train = [row for row in rows if row["family"] != family and row["revision"] != revision]
            test = [row for row in rows if row["family"] == family and row["revision"] == revision]
            fitted = fit(train, 2)[2]
            for row in test:
                selected = {"exact": "exact", "screen": "screen", "learned": assess(fitted, row), "structure": structure(row)}
                for method, tactic in selected.items():
                    update = {"cases": 1, "checks": row[tactic], "screen": int(tactic == "screen")}
                    by_revision[revision][method].update(update)
                    totals[method].update(update)
    return {"summary": totals, "by_revision": by_revision}


def signed(panel):
    """Compare settled action and paid evidence on matched signed paths."""
    # One in six source contracts per family, retaining all five revisions. Add every stress pair for that contract.
    scenarios = [(family, case) for cases in (versions(), versions(stress=True)) for family, _, case in cases
                 if case.name.removeprefix(f"{family}-").startswith("2-")]
    gates = {family: info["rules"]["learned_2"] for family, info in panel["family_folds"].items()}
    with TemporaryDirectory(prefix="signed-proof-routing-") as scratch, ThreadPoolExecutor(max_workers=2) as pool:
        def replay(dialect):
            episodes = []
            for i, (family, trial) in enumerate(scenarios):
                actual = trial.hypothesis[i % len(trial.hypothesis)]
                answers = {name: p["answers"][actual][0] for name, p in trial.probes.items()}
                row, old, bridges = ep(trial, actual, answers, dialect, "tree")
                probes = {name: SemanticProbe(name, probe["fee"], {key: frozenset(bits) for key, bits in probe["answers"].items()})
                          for name, probe in trial.probes.items()}
                enabled = assess(gates[family], {"features": features(trial, probes)}) == "screen"
                for arm, screen in (("exact", False), ("screen", True), ("learned", enabled)):
                    history = row.catalogue_history
                    semantic = {**history["semantic_uncertainty"], "proof_screen": True} if screen else history["semantic_uncertainty"]
                    episode = replace(row, name=f"{row.name}-{arm}", catalogue_history={**history, "semantic_uncertainty": semantic})
                    episodes.append((trial, episode, old, bridges, arm))
            report = dialect_replay(Path(scratch) / dialect, dialect, [row for _, row, _, _, _ in episodes],
                                    (RETRY_MENU_BUNDLE_MINIMUM,), response_timeout=45)
            counts, records, baseline = defaultdict(Counter), {}, {}
            for (trial, row, old, bridges, arm), receipt in zip(episodes, report, strict=True):
                if receipt["episode"] != row.name:
                    raise ValueError("A signed proof was assigned to a different contract")
                trace = receipt["modes"][RETRY_MENU_BUNDLE_MINIMUM]
                result = audit(trial, "tree", row, old, bridges, trace)
                leaf = trace["chain"][-1]
                decision = leaf["bundle_symbolic"]["semantic_decision"]
                observation = leaf["posted_action"], leaf["purchases"], leaf["semantic_observations"], result["fee"]
                if arm == "exact":
                    baseline[trial.name] = observation
                elif observation != baseline[trial.name]:
                    raise ValueError(f"Proof routing changed the payments or settlement for {row.name}")
                metrics = {"cases": 1, "settled": result["settled"], "fee": result["fee"],
                           "query_fee": result["query_fee"], "planning_runs": result["plan_runs"],
                           "searched_states": decision["search_states"], "screen_certified": int(decision.get("proof_screen") == "certified")}
                counts[arm].update(metrics)
                records[row.name] = metrics
            return dialect, {"summary": counts, "cases": records}

        result = dict(pool.map(replay, DIALECTS))
    first, second = DIALECTS
    if result[first] != result[second]:
        raise ValueError("The proof routing result depends on the tool dialect")
    return {"summary": {dialect: row["summary"] for dialect, row in result.items()}, "cases": result[first]["cases"]}


def time_proofs(panel, repeats):
    """Include compilation and routing, but omit fixture construction and the referee."""
    modes = ("exact", "screen", "learned")
    cases = tuple(versions())
    totals = {mode: [0] * repeats for mode in modes}
    for index, (family, _, case) in enumerate(cases):
        actual = case.hypothesis[0]
        row, old, bridges = ep(case, actual, {name: p["answers"][actual][0] for name, p in case.probes.items()},
                               "invoice", "tree")
        offers = tuple(Product(*offer) for offer in case.offers)
        rule = panel["family_folds"][family]["rules"]["learned_2"]
        target = panel["cases"][case.name]["proof"]
        for n in range(repeats):
            offset = (index + n) % len(modes)
            for mode in (*modes[offset:], *modes[:offset]):
                start = process_time_ns()
                probes, world_count, portfolios = portfolio_problem(case, row, old, bridges, offers)
                terminal = portfolios()
                arm = assess(rule, {"features": features(case, probes)}) if mode == "learned" else mode
                proved, direct = False, None
                if arm == "screen":
                    proved, direct = certify_unqueried(probes, case.hypothesis, case.cash, case.horizon, world_count, terminal)
                plan = direct[-1] if proved else semantic_tree(
                    probes, case.hypothesis, (), case.cash, case.horizon, world_count, terminal
                )[0]
                totals[mode][n] += process_time_ns() - start
                value = [plan.coverage, plan.cost] if plan is not None else None
                if value != target:
                    raise ValueError("A timed planner returned a different objective")
    return {"cases": len(cases), "median_cpu_seconds": {mode: median(values) / 1e9 for mode, values in totals.items()},
            "samples_cpu_seconds": {mode: [elapsed / 1e9 for elapsed in values] for mode, values in totals.items()}}


def more_restrictive(source, current):
    """Check whether every current policy could run under the earlier rules at no higher cost."""
    if (current.pricing != source.pricing or current.fields != source.fields or current.historical_x != source.historical_x
            or set(current.hypothesis) != set(source.hypothesis) or current.cash > source.cash
            or current.horizon > source.horizon or current.probes.keys() - source.probes.keys()):
        return False
    for name, probe in current.probes.items():
        archived = source.probes[name]
        if probe["fee"] < archived["fee"] or probe["answers"] != archived["answers"]:
            return False
    sources = {name: (kind, frozenset(roles), fee) for name, kind, roles, fee in source.offers}
    for name, kind, roles, fee in current.offers:
        earlier = sources.get(name)
        if earlier is None or earlier[:2] != (kind, frozenset(roles)) or fee < earlier[2]:
            return False
    return True


def reuse_transfer(panel):
    """Reuse an earlier version's proven optimum as the next version's upper bound."""
    variants = {case.name: (revision, case) for _, revision, case in versions()}
    summary, cells = defaultdict(Counter), {}

    def quality(plan):
        return (-1, 0) if plan is None else (plan.coverage, -plan.cost)

    def value(p):
        return (-1, 0) if p is None else (p[0], -p[1])

    for name, (revision, case) in variants.items():
        if revision == "original":
            continue
        original = variants[name.removesuffix(revision) + "original"][1]
        for source, current, direction in ((original, case, "forward"), (case, original, "reverse")):
            source_proof = panel["cases"][source.name]["proof"]
            expected = panel["cases"][current.name]
            frontier, _, _, probes, world_count, portfolios = experiment(current)
            terminal = portfolios()
            allowed = more_restrictive(source, current)
            reused = False
            if allowed:
                plan = terminal(current.hypothesis, current.cash)[-1]
                reused = quality(plan) >= value(source_proof)
            if not reused:
                proved, direct = certify_unqueried(probes, current.hypothesis, current.cash, current.horizon, world_count, terminal)
                plan = direct[-1] if proved else semantic_tree(
                    probes, current.hypothesis, (), current.cash, current.horizon, world_count, terminal
                )[0]
            target = frontier[0] if frontier else None
            if quality(plan) != value(target) or value(target) != value(expected["proof"]):
                raise ValueError(f"Certificate reuse changed the proven target from {source.name} to {current.name}")
            metrics = dict(cases=1, admissible=int(allowed), reused=int(reused), exact=expected["exact"],
                           screen=expected["screen"], transfer=terminal.cache_info().misses)
            cells[f"{source.name}->{current.name}"] = metrics
            summary[direction].update(metrics)
            summary[f"{direction}-{revision}"].update(metrics)
    return {"summary": summary, "transitions": cells}


def check_reuse_counterexamples():
    """Fixed fees alone give no ordering across schema or tool changes."""
    query = ("group", 1, ("0", "0", "1", "1"))
    pair = fixture("transfer-pair", (("ab", 2), ("cd", 2)), (query,), 3)
    crossed = replace(pair, probes={"group": {"fee": 1, "answers": {"a": (False,), "b": (True,),
                                                                      "c": (False,), "d": (True,)}}})
    narrow = replace(pair, offers=(pair.offers[0], (pair.offers[1][0], "aggregate", ("c",), 2)))
    historical = {name: ((name, True),) for name in pair.hypothesis}
    historical["d"] = (("a", True), ("d", True))
    mapped = replace(pair, historical_x=historical)
    singles = fixture("transfer-depth", tuple((role, 2) for role in "abcd"),
                      (query, ("cross", 1, ("0", "1", "0", "1"))), 4)
    for earlier, current in ((crossed, pair), (narrow, pair), (mapped, pair), (replace(pair, cash=2), pair),
                             (replace(singles, horizon=1), singles)):
        prior, *_ = experiment(earlier)
        possible, *_ = experiment(current)
        if more_restrictive(earlier, current) or prior or not possible:
            raise ValueError("A change requiring a fresh proof was incorrectly reusable or failed to unlock a query")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--native", action="store_true")
    mode.add_argument("--stress", action="store_true")
    mode.add_argument("--double-holdout", action="store_true")
    mode.add_argument("--reuse", action="store_true")
    mode.add_argument("--time", type=int, metavar="REPEATS")
    args = parser.parse_args()
    if args.time is not None:
        if not 1 <= args.time <= 20 or args.record:
            parser.error("The timing benchmark takes 1 to 20 repeats and emits live measurements")
        print(json.dumps(time_proofs(json.loads(OUT.read_text()), args.time)))
        raise SystemExit
    if args.native or args.stress or args.double_holdout or args.reuse:
        panel = json.loads(OUT.read_text())
        if args.native:
            result, out = signed(panel), NATIVE_OUT
        elif args.stress:
            result, out = stress_test(panel), STRESS_OUT
        elif args.reuse:
            check_reuse_counterexamples()
            result, out = reuse_transfer(panel), REUSE_OUT
        else:
            result, out = double_holdout(panel), DOUBLE_OUT
    else:
        result, out = run(), OUT
    save_or_check(out, result, args.record)
    print(json.dumps({key: result[key] for key in ("summary", "useful_query_cases") if key in result}))
