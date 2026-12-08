"""Train branch ranking on old paid prefixes and validate it on frozen contracts."""

import argparse
import json
from collections import Counter, defaultdict
from itertools import chain

from campus_api import FLASH, Campus, cost
from finch_symbolic_exposure import DiagramCapacity
from financial_choice_branch_development import snapshots
from financial_choice_branch_policy import BRANCH_FEATURES, BranchOrders, branch_weights
from financial_choice_route_transfer import compile_snapshot, fit, save_or_check, training
from financial_choice_route_transfer_panel import holdout, renamed
from financial_choice_route_transfer_adaptive import OUT as PREVIOUS_ORACLE
from financial_choice_rpc_experiment import ROOT
from sqlite_financial_contract_transfer import billing

OUT = ROOT / "financial_choice_branch_transfer.json"
SOURCE = OUT.with_name(f"{OUT.stem}_source.json")
INPUT = OUT.with_name(f"{OUT.stem}_model_input.json")
RULES = OUT.with_name(f"{OUT.stem}_rules.json")
REPLIES = ROOT / f"{OUT.stem}_model_replies"
STRUCTURE = (2, 0, 3, 3, 5, 2, -2, 1)
LIMITS = (1, 2, 4)


def preparation():
    pairs, counts = [], Counter()
    for snapshot in chain(training(), snapshots()):
        try:
            planner = compile_snapshot(snapshot)
            _, fixed, _, _ = planner.plan(snapshot.offers, snapshot.caps, snapshot.rates)
            tree = BranchOrders(planner, snapshot.offers, snapshot.caps, snapshot.rates, fixed)
            best, _ = tree.search()
            if best is None:
                counts["no_improvement"] += 1
                continue
            better = tree.features(best.first, best.condition)
            compared = 0
            alternatives = sorted(tree.candidates, key=lambda p: (p[0] != best.first, p[0].fee, p[0].name, p[1]))
            for order in alternatives:
                worse = tree.features(*order)
                if worse == better:
                    continue
                rival = tree.verify(*order)
                if rival is not None and (rival.coverage, -rival.cost) >= (best.coverage, -best.cost):
                    continue
                pairs.append(dict(origin=snapshot.name, family=snapshot.family, better=better, worse=worse,
                                  retains=rival is not None,
                                  coverage=(round((best.coverage - rival.coverage) / planner.worlds, 6)
                                            if rival is not None else None),
                                  cost=(round((rival.cost - best.cost) / planner.worlds, 6)
                                        if rival is not None else None)))
                compared += 1
                if compared == 3:
                    break
            counts[snapshot.family] += 1
        except DiagramCapacity:
            counts["capacity"] += 1
    if not pairs:
        raise ValueError("No training contrasts for contingent evidence")
    return {"source_counts": dict(counts), "contrasts": pairs}


def prompts(source):
    intro = (
        "Learn a portable shortlist ranker for an agent harness buying decision evidence. It chooses the first aggregate "
        "offer and one Boolean fact revealed by that offer as a possible branch condition. Each branch then gets its "
        "best independently certified second purchase or stops; the verifier requires every success of the proved fixed "
        "policy to be retained. The objective is larger compatible-world coverage first and cheaper expenditure second. "
        "Only the top 2 (first offer, fact) candidates get verified. Higher score means earlier verification. "
        "Score is a linear combination of these normalized public features: first_weight (tier weight in first offer), "
        "first_scope (share of unknown facts), guard_weight (tier relevance of tested fact), guard_mandatory (0 or 1), "
        "followup_change (how much the tested fact changes follow-up relevance), followup_opportunity (max follow-up relevance), "
        "first_cost (price fraction), affordable_followups (share of other offers still available). "
        "Respond with one JSON object assigning each of " + json.dumps(BRANCH_FEATURES)
        + " one integer between -8 and 8. No prose."
    )
    rows = [[r[k] for k in ("better", "worse", "retains", "coverage", "cost")] for r in source["contrasts"]]
    return {"flash_prior": intro, "flash_from_traces": intro + " Development paid-prefix contrasts "
            "[better vector, worse vector, worse retains, relative coverage gain, relative fee saving]: "
            + json.dumps(rows, separators=(",", ":"))}


def rules(with_model):
    fitted = fit(billing.load(SOURCE)["contrasts"])
    learned = {"structure": STRUCTURE, "fit_from_traces": fitted}
    cost_total = 0.0
    if with_model:
        for label in billing.load(INPUT):
            reply = billing.load(REPLIES / f"{label}.json")
            learned[label] = branch_weights(json.loads(reply["text"]))
            use = reply["usage"]
            cost_total += cost(use["prompt_tokens"], use["completion_tokens"], FLASH)
    return learned, cost_total


def compare(snapshot, rankers):
    arms = {"complete": (None, None)}
    arms.update({f"{name}/{limit}": (limit, weights)
                 for name, weights in rankers.items() for limit in LIMITS})
    outputs = {}
    for name, (limit, weights) in arms.items():
        planner = compile_snapshot(snapshot)
        _, fixed, _, _ = planner.plan(snapshot.offers, snapshot.caps, snapshot.rates)
        fixed_nodes = len(planner.diagram.nodes) - 2
        branch = BranchOrders(planner, snapshot.offers, snapshot.caps, snapshot.rates, fixed)
        strategy, checked = branch.search(limit, weights)
        if name == "complete":
            outputs["fixed"] = dict(coverage=branch.fixed_support, fee=branch.fixed_cost, nodes=fixed_nodes, checked=0,
                                    plan={"fixed": tuple(p.name for p in fixed)})
        outputs[name] = dict(coverage=strategy.coverage if strategy else branch.fixed_support,
                             fee=strategy.cost if strategy else branch.fixed_cost, nodes=len(planner.diagram.nodes) - 2,
                             checked=checked, plan=strategy.description if strategy else {"fixed": tuple(p.name for p in fixed)})
    return planner.worlds, outputs


def run(rankers):
    loose = billing.load(PREVIOUS_ORACLE)["layouts"]
    results, totals = {}, defaultdict(lambda: defaultdict(Counter))
    for snapshot in holdout():
        worlds, rows = compare(snapshot, rankers)
        aliases, aliased = compare(renamed(snapshot), rankers)
        if worlds != aliases or any((entry["coverage"], entry["fee"]) != (aliased[name]["coverage"], aliased[name]["fee"])
                                    for name, entry in rows.items()):
            raise ValueError(f"Equivalent evidence labels changed {snapshot.name}")
        upper = loose[snapshot.name]
        if (-rows["complete"]["coverage"], rows["complete"]["fee"]) < (-upper["adaptive_coverage"], upper["adaptive_fee"]):
            raise ValueError("A strong fixed-policy retention constraint exceeded the weaker bound")
        results[snapshot.name] = {"worlds": worlds, "arms": rows}
        for name, row in rows.items():
            if row["coverage"] < rows["fixed"]["coverage"]:
                raise ValueError("A tested arm lost fixed-policy coverage")
            if name != "fixed" and (-row["coverage"], row["fee"]) < (-rows["complete"]["coverage"], rows["complete"]["fee"]):
                raise ValueError("A branch shortlist exceeded the exhaustive contingent oracle")
            counts = totals[snapshot.family][name]
            counts.update(layouts=1, coverage=row["coverage"] / worlds, fees=row["fee"] / worlds,
                          nodes=row["nodes"], checked=row["checked"], branches="condition" in row["plan"],
                          exact=(row["coverage"], row["fee"]) == (rows["complete"]["coverage"], rows["complete"]["fee"]))
    return {"families": totals, "layout_results": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--prepare", action="store_true")
    modes.add_argument("--live", action="store_true")
    modes.add_argument("--record", action="store_true")
    parser.add_argument("--deterministic", action="store_true")
    args = parser.parse_args()
    if args.prepare:
        source = preparation()
        save_or_check(SOURCE, source, True)
        save_or_check(INPUT, prompts(source), True)
        print(json.dumps({"contrasts": len(source["contrasts"]), "counts": source["source_counts"]}))
    elif args.live:
        client = None
        REPLIES.mkdir(exist_ok=True)
        for label, prompt in billing.load(INPUT).items():
            path = REPLIES / f"{label}.json"
            if not path.exists():
                if client is None:
                    client = Campus(FLASH)
                billing.save(path, client.complete(prompt, f"branch-transfer-{label}", limit=512))
    else:
        policies, price = rules(not args.deterministic)
        report = run(policies)
        report["estimated_rmb"] = price
        output = OUT.with_name(f"{OUT.stem}_deterministic.json") if args.deterministic else OUT
        save_or_check(output, report, args.record)
        if not args.deterministic:
            save_or_check(RULES, {name: dict(zip(BRANCH_FEATURES, weights, strict=True))
                                  for name, weights in policies.items()}, args.record)
        total = defaultdict(Counter)
        for family in report["families"].values():
            for name, summary in family.items():
                total[name].update(summary)
        print(json.dumps({k: v for k, v in total.items() if k in ("fixed", "complete") or k.endswith("/2")}))
