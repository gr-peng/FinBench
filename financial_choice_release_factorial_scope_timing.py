"""Measure whether an early receipt can alter public action rights before a rule notice."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

from financial_choice_client import Wire
from financial_choice_release_belief import forecasts
from financial_choice_release_coverage import suite
from financial_choice_release_factorial_actor_eval import ROLLOUT_SEEDS
from financial_choice_release_factorial_actor_policy import action_menu
from financial_choice_release_factorial_bench import ROOT, RULES, billing, commitment, encode, menu, save_or_check, scope
from financial_choice_release_factorial_market import cohort, market_bounds, market_layouts, priors_from, variant
from financial_choice_release_factorial_market_eval import COMMON_OPENING
from financial_choice_release_factorial_multidate import group_cases
from financial_choice_release_factorial_serve import serve
from financial_choice_release_policy_learning import Wallet
from financial_choice_release_value import partition_queries
from financial_choice_supplier import DIALECTS, provision

OUT = ROOT / "financial_choice_release_factorial_scope_timing_controls.json"
SIGNED = OUT.with_name("financial_choice_release_factorial_scope_timing_native.json")
SCOPES = ("full", "briefed")


def rights_opportunities(case, task, published, interface, market, prior, rounds, ranking, *, examples=None):
    # A shared reference prefix gives the same public trade choices without buying a receipt.
    belief = scope(task["scope"])
    probes = {history: (before, after) for history, before, after in partition_queries(belief, menu())}
    outcomes = Counter()
    current = None

    def observe(event):
        nonlocal current
        if event["type"] == "turn":
            current = event

    def decide():
        choices = current["available_actions"]
        baseline = current["baseline_action"]
        if current["round"] < 3 and current["available_probes"]:
            wallet = Wallet(**current["wallet"])
            fee = task["fee"]
            nominal = set(action_menu(ranking, belief, current, wallet, fee))
            maximum_expansion = 0
            for history in current["available_probes"]:
                for answer, branch in zip((False, True), probes[history], strict=True):
                    legal = set(action_menu(ranking, branch, current, wallet, fee))
                    added = legal - nominal
                    maximum_expansion = max(maximum_expansion, len(added))
                    outcomes.update(answer_branches=1, branches_with_new_action=int(bool(added)),
                                    branches_with_new_action_3=int(3 in added))
                    if examples is not None and added and RULES[task["rule"]].bit(history) == answer:
                        examples.append({"round": current["round"], "history": history, "answer": answer,
                                         "no_evidence": sorted(nominal), "with_evidence": sorted(legal), "action": min(added)})
            outcomes.update(states=1, states_with_new_action=int(maximum_expansion > 0))
        return {"action": baseline if baseline in choices else choices[0]}

    result = serve(case, variant(task, rounds), published, interface, observe, decide, notice_at=3,
                   arrival_weights=prior, market_prior=market)
    if result["audited"] or result["prefix_breach"]:
        raise ValueError("The shared rights diagnostic must use the unmodified reference trade")
    return outcomes


def run_group(job):
    tasks, public, market, prior = job
    case = market_layouts()[tasks[0]["layout"]]
    releases, evidence, *_ = suite(case, ())
    ranking = forecasts(releases, evidence)
    board = {row["id"]: row for row in public["tasks"]}
    counts = Counter()
    for task, (rounds, weight) in product(tasks, market):
        block = rights_opportunities(case, task, board[task["id"]], public["interface"], market, prior, rounds, ranking)
        counts.update({key: weight * val for key, val in block.items()})
    bounds = market_bounds(case, tasks, prior, market, first_open=True)
    return {"layout": tasks[0]["layout"], "seed": tasks[0]["seed"], "fee": tasks[0]["fee"], "scope": tasks[0]["scope"],
            "rights": counts, "depths": dict(Counter(str(task["depth"]) for task in tasks)), "bounds": bounds}


def summarize(rows):
    summary = defaultdict(Counter)
    paired = defaultdict(set)
    for row in rows:
        bound = row["bounds"]
        advantage = bound["adapt"] - max(bound["best_fixed"], bound["first_open"])
        if advantage < 0:
            raise AssertionError("A simple timing policy exceeded adaptive acquisition")
        label = row["scope"]
        summary[label].update(groups=1, purchase=bound["adapt"] - bound["wait"],
                              timing=bound["adapt"] - bound["best_fixed"], beyond_both=advantage,
                              beyond_both_cases=int(advantage > 0))
        summary[label].update(row["rights"])
        paired[row["layout"], row["seed"], row["fee"]].add(label)
    if any(pair != set(SCOPES) for pair in paired.values()):
        raise ValueError("The certificate-depth comparison did not pair identical quote settings")
    return summary


def evaluate(workers):
    manifest, public = cohort(seeds=ROLLOUT_SEEDS, series="release-executor-rollout-v1", scopes=SCOPES)
    paths, dates = priors_from(manifest)
    market, prior = paths[COMMON_OPENING[0]], dates[COMMON_OPENING[1]]
    groups = group_cases(manifest["rows"])
    with ProcessPoolExecutor(max_workers=min(workers, len(groups))) as pool:
        rows = list(pool.map(run_group, ((tasks, public, market, prior) for tasks in groups)))
    return {"manifest": commitment(manifest), "condition": COMMON_OPENING, "summary": summarize(rows), "rows": rows}


def signed(report):
    manifest, public = cohort(seeds=ROLLOUT_SEEDS, series="release-executor-rollout-v1", scopes=SCOPES)
    if report["manifest"] != commitment(manifest):
        raise ValueError("The candidate menus came from a different quote cohort")
    paths, dates = priors_from(manifest)
    market, prior = paths[COMMON_OPENING[0]], dates[COMMON_OPENING[1]]
    board = {row["id"]: row for row in public["tasks"]}
    choices = sorted((row for row in report["rows"] if row["scope"] == "briefed" and row["rights"]["states_with_new_action"]),
                     key=lambda row: (-row["rights"]["states_with_new_action"], row["layout"], row["seed"], row["fee"]))
    selected = None
    for group in choices:
        case = market_layouts()[group["layout"]]
        releases, evidence, *_ = suite(case, ())
        ranking = forecasts(releases, evidence)
        cells = (task for task in manifest["rows"] if all(task[key] == group[key]
                                                         for key in ("scope", "layout", "seed", "fee")))
        for task, (rounds, _) in product(cells, market):
            examples = []
            rights_opportunities(case, task, board[task["id"]], public["interface"], market, prior, rounds, ranking, examples=examples)
            if examples:
                selected = case, task, rounds, examples[0]
                break
        if selected is not None:
            break
    if selected is None:
        raise ValueError("No actual rule realized a newly certified menu in the matched cohort")
    case, task, rounds, example = selected

    def verify(dialect):
        event, reference = None, None
        added_action_observed = False

        def observe(item):
            nonlocal event, reference
            event = item
            if event["type"] == "turn":
                reference = event["baseline_action"]

        def choose():
            nonlocal added_action_observed
            if event["round"] == example["round"] and event["type"] == "turn":
                return {"probe": example["history"]}
            if event["round"] == example["round"] and event["type"] == "receipt":
                if (event["receipt"][-2:] != [example["history"], example["answer"]]
                        or event["available_actions"] != example["with_evidence"]
                        or example["action"] in example["no_evidence"]):
                    raise ValueError("The signed receipt failed to certify the predicted new action")
                added_action_observed = True
                return {"action": example["action"]}
            choices = event["available_actions"]
            return {"action": reference if reference in choices else choices[0]}

        with TemporaryDirectory(prefix="signed-scope-timing-") as scratch:
            root = Path(scratch) / "wire"
            with Wire(root, "certified-menu-timing", dialect, provision(root), response_timeout=60) as wire:
                result = serve(case, variant(task, rounds), board[task["id"]], public["interface"], observe, choose,
                               notice_at=3, arrival_weights=prior, market_prior=market, wire=wire)
        if not added_action_observed or result["audited"] != 1 or result["prefix_breach"]:
            raise ValueError("The new action was not executed safely after the signed receipt")
        return {"dialect": dialect, "net": result["net"], "receipt_fees": result["audit_fees"]}

    with ThreadPoolExecutor(max_workers=len(DIALECTS)) as pool:
        results = list(pool.map(verify, DIALECTS))
    if len({(row["net"], row["receipt_fees"]) for row in results}) != 1:
        raise ValueError("The signed tools disagree about the new action's execution")
    return {"source": commitment(report), "task": task["id"], "layout": task["layout"], "market": rounds,
            "notice": 3, "example": example, "results": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--signed", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Use at least one worker")
    result = signed(billing.load(OUT)) if args.signed else evaluate(args.workers)
    save_or_check(SIGNED if args.signed else OUT, result, args.record)
    print(encode(result if args.signed else result["summary"]))
