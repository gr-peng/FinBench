"""Compare greedy and exact adaptive read policies on the same compatible worlds."""

import argparse
import json
from collections import Counter
from random import Random

from financial_choice_augmentation_experiment import DIAGNOSTIC
from financial_choice_exact_policy import ExactReads
from financial_choice_proof import UNKNOWN, Quote
from financial_choice_rpc_experiment import ROOT
from financial_choice_schedule import ProtectedSchedule
from sqlite_financial_contract_transfer import billing

OUT = ROOT / "financial_choice_budget_frontier.json"


def exact_curve(oracle, caps):
    results = []
    old = 0
    for cap in caps:
        worlds, fee, _, _ = oracle.best(cap)
        results.append({"cap": cap, "success": worlds.bit_count(), "fee_over_worlds": fee,
                        "lost": (old & ~worlds).bit_count(), "gained": (worlds & ~old).bit_count()})
        if worlds.bit_count() < old.bit_count():
            raise ValueError("An optimal expected-coverage policy became worse in expectation")
        old = worlds
    return results


def retention_curve(oracle, caps):
    """Find the best single higher-budget planner that preserves each lower-budget win."""
    previous = oracle.best(caps[0])[0]
    rows = []
    for cap in caps[1:]:
        optimal, optimal_fee, _, _ = oracle.best(cap)
        retained, fee, _, _ = oracle.best(cap, required=previous)
        if previous & ~retained or retained.bit_count() > optimal.bit_count():
            raise ValueError("The paired constrained optimum violated its bounds")
        rows.append({"cap": cap, "success": retained.bit_count(), "fee_over_worlds": fee,
                     "cost_premium_at_equal_coverage": fee - optimal_fee if retained.bit_count() == optimal.bit_count() else 0,
                     "coverage_price": optimal.bit_count() - retained.bit_count()})
        previous = optimal
    return rows


def staged_curve(oracle, caps, constrained):
    rows = []
    for low, high, optimum in zip(caps, caps[1:], constrained):
        reference = oracle.best(low)[0]
        spent_in_reference = 0
        totals = {"new_budget_only": [0, 0], "all_unused_budget": [0, 0]}
        for mask, spent, action in oracle.leaves(low):
            spent_in_reference += spent * mask.bit_count()
            for label, extra in (("new_budget_only", high - low), ("all_unused_budget", high - spent)):
                settled, fee = (mask, 0) if action is not None else oracle.plan(mask, extra, 0)[:2]
                totals[label][0] |= settled
                totals[label][1] += fee
        row = {"cap": high}
        for label, (settled, extra_fee) in totals.items():
            if reference & ~settled or settled.bit_count() > optimum["success"]:
                raise ValueError("A staged planner broke the paired retention bounds")
            row[label] = {"success": settled.bit_count(), "fee_over_worlds": spent_in_reference + extra_fee}
        rows.append(row)
    return rows


def greedy_curve(quote, oracle, before, rates, order, proof_limit, caps):
    results = []
    old = set()
    for cap in caps:
        done = set()
        fee = 0
        for j, truth in enumerate(oracle.worlds):
            schedule = ProtectedSchedule(quote, oracle.actions, rates, order, "isolate_branch", proof_limit)
            action = schedule.probe(before, dict(zip(quote.required, truth)).__getitem__, allowance=cap)
            fee += schedule.fee
            if action is not None:
                if action not in oracle.optimal[j]:
                    raise ValueError("The schedule certified a suboptimal signed action")
                done.add(j)
        results.append({"cap": cap, "success": len(done), "fee_over_worlds": fee,
                        "lost": len(old - done), "gained": len(done - old)})
        old = done
    return results


def run(*, with_retention=False, with_staged=False):
    fixture = billing.load(DIAGNOSTIC)
    quote = Quote.from_json(fixture["quote"])
    rates = fixture["rates"]
    order = tuple(fixture["order"])
    before = tuple(fixture["before"])
    baseline = ExactReads(quote, quote.actions, rates, before, order)
    focus = tuple(fixture["truth"][role] for role in quote.required)
    focus_curve = {cap: baseline.replay(focus, cap) for cap in (3, 4, 7, 9)}
    generator = Random(642)
    layouts = [(before, rates, order)]
    for i in range(12):
        alternative = list(order)
        generator.shuffle(alternative)
        changed_rates = {role: generator.randrange(1, 8) for role in alternative}
        revealed = list(before)
        revealed[quote.required.index(alternative[0])] = i % 2
        layouts.append((tuple(revealed), changed_rates, tuple(alternative)))
    charts = []
    for observed, prices, sequence in layouts:
        exact = ExactReads(quote, quote.actions, prices, observed, sequence)
        caps = range(1, sum(prices[role] for role in sequence if observed[exact.positions[role]] == UNKNOWN) + 1)
        charts.append({"before": observed, "rates": prices, "order": sequence, "worlds": len(exact.worlds),
                       "exact": exact_curve(exact, caps),
                       "greedy": greedy_curve(quote, exact, observed, prices, sequence, fixture["proof_limit"], caps)})
        if with_retention:
            charts[-1]["retention"] = retention_curve(exact, caps)
            if with_staged:
                charts[-1]["staged"] = staged_curve(exact, caps, charts[-1]["retention"])
    report = {}
    for mode in ("exact", "greedy"):
        totals = Counter()
        for layout in charts:
            curve = layout[mode]
            totals.update(allowance_increases=len(curve) - 1, affected_layouts=any(row["lost"] for row in curve),
                          world_losses=sum(row["lost"] for row in curve[1:]),
                          increases_with_loss=sum(row["lost"] > 0 for row in curve[1:]),
                          increases_with_net_loss=sum(row["success"] < old["success"] for old, row in zip(curve, curve[1:])))
        report[mode] = dict(totals)
    if with_retention:
        constrained = [row for layout in charts for row in layout["retention"]]
        report["retention"] = {
            "increases_with_coverage_price": sum(row["coverage_price"] > 0 for row in constrained),
            "worlds_foregone_for_retention": sum(row["coverage_price"] for row in constrained),
            "increases_with_fee_premium": sum(row["cost_premium_at_equal_coverage"] > 0 for row in constrained),
        }
    if with_staged:
        pairs = [(optimized, staged) for layout in charts
                 for optimized, staged in zip(layout["retention"], layout["staged"])]
        report["staged"] = {
            label: {"matched_coverage": sum(staged[label]["success"] == optimized["success"]
                                           for optimized, staged in pairs),
                    "coverage_gap": sum(optimized["success"] - staged[label]["success"]
                                        for optimized, staged in pairs),
                    "increases_with_premium_at_equal_coverage": sum(
                        staged[label]["success"] == optimized["success"]
                        and staged[label]["fee_over_worlds"] > optimized["fee_over_worlds"]
                        for optimized, staged in pairs)}
            for label in ("new_budget_only", "all_unused_budget")
        }
    return json.loads(json.dumps({"aggregate": report, "original_fixed_truth_exact": focus_curve, "layouts": charts}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    panels = parser.add_mutually_exclusive_group()
    panels.add_argument("--with-retention", action="store_true")
    panels.add_argument("--with-staged", action="store_true")
    args = parser.parse_args()
    result = run(with_retention=args.with_retention or args.with_staged, with_staged=args.with_staged)
    output = OUT
    if args.with_staged:
        output = OUT.with_name("financial_choice_budget_frontier_staged.json")
    elif args.with_retention:
        output = OUT.with_name("financial_choice_budget_frontier_retention.json")
    if args.record:
        billing.save(output, result)
    elif billing.load(output) != result:
        raise ValueError("The frozen exact budget frontier changed")
    print(json.dumps({key: value for key, value in result.items() if key != "layouts"}))
