"""Bound what a harness loses when the response schedule is revealed after evidence sales."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory

from financial_choice_client import Wire
from financial_choice_release_belief import forecasts
from financial_choice_release_coverage import suite
from financial_choice_release_factorial_bench import (
    EXPOSURE, LIMIT, MANIFEST, OUT as PRIMARY, PREFIX, RULES, TASKS, TRANSFER, TRANSFER_MANIFEST, TRANSFER_TASKS, WINDOW,
    fixtures, forced_purchase, scope, tape, transfer_fixtures,
)
from financial_choice_release_frontier import encode
from financial_choice_release_information_oracle import advance, releases_for
from financial_choice_release_factorial_serve import play_plan
from financial_choice_route_transfer import billing, save_or_check
from financial_choice_rpc_experiment import ROOT
from financial_choice_supplier import DIALECTS, provision
from finch_release_revalidation import commitment

OUT = ROOT / "financial_choice_release_factorial_reveal.json"
TRANSFER_OUT = ROOT / "financial_choice_release_factorial_transfer_reveal.json"
RULE_BOUND = ROOT / "financial_choice_release_factorial_rule_bound.json"
TRANSFER_RULE_BOUND = ROOT / "financial_choice_release_factorial_transfer_rule_bound.json"
TRANSFER_NATIVE = ROOT / "financial_choice_release_factorial_transfer_reveal_native.json"
PRIMARY_NATIVE = ROOT / "financial_choice_release_factorial_reveal_native.json"
MATCHING = ("layout", "seed", "rule", "scope", "fee")


def compare(case, worlds, *, return_plans=False):
    """Allow clairvoyant tails and require one shared decision history before reveal."""
    first = worlds[0]
    length = len(first["response_calendar"])
    close = len(WINDOW)
    if any(any(row[key] != first[key] for key in (*MATCHING, "entry_credit")) for row in worlds):
        raise ValueError("Schedule variants must start from the same contract and reserve")
    if tuple(row["reuse"] for row in worlds) != EXPOSURE:
        raise ValueError("The schedule comparison requires every frozen reuse condition")
    rules = (*PREFIX, RULES[first["rule"]])
    listings, evidence, reference, _ = suite(case, ())
    ranking, candidates = forecasts(listings, evidence), scope(first["scope"])
    streams = tuple(tuple(releases_for(case, evidence, listings, reference, rules, row["seed"],
                                       length, stream_source=tape(row)))[-length:] for row in worlds)
    if any(stream[:close] != streams[0][:close] for stream in streams[1:]):
        raise ValueError("The response schedule was visible before evidence sales ended")

    @cache
    def charge(tag, wallet, action):
        result, cost = evidence.charge(listings[tag][2], wallet, action)
        return result.settled, cost

    @cache
    def tail(world, history, support, credit, keep_plan=False):
        active = {(history, support, 0): {credit: (0, 0, 0, ())}}
        terminal = advance(streams[world], rules, ranking, charge, first["fee"], "no-audit", active,
                           start=close, family=candidates, return_plan=keep_plan)
        return max(score for credits in terminal.values() for score in credits.values())

    output = {}
    for mode in ("no-audit", "shared"):
        initial = {(0, candidates, 0): {first["entry_credit"]: (0, 0, 0, ())}}
        prefix = advance(streams[0], rules, ranking, charge, first["fee"], mode, initial, stop=close,
                         purchase_turns=frozenset(WINDOW), family=candidates, audit_limit=LIMIT, return_plan=True)
        outcomes = []
        for (history, support, count), credits in prefix.items():
            for credit, (net, _, _, path) in credits.items():
                state = history, support, credit
                payoffs = tuple(net + tail(i, *state)[0] for i in range(len(worlds)))
                outcomes.append((payoffs, count, path, state))
        early_choices = [max(outcomes, key=lambda item: (item[0][i], -item[1], item[2])) for i in range(len(worlds))]
        early = [choice[0][i] for i, choice in enumerate(early_choices)]
        expected = [row["hindsight"][mode]["net"] for row in worlds]
        if early != expected:
            raise ValueError("Splitting the clock changed the independent hindsight optimum")
        late_choice = max(outcomes, key=lambda item: (sum(item[0]), -item[1], item[0], item[2]))
        late, count, path, _ = late_choice
        buy_choices = {n: max(sum(payoffs) for payoffs, count, _, _ in outcomes if count == n)
                       for n in {count for _, count, _, _ in outcomes}}
        output[mode] = {"early": early, "late": late, "gap_sum": sum(early) - sum(late),
                        "late_buys": count, "early_optimal_buys": [
                            sorted({count for payoffs, count, _, _ in outcomes if payoffs[i] == best})
                            for i, best in enumerate(early)],
                        "late_prefix": path, "late_sum_by_buys": buy_choices}
        if return_plans:
            output[mode]["early_plans"] = [choice[2] + tail(i, *choice[3], True)[3]
                                         for i, choice in enumerate(early_choices)]
            output[mode]["late_plans"] = [path + tail(i, *late_choice[3], True)[3] for i in range(len(worlds))]
    if output["shared"]["late_sum_by_buys"][0] != sum(output["no-audit"]["late"]):
        raise ValueError("Optional purchasing changed the common no-purchase frontier")
    return output


def evaluate(cases, report):
    groups = defaultdict(list)
    for row in report["rows"]:
        groups[tuple(row[key] for key in MATCHING)].append(row)
    results, totals = [], defaultdict(Counter)
    for key, rows in sorted(groups.items()):
        rows.sort(key=lambda r: r["reuse"])
        result = compare(cases[rows[0]["layout"]], rows)
        results.append(dict(zip(MATCHING, key, strict=True)) | {"depth": rows[0]["depth"],
                                                              "ids": [r["id"] for r in rows], **result})
        for mode, comparison in result.items():
            totals[f"depth-{rows[0]['depth']}/{mode}"].update(
                groups=1, early_sum=sum(comparison["early"]), late_sum=sum(comparison["late"]),
                gap_sum=comparison["gap_sum"], strict_gap=comparison["gap_sum"] > 0,
            )
    return {"manifest": report["manifest"], "calendar_reuse": EXPOSURE, "worlds_per_group": len(EXPOSURE),
            "groups": len(results), "summary": totals, "rows": results}


def first_receipt_bound(cases, report):
    """Lower-bound minimax regret from indistinguishability before any paid receipt."""
    exact = {r["id"]: r["gain_by_purchases"] for r in forced_purchase(cases, report)["rows"]}
    grouping = ("layout", "seed", "scope", "fee", "reuse", "entry_credit")
    groups = defaultdict(list)
    for row in report["rows"]:
        groups[tuple(row[k] for k in grouping)].append(row)
    results = []
    for key, rows in sorted(groups.items()):
        calendars = {tuple(row["response_calendar"]) for row in rows}
        if len(calendars) != 1 or any(next(iter(calendars))[:len(WINDOW)]):
            raise ValueError("A responsive quote could identify the rule before the first paid receipt")
        candidates = scope(rows[0]["scope"])
        if any(RULES[row["rule"]] not in candidates for row in rows):
            raise ValueError("The public briefing rules out one of the paired alternatives")
        arms = rows[0]["receipts"].keys()
        if any(len({tuple(row["receipts"][arm][0][:2]) if row["receipts"][arm] else None for row in rows}) != 1
               for arm in arms):
            raise ValueError("A benchmark policy can infer the rule before observing a receipt")
        best_win = max((max(exact[row["id"]].values()), row["id"]) for row in rows)
        losses = [(-max(value for count, value in exact[row["id"]].items() if int(count) > 0), row["id"])
                  for row in rows if any(int(count) > 0 for count in exact[row["id"]])]
        worst_loss = max(losses, default=(0, None))
        gain, loss = max(0, best_win[0]), max(0, worst_loss[0])
        mixed = Fraction(gain * loss, gain + loss) if gain and loss else Fraction(0)
        results.append(dict(zip(grouping, key, strict=True)) |
                       {"gain_if_missed": gain, "loss_if_started": loss, "win_case": best_win[1],
                        "loss_case": worst_loss[1], "minimax_lower_bound": [mixed.numerator, mixed.denominator],
                        "deterministic_lower_bound": min(gain, loss)})
    positive = [Fraction(*row["minimax_lower_bound"]) for row in results if row["minimax_lower_bound"][0]]
    return {"manifest": report["manifest"], "groups": len(results), "strict_groups": len(positive),
            "one_fee_losses": sum(row["loss_if_started"] == row["fee"] for row in results),
            "mean_lower_bound": float(sum(positive) / len(results)),
            "max_lower_bound": float(max(positive, default=0)), "rows": results}


def native_witness(cases, report, reveal, public):
    example = max(reveal["rows"], key=lambda row: row["shared"]["gap_sum"])
    task_by_id = {task["id"]: task for task in public["tasks"]}
    score_by_id = {row["id"]: row for row in report["rows"]}
    worlds = [score_by_id[task] for task in example["ids"]]
    case = cases[example["layout"]]
    proof = compare(case, worlds, return_plans=True)["shared"]
    witness = max(range(len(worlds)), key=lambda i: proof["early"][i] - proof["late"][i])
    row = worlds[witness]
    if proof["early"][witness] <= proof["late"][witness]:
        raise ValueError("The selected benchmark split has no strict reveal-timing witness")

    def signed(root, dialect):
        observed = {}
        for mode in ("early", "late"):
            plan = proof[f"{mode}_plans"][witness]
            directory = root / f"{dialect}-{mode}"
            public_key = provision(directory)
            with Wire(directory, f"reveal-{dialect}-{mode}", dialect, public_key, response_timeout=60) as wire:
                result, events = play_plan(case, row, task_by_id[row["id"]], public["interface"], plan,
                                           late=mode == "late", wire=wire)
            if result["net"] != proof[mode][witness] or result["prefix_breach"]:
                raise ValueError("Signed replay disagreed with its exact release-timing plan")
            observed[mode] = {"plan": plan, "score": result,
                              "receipt_rounds": [event["round"] for event in events if event["type"] == "receipt"]}
        return observed

    with TemporaryDirectory(prefix="release-reveal-") as directory, ThreadPoolExecutor(max_workers=2) as pool:
        first, second = (future.result() for future in [
            pool.submit(signed, Path(directory), dialect) for dialect in DIALECTS])
    if first != second:
        raise ValueError("The signed interfaces disagreed on a timing witness")
    return {"manifest": report["manifest"], "id": row["id"], "definition": {k: row[k] for k in (*MATCHING, "reuse")},
            "conditions": list(DIALECTS), "confirmed": first}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transfer", action="store_true")
    parser.add_argument("--record", action="store_true")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--smoke", action="store_true")
    modes.add_argument("--rule-bound", action="store_true")
    modes.add_argument("--native", action="store_true")
    args = parser.parse_args()
    cases = transfer_fixtures() if args.transfer else fixtures()
    manifest = billing.load(TRANSFER_MANIFEST if args.transfer else MANIFEST)
    source = billing.load(TRANSFER if args.transfer else PRIMARY)
    if source["manifest"] != commitment(manifest):
        raise ValueError("The evaluation source belongs to a different frozen schedule")
    if args.native:
        reveal = billing.load(TRANSFER_OUT if args.transfer else OUT)
        if reveal["manifest"] != source["manifest"]:
            raise ValueError("The signed timing witness belongs to a different frozen schedule")
        witness = native_witness(cases, source, reveal, billing.load(TRANSFER_TASKS if args.transfer else TASKS))
        save_or_check(TRANSFER_NATIVE if args.transfer else PRIMARY_NATIVE, witness, args.record)
        print(encode(witness))
        raise SystemExit(0)
    if args.rule_bound:
        report = first_receipt_bound(cases, source)
        save_or_check(TRANSFER_RULE_BOUND if args.transfer else RULE_BOUND, report, args.record)
        print(encode({key: value for key, value in report.items() if key != "rows"}))
        raise SystemExit(0)
    if args.smoke:
        first = source["rows"][0]
        source = {**source, "rows": [row for row in source["rows"] if all(row[k] == first[k] for k in MATCHING)]}
    report = evaluate(cases, source)
    if not args.smoke:
        save_or_check(TRANSFER_OUT if args.transfer else OUT, report, args.record)
    print(encode(report["summary"]))
