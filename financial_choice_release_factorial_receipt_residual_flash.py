"""Record the DeepSeek control on the independent late-deadline quote cases."""

import argparse
from collections import Counter, defaultdict

from campus_api import FLASH, Campus
from financial_choice_release_factorial_arrival_flash import ANSWER_LIMIT, collect
from financial_choice_release_factorial_bench import PRICES, TRANSFER_RULES, billing, commitment, encode, make_manifest, save_or_check
from financial_choice_release_factorial_future_booking_transfer import SEED, held_layouts
from financial_choice_release_factorial_receipt_residual import NEW_DEADLINE, REPORT, load_tasks

CAPTURE = REPORT.with_name(f"{REPORT.stem}_flash_capture.json")
COMPARISON = REPORT.with_name(f"{REPORT.stem}_flash.json")
PRIOR = ((0, 1), (4, 1))


def panel():
    cases = held_layouts()
    _, public = make_manifest(cases, seeds=(SEED,), rule_ids=TRANSFER_RULES, series="release-future-booking-holdout-v1")
    quote_tasks = load_tasks()[2]
    fees = {layout: PRICES[index % len(PRICES)] for index, layout in enumerate(sorted(cases))}
    selected = sorted((row for row in quote_tasks if row["scope"] == "full" and row["reuse"] == 10
                       and row["rule"] in ("r09", "r13") and row["fee"] == fees[row["layout"]]),
                      key=lambda row: row["id"])
    if set(task["id"] for task in quote_tasks) != {row["id"] for row in public["tasks"]}:
        raise ValueError("The direct model needs the independent cohort's sanitized public tasks")
    return cases, {"rows": quote_tasks}, public, selected


def compare(capture, result):
    _, matrix, _, selected = panel()
    if capture["matrix"] != commitment(matrix) or capture["selection"] != commitment([row["id"] for row in selected]):
        raise ValueError("The recorded Flash runs belong to a different quote holdout")
    worlds = {world["id"]: world for group in result["groups"] if group["condition"] == NEW_DEADLINE for world in group["worlds"]}
    totals = defaultdict(Counter)
    for episode in capture["episodes"]:
        expected = worlds[episode["id"]]
        base = expected["wait"]
        actual = episode["result"]
        totals["flash"].update(tasks=1, gain=actual["net"] - base, early=episode["early"],
                               fees=actual["audit_fees"], calls_used=len(episode["gateway"]),
                               invalid=sum(not row["valid"] for row in episode["decisions"]))
        for arm, score in expected["outcomes"].items():
            totals[arm].update(tasks=1, gain=score["net"] - base, early=len(score["early"]), fees=score["fees"])
    return {"selection": capture["selection"], "source": commitment(result), "calls": capture["calls"],
            "rmb": capture["rmb"], "summary": totals}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--live", action="store_true")
    mode.add_argument("--replay", action="store_true")
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    if args.live or args.replay:
        cases, matrix, public, selected = panel()
        campus = Campus(FLASH, flash_output_cap=ANSWER_LIMIT) if args.live else None
        capture = collect(cases, matrix, campus, rows=selected, public=public, prior=PRIOR, arrivals=(4,))
        save_or_check(CAPTURE, capture, args.record)
        print(encode({key: capture[key] for key in ("selection", "calls", "rmb")}))
    else:
        comparison = compare(billing.load(CAPTURE), billing.load(REPORT))
        save_or_check(COMPARISON, comparison, args.record)
        print(encode(comparison))
