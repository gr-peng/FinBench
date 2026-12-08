"""Replay a small direct model control after successive missed announcements."""

import argparse
from collections import Counter, defaultdict

from campus_api import FLASH, Campus
from financial_choice_release_factorial_arrival_flash import ANSWER_LIMIT, collect
from financial_choice_release_factorial_bench import billing, commitment, encode, save_or_check
from financial_choice_release_factorial_multidate import EAGER, MASS, PROFILES, REPORT, TRUTH, WAIT
from financial_choice_release_factorial_receipt_residual_flash import panel

CAPTURE = REPORT.with_name(f"{REPORT.stem}_flash_capture.json")
COMPARISON = REPORT.with_name(f"{REPORT.stem}_flash.json")
PROFILE = "opening-and-close"
ARRIVALS = (2, 4)
PRIOR = PROFILES[PROFILE]


def run(live):
    cases, matrix, public, selected = panel()
    client = Campus(FLASH, flash_output_cap=ANSWER_LIMIT) if live else None
    capture = collect(cases, matrix, client, rows=selected, public=public, prior=PRIOR, arrivals=ARRIVALS)
    return {"profile": PROFILE, "prior": [list(pair) for pair in PRIOR], "arrivals": list(ARRIVALS), **capture}


def compare(capture, report):
    _, matrix, _, selected = panel()
    ids = [row["id"] for row in selected]
    pairs = [(row["id"], row["arrival"]) for row in capture["episodes"]]
    if (capture["matrix"] != commitment(matrix) or capture["selection"] != commitment(ids)
            or capture["prior"] != report["profiles"][PROFILE] or capture["profile"] != PROFILE
            or pairs != [(uid, at) for uid in ids for at in ARRIVALS]):
        raise ValueError("The direct control and the planners must cover the same public sessions")
    online = {row["id"]: row["profiles"][PROFILE] for row in report["rows"]}
    totals = defaultdict(Counter)
    for episode in capture["episodes"]:
        uid, date = episode["id"], episode["arrival"]
        references = online[uid][str(date)]
        baseline = references[WAIT]["net"]
        actual = episode["result"]
        for group in ("all", f"arrival-{date}"):
            totals[f"{group}/flash"].update(
                tasks=1, net=actual["net"], gain=actual["net"] - baseline, fees=actual["audit_fees"],
                early=episode["early"], invalid=sum(not row["valid"] for row in episode["decisions"]),
            )
            for arm in (TRUTH, MASS, EAGER, WAIT):
                score = references[arm]
                totals[f"{group}/{arm}"].update(tasks=1, net=score["net"], gain=score["net"] - baseline,
                                                fees=score["fees"], early=sum(r[0] < date for r in score["receipts"]))
    return {"capture": commitment(capture), "study": commitment(report), "calls": capture["calls"],
            "rmb": capture["rmb"], "summary": totals}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--live", action="store_true")
    mode.add_argument("--replay", action="store_true")
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    if args.live or args.replay:
        capture = run(args.live)
        save_or_check(CAPTURE, capture, args.record)
        print(encode({key: capture[key] for key in ("selection", "calls", "rmb")}))
    else:
        comparison = compare(billing.load(CAPTURE), billing.load(REPORT))
        save_or_check(COMPARISON, comparison, args.record)
        print(encode(comparison))
