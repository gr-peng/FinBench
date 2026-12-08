"""Check what happened immediately after paired policies disagreed on an attachment."""

import argparse
from collections import Counter
import json

import vintage_queue_interactive_experiment as study

REPORT = study.SUMMARY.with_name(f"{study.NAME}_diagnostic.json")
SHADOW = ("reconstruct", "deduce", "full")


def levy(trace):
    return sum(row["charge"] for entry in trace for row in entry["receipt"])


def next_shadow(trace):
    for i, action in enumerate(trace):
        if action["choice"]["kind"] in SHADOW:
            return i + 1
    return len(trace)


def measure():
    trace_path = str(study.TRACE.relative_to(study.ROOT))
    if study.files.sha(study.TRACE.read_bytes()) != study.files.load(study.SEAL)[trace_path]:
        raise ValueError("Interactive benchmark traces changed")
    result = {}
    for key, policies in study.files.load(study.TRACE).items():
        condition = key.split("/")[1]
        totals = result.setdefault(condition, Counter())
        a, b = (policies[name] for name in ("frozen", "adaptive"))
        diff = b["metrics"]["net"] - a["metrics"]["net"]
        totals.update(rows=1, wins=diff > 0, losses=diff < 0, delta=diff)
        left, right = a["trace"], b["trace"]
        if left == right:
            continue
        i = next((i for i, (x, y) in enumerate(zip(left, right)) if x != y), min(len(left), len(right)))
        left, right = left[i:], right[i:]
        nl, nr = next_shadow(left), next_shadow(right)
        totals.update(
            different_traces=1, first_shadow_cost_delta=levy(left[:nl]) - levy(right[:nr]),
            later_cost_delta=levy(left[nl:]) - levy(right[nr:]),
            later_identical=left[nl:] == right[nr:],
            result_diff_at_next=diff != 0 and abs(levy(left[:nl]) - levy(right[:nr]) - diff) < 1e-9,
        )
        if left and left[0]["choice"]["kind"] == "claim":
            offer = left[0]["choice"]
            projected = offer["focus_cost"] - offer["mean_after"] - offer["fee"]
            realized = levy(right[:nr]) - levy(left[:nl])
            totals.update(old_first_claim=1, old_win_next=realized > 0., prior_negative=projected < 0.,
                          old_win_despite_negative=realized > 0. and projected < 0.)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    report = measure()
    if args.record:
        study.record(REPORT, report)
    elif report != study.files.load(REPORT):
        raise ValueError("Interactive counterfactual attribution did not reproduce")
    print(json.dumps(report, indent=2))
