"""Diagnose model use of held-out quoted prices with and without paired invoices."""

import argparse
import json
import math

from campus_api import Campus, FLASH, cost
import vintage_queue_interactive_calibration_experiment as study

BASE = study.RESULT
CASES = BASE.with_name(f"{study.NAME}_model_cases.json")
RESPONSES = BASE.with_name(f"{study.NAME}_model_responses.json")
REPORT = BASE.with_name(f"{study.NAME}_model_report.json")


def menus(data):
    training = [x for x in data if x["contract"] == "train" and x["feature"]["spread"] > 0]
    excluded, selected = set(), []
    for regime in ("joint", "price"):
        eligible = [x for x in data if x["contract"] == regime
                    and x["feature"]["minimum"] <= x["fee"] < x["feature"]["maximum"]]
        eligible.sort(key=lambda x: (abs(x["feature"]["planned"] - x["fee"]), x["group"], x["index"], x["revision"]))
        for row in eligible:
            if row["group"] in excluded:
                continue
            excluded.add(row["group"])
            selected.append(row)
            if sum(r["contract"] == regime for r in selected) == 2:
                break
    output = []
    for row in selected:
        choices = sorted((x for x in training if x["group"] not in excluded),
                         key=lambda x: sum(abs(row["feature"][f] - x["feature"][f]) for f in study.cal.FEATURES))
        examples, groups = [], set()
        for other in choices:
            if other["group"] not in groups:
                examples.append(dict(**other["feature"], realized=other["gross"]))
                groups.add(other["group"])
            if len(examples) == 3:
                break
        output.append(dict(group=row["group"], regime=row["contract"], fee=row["fee"], features=row["feature"],
                           observed_gross=row["gross"], examples=examples, next_gain=row["next_gain"]))
    return output


def question(row, examples):
    message = ("Estimate the expected gross reduction in execution cost from an evidence attachment, "
               "before paying its fee. All values are in ticks. planned is the mean across possible worlds "
               "with equal weights. minimum and maximum are guaranteed bounds; spread is the standard deviation; "
               "positive_mass is the fraction of worlds saving money before fee; before is the no-claim cost mean. "
               "Output just a finite JSON number between minimum and maximum. Current task: "
               + json.dumps(row["features"]) + ".")
    if examples:
        message += (" Earlier paired invoices, from separate workflow groups, list realized gross savings. "
                    "Use these only as evidence about possible calibration: " + json.dumps(row["examples"]))
    return message


def live():
    fresh = study.bench.files.load(RESPONSES) if RESPONSES.exists() else {}
    driver = Campus(FLASH)
    for i, row in enumerate(study.bench.files.load(CASES)):
        for design in ("zero", "paired"):
            name = f"{i}/{design}"
            if name not in fresh:
                prompt = question(row, design == "paired")
                response = driver.complete(prompt, "vintage-calibration-paired-probe", limit=256)
                fresh[name] = dict(prompt=prompt, response=response)
                study.bench.files.save(RESPONSES, fresh)
                print(f"Archived calibration probe {len(fresh)}/8", flush=True)


def value_from(text, feature):
    for line in reversed((text or "").splitlines()):
        try:
            guess = json.loads(line)
        except (ValueError, TypeError):
            continue
        if (type(guess) in (int, float) and math.isfinite(guess)
                and feature["minimum"] <= guess <= feature["maximum"]):
            return guess
    return None


def measure():
    cases = study.bench.files.load(CASES)
    responses = study.bench.files.load(RESPONSES)
    board, details = {}, []
    rmb = 0.
    for i, row in enumerate(cases):
        output = dict(case=i, regime=row["regime"], fee=row["fee"], actual_gross=row["observed_gross"])
        for design in ("zero", "paired"):
            data = responses[f"{i}/{design}"]
            if data["prompt"] != question(row, design == "paired"):
                raise ValueError("Registered calibration model prompt changed")
            response = data["response"]
            estimate = value_from(response["text"], row["features"])
            acquired = estimate is not None and estimate > row["fee"]
            result = board.setdefault(design, dict(valid=0, claims=0, payoff=0.))
            result["valid"] += int(estimate is not None)
            result["claims"] += int(acquired)
            result["payoff"] += row["next_gain"] if acquired else 0.
            output[design] = estimate
            rmb += cost(response["usage"]["prompt_tokens"], response["usage"]["completion_tokens"], FLASH)
        details.append(output)
    return dict(cases=details, results=board, rmb=rmb)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--prepare", action="store_true")
    options.add_argument("--live", action="store_true")
    options.add_argument("--record", action="store_true")
    args = parser.parse_args()
    if args.prepare:
        rows = menus(study.bench.files.load(study.FEATURED))
        if len(rows) != 4:
            raise ValueError("Expected four independently selected uncertain cases")
        study.bench.record(CASES, rows)
    elif args.live:
        live()
    else:
        report = measure()
        if args.record:
            study.bench.record(REPORT, report)
        elif report != study.bench.files.load(REPORT):
            raise ValueError("Model calibration probe did not reproduce")
        print(json.dumps(report, indent=2))
