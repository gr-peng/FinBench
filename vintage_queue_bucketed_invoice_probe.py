"""Ask a model to allocate a single archive read on real public invoice menus."""

import argparse
import json

from campus_api import Campus, FLASH, cost
import vintage_queue_bucketed_invoice_experiment as study

bench, cohort = study.bench, study.cohort
BASE = bench.SUMMARY
REQUESTS = BASE.with_name("vintage_queue_bucketed_model_requests.json")
RESPONSES = BASE.with_name("vintage_queue_bucketed_model_responses.json")
REPORT = BASE.with_name("vintage_queue_bucketed_model_report.json")


def prompt(fees, choices):
    return ("Choose one example to audit. You have a budget for one audit at the same price for all examples. "
            "An audit reveals which possible alternative invoice occurred. For each option, the menu has "
            "[probability of alternative invoice, conditional mean gross savings] for every possible bill. "
            "At a later fee p, optimal action incurs no further purchase when expected gross saving is at "
            "most p, otherwise it receives expected gross savings minus p. Choose the audit that maximizes "
            "the improvement in this expected payoff, averaged over the listed possible later fees. "
            "Return only a JSON integer (one-based index). Fees: " + json.dumps(fees) + ". Options: " + json.dumps(choices))


def assemble():
    cfg = bench.files.load(study.base.PROTOCOL)
    fees = cfg["decision_fees"]
    boundary = tuple(bench.files.load(study.base.REPORT)["boundary"])
    observed = [row for row in bench.files.load(study.base.stream.OUT)["prefixes"]
                if study.control.period(row["release"]) < boundary]
    actual = bench.files.load(study.prior.PATHS)
    reserve = {}
    for width in (4, 8):
        truth, options = cohort.visible(observed, actual, width)
        law = cohort.likelihood.fit(truth)
        ranks = sorted(((cohort.score(offer, law, fees), offer) for offer in options),
                       key=lambda p: (p[0][1], p[0][0], -p[1]["ref"]))
        irrelevant = max((pair for pair in ranks if pair[0][1] <= 1e-9), key=lambda p: p[0][0])
        strongest = ranks[-1]
        middle = next(pair for pair in ranks if 1e-9 < pair[0][1] < strongest[0][1] - 1e-6
                      and pair[1]["index"] not in (irrelevant[1]["index"], strongest[1]["index"]))
        sequence = (irrelevant, strongest, middle) if width == 4 else (middle, irrelevant, strongest)
        choices = []
        for scores, row in sequence:
            matrix, mass = cohort.active.conditional(row["cells"], row["invoice"], law)
            column = 8 if row["invoice"][0] is None else 9
            bills = {}
            for possible, p, benefit in zip(matrix[:, column], mass, matrix[:, 8] - matrix[:, 9], strict=True):
                weight, value = bills.get(possible, (0., 0.))
                bills[possible] = weight + p, value + p * benefit
            choices.append([[round(p, 6), round(v / p, 6)] for p, v in bills.values()])
        reserve[str(width)] = dict(prompt=prompt(fees, choices), gains=[float(x[0][1]) for x in sequence],
                                  expected=sequence.index(strongest) + 1)
    return reserve


def variant(path, extended):
    return path.with_name(f"{path.stem}_extended.json") if extended else path


def live(extended):
    path = variant(RESPONSES, extended)
    answers = bench.files.load(path) if path.exists() else {}
    limit = 2048 if extended else 256
    driver = Campus(FLASH, flash_output_cap=limit)
    for name, case in bench.files.load(REQUESTS).items():
        if name not in answers:
            response = driver.complete(case["prompt"], "vintage-bucketed-invoice-audit", limit=limit)
            answers[name] = dict(prompt=case["prompt"], response=response)
            bench.files.save(path, answers)
            print(f"Archived interval-invoice audit decision {len(answers)}/2", flush=True)


def measure(extended):
    reports = {}
    responses = bench.files.load(variant(RESPONSES, extended))
    for name, row in bench.files.load(REQUESTS).items():
        response = responses[name]
        if response["prompt"] != row["prompt"]:
            raise ValueError("Audit menu was modified")
        result = response["response"]
        answer = None
        for line in reversed((result["text"] or "").splitlines()):
            try:
                candidate = json.loads(line)
            except (ValueError, TypeError):
                continue
            if type(candidate) is int and 1 <= candidate <= 3:
                answer = candidate
                break
        reports[name] = dict(expected=row["expected"], given=answer, gains=row["gains"],
                             rmb=cost(result["usage"]["prompt_tokens"], result["usage"]["completion_tokens"], FLASH))
    return reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    args = parser.add_mutually_exclusive_group()
    args.add_argument("--prepare", action="store_true")
    args.add_argument("--live", action="store_true")
    args.add_argument("--record", action="store_true")
    parser.add_argument("--extended", action="store_true")
    mode = parser.parse_args()
    if mode.prepare:
        bench.record(REQUESTS, assemble())
    elif mode.live:
        live(mode.extended)
    else:
        report = measure(mode.extended)
        path = variant(REPORT, mode.extended)
        if mode.record:
            bench.record(path, report)
        elif report != bench.files.load(path):
            raise ValueError("Archived audit choices did not reproduce")
        print(json.dumps(report, indent=2))
