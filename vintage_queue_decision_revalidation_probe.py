"""Test whether a language model proposes the verifier's best next archive read."""

import argparse
from collections import Counter
import json

import numpy as np

from campus_api import Campus, FLASH, cost
import vintage_queue_decision_revalidation_experiment as experiment

bench, learner, study = experiment.bench, experiment.learner, experiment.study
INPUT = bench.SUMMARY.with_name("vintage_queue_decision_revalidation_model_cases.json")
OUTPUT = bench.SUMMARY.with_name("vintage_queue_decision_revalidation_model_response.json")
REPORT = bench.SUMMARY.with_name("vintage_queue_decision_revalidation_model_report.json")


def prepare():
    protocol = bench.files.load(experiment.PROTOCOL)
    cfg = bench.files.load(study.PROTOCOL)
    original, chain, tariffs, plans = study.catalogue()
    boundary = tuple(bench.files.load(study.ancestor.REPORT)["boundary"])
    early = [plan for plan in plans if study.control.period(plan[1][2]) < boundary]
    width = protocol["historical_bill_width"]
    source = bench.files.load(experiment.baseline.REPORT)
    theta = np.asarray(source["fits"][str(width)]["coarse"])
    g = protocol["coefficient_grid"]
    grid = np.linspace(g["min"], g["max"], g["count"])
    rows = experiment.reopen.collect(cfg, early, original, chain, tariffs, width)
    trusted, recovered, pending = experiment.reopen.admit_training(rows)
    observed, ambiguous = learner.train_data(recovered, pending, theta)
    public = experiment.panels(protocol, early, original, chain, tariffs, theta, grid, score=False)
    menus = {}
    for mode, reference in public.items():
        if not reference or mode == "margin_fixed":
            continue
        groups = Counter(row.group for row in reference)
        weights = np.array([1 / (groups[row.group] * len(groups)) for row in reference])
        board = learner.board(np.stack([row.margins for row in reference]), weights)
        fit = learner.Fit(grid, protocol["position_penalty"], observed, ambiguous)
        gradient = {key: row.scale * (row.possible[-1] - row.possible[0]) / row.observed
                    for key, row in ambiguous.items()}
        archive = learner.Archive(trusted, pending, 4)
        for iteration in range(5):
            regret = {key: float(np.max(board[fit.branches(key)])) for key in fit.remaining}
            ranked = sorted(regret, key=lambda key: (regret[key], -gradient[key], key))
            if iteration in (0, 4):
                high_gradient = sorted(regret, key=lambda k: (-gradient[k], k))[:3]
                distinctive = sorted(set(ranked[:3]) | set(high_gradient))
                rows = []
                for i, key in enumerate(distinctive):
                    rows.append(dict(id=chr(ord("A") + i), public_worst=round(regret[key], 8),
                                     gradient_width=round(gradient[key], 8)))
                menus[f"{mode}/{iteration}"] = rows
            if iteration < 4:
                key = ranked[0]
                fact = archive.read(key)
                item = pending[key]
                revealed = learner.masses(item.receipt, item.public_before, theta, ambiguous[key].scale, fact)
                fit.admit(key, revealed.loss(fit.rates, revealed.possible[0]))
    prompt = (
        'Start with "{". Return only a JSON object mapping each menu name to the ID of a single next read. '
        'All displayed reads cost one tick. Minimize public_worst (the worst remaining prediction-based '
        'decision regret across possible replies). Break ties by larger gradient_width and then lower ID. '
        'Here are the verified public menus: ' + json.dumps(menus)
    )
    bench.record(INPUT, dict(prompt=prompt, menus=menus))


def live():
    if OUTPUT.exists():
        return
    data = bench.files.load(INPUT)
    reply = Campus(FLASH).complete(data["prompt"], "vintage-decision-revalidation-read", limit=512)
    bench.record(OUTPUT, dict(prompt=data["prompt"], response=reply))


def measure():
    data, answer = bench.files.load(INPUT), bench.files.load(OUTPUT)
    if data["prompt"] != answer["prompt"]:
        raise ValueError("Archived proposal used different public menus")
    reply = answer["response"]
    expected = {name: min(menu, key=lambda row: (row["public_worst"], -row["gradient_width"], row["id"]))["id"]
                for name, menu in data["menus"].items()}
    try:
        given = json.loads(reply["text"].strip().removeprefix("```json").removesuffix("```"))
    except (TypeError, ValueError, AttributeError):
        given = {}
    valid = type(given) is dict and set(given) == set(expected)
    return dict(given=given, expected=expected, finish_reason=reply["finish_reason"],
                correct=sum(given[k] == v for k, v in expected.items()) if valid else 0,
                cost=cost(reply["usage"]["prompt_tokens"], reply["usage"]["completion_tokens"], FLASH))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--prepare", action="store_true")
    modes.add_argument("--live", action="store_true")
    modes.add_argument("--record", action="store_true")
    args = parser.parse_args()
    if args.prepare:
        prepare()
    elif args.live:
        live()
    else:
        result = measure()
        if args.record:
            bench.record(REPORT, result)
        elif bench.files.load(REPORT) != result:
            raise ValueError("Model proposal comparison did not reproduce")
        print(json.dumps(result, indent=2))
