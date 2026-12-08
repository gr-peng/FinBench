"""Separate high-price proof ranking from the conservative expected-net threshold."""

import argparse
from collections import Counter, defaultdict

import vintage_queue_certificate_curve as curve
import vintage_queue_certificate_curve_diagnostic as diagnosis
import vintage_queue_certificate_curve_experiment as study

FIT = study.BANK.with_name(f"{study.NAME}_admission_fit.json")
OUT = study.SUMMARY.with_name(f"{study.NAME}_admission.json")
THRESHOLDS = (.05, .1, .15, .2, .25, .3, .35, .4, .5, .6, .7, .8, 1.)


def prediction(bank, feature, price, quote, horizon):
    return bank.estimate(feature, 0, price, quote, horizon)[-1].probability


def root_score(probs, reducer):
    return max(probs) if reducer == "max" else sum(probs) / len(probs)


def exercise(probs, outcomes, rule, quote):
    enter = root_score(probs, rule["root"]) >= rule["entry"]
    if not enter:
        return [0.] * len(probs), [False] * len(probs), False
    acquire = [p >= rule["post"] for p in probs]
    values = [(observed if keep else 0.) - quote for observed, keep in zip(outcomes, acquire, strict=True)]
    return values, acquire, True


def development(cfg):
    tuned_price = cfg["rates"][-1]
    question_fee = cfg["quote_price"]
    horizon = int((cfg["cap"] - question_fee) // tuned_price)
    stored = study.files.load(study.BANK)["rows"]
    historical = []
    for source in sorted({row["source"] for row in stored}):
        bank = curve.PathBank([row for row in stored if row["source"] != source], cfg["neighbors"])
        groups = defaultdict(list)
        for row in stored:
            if row["source"] != source:
                continue
            chance = prediction(bank, row["features"][0], tuned_price, question_fee, horizon)
            _, benefit, depth = curve.finish_at(row["bounds"], row["gain"], horizon, tuned_price, question_fee)
            groups[(row["origin"], row["profile"])].append((chance, benefit - tuned_price * depth))
        for group in groups.values():
            if len(group) != len(cfg["tariffs"]):
                raise ValueError("Development trajectory is missing a matched fee world")
            historical.append(tuple(zip(*group)))
    alternatives = []
    for root in ("mean", "max"):
        for start in THRESHOLDS:
            for post in THRESHOLDS:
                rule = dict(root=root, entry=start, post=post)
                returns = [exercise(probs, outcome, rule, question_fee) for probs, outcome in historical]
                economics = dict(net=sum(sum(x[0]) for x in returns), quotes=sum(x[2] for x in returns),
                                 trials=sum(sum(x[1]) for x in returns))
                alternatives.append(rule | economics)
    selected = max(alternatives, key=lambda row: (row["net"], -row["quotes"], -row["trials"]))
    return dict(rule=selected, rows=len(historical), candidates=alternatives, bank=study.files.sha(study.BANK.read_bytes()))


def replay(cfg):
    fit = study.files.load(FIT)
    if fit["bank"] != study.files.sha(study.BANK.read_bytes()):
        raise ValueError("Opening rule was fit on another development bank")
    diagnostic = study.files.load(diagnosis.OUT)
    if diagnostic["source"] != study.files.sha(study.SEAL.read_bytes()):
        raise ValueError("Probabilities and factual trace do not share a held release")
    paths = study.files.load(study.TRACE)
    price = cfg["rates"][-1]
    groups = defaultdict(Counter)
    held = {}
    for trial in diagnostic["rows"][str(price)]:
        panel, authority = trial["panel"], trial["authority"]
        probs = [v["max_prob"] for v in trial["evaluations"]]
        realized = []
        for style in cfg["tariffs"]:
            quotes = paths[f"{panel}/{style}/price{price}"]["always"]
            row, = [r for r in quotes if r["authority"] == authority]
            fee = sum(x["cost"] for x in row["steps"] if "quote" in x)
            if abs(fee - cfg["quote_price"]) > 1e-9:
                raise ValueError("Admission replay requires the matched fixed quote action")
            realized.append(row)
        values, acquired, enter = exercise(probs, [r["net"] + cfg["quote_price"] for r in realized],
                                           fit["rule"], cfg["quote_price"])
        groups[panel].update(dict(offers=len(values), paid_quotes=len(values) * int(enter),
                                  trials=sum(acquired), net=sum(values),
                                  accepted=sum(go and row["accept"] for go, row in zip(acquired, realized, strict=True)),
                                  harmful=sum(go and row["accept"] and row["gain"] < 0
                                              for go, row in zip(acquired, realized, strict=True))))
        held[f"{panel}/{authority}"] = dict(probs=probs, quoted=enter, acquired=acquired, net=values)
    return dict(rule=fit["rule"], profiles={key: dict(value) for key, value in groups.items()},
                replay=held, source=diagnostic["source"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--fit", action="store_true")
    modes.add_argument("--record", action="store_true")
    flags = parser.parse_args()
    cfg = study.files.load(study.PROTOCOL)
    if flags.fit:
        result = development(cfg)
        study.record(FIT, result)
        print(result["rule"])
    else:
        result = replay(cfg)
        if flags.record:
            study.record(OUT, result)
        elif result != study.files.load(OUT):
            raise ValueError("Probability-ranked triage did not reproduce")
        count = Counter()
        for row in result["profiles"].values():
            count.update(row)
        print(dict(count))
