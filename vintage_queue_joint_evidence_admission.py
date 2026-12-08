"""Transport a learned admission rule for expensive shadow jobs from earlier workbooks."""

import argparse
from collections import Counter
import json

import numpy as np

import vintage_queue_joint_evidence as joint
import vintage_queue_joint_evidence_experiment as study

FIT = study.FIT.with_name(f"{study.NAME}_admission_fit.json")
OUT = study.SUMMARY.with_name(f"{study.NAME}_admission.json")
NEIGHBORS = 24
THRESHOLDS = (0, .5, 1, 2, 4, 1000000)


def signals(case, pair, tariff):
    sets = study.prior.prior.previous.sets
    table = np.array([study.prior.prior.previous.language.semantic_vector(tariff)])
    forecasts = sets.action_costs(case.public, table)
    gain = float(forecasts[0, 0] - forecasts[1, 0])
    cash = sum(probability * (a.base - b.base)
               for probability, (a, b) in zip((1 - case.public.q, case.public.q), case.public.arms, strict=True))
    belief = case.public.q
    cursors, support = pair.initial()
    bound = pair.bound(cursors, support, (tariff,))
    first_same = pair.action(0, cursors[0]) == pair.action(1, cursors[1])
    return [gain, gain - cash, belief, bound[0], bound[1], float(first_same)]


def potential(cfg, pair, batch, case, tariff, charge):
    price = cfg["shadow_prices"][-1]
    planner = joint.Planner(pair, price, cfg["quote_price"], cfg["episode_cap"] - charge,
                            "none", cfg["virtual_samples"], cfg["seed"])
    row = joint.follow(planner, (tariff,), study.prior.make_reader(batch), None, "execute")
    row["accept"] = row["bound"][0] > row["paid"] + charge + joint.EPS
    return study.calculate(case, tariff, row)


def training(cfg):
    old = study.files.load(study.prior.MANIFEST)
    prior_cfg = cfg | {"seed": study.files.load(study.prior.PROTOCOL)["seed"]}
    labels = study.tariffs_for(cfg)
    rows = []
    for name, term, receiver, market, slots, groups, _ in study.prior.prior.panel_data(prior_cfg, old):
        if name == "edgar":
            continue
        for i, case in enumerate(market):
            if not study.prior.forecast(case, tuple(labels.values()))[0]:
                continue
            pair = joint.paired.Pair(receiver.compiled, slots[i], tuple(receiver.policies[x] for x in ("fifo", "reorder")),
                                     groups)
            try:
                forecast, outcomes = [], []
                for tariff in labels.values():
                    forecast.append(signals(case, pair, tariff))
                    complete = potential(cfg, pair, receiver.batches[i], case, tariff, cfg["quote_price"])
                    outcomes.append(complete["net"])
                rows.append(dict(profile=name, features=forecast, net=outcomes))
            finally:
                pair.close()
    return rows


class Predictor:
    def __init__(self, rows):
        self.x = np.array([x for row in rows for x in row["features"]])
        self.y = np.array([y for row in rows for y in row["net"]])
        self.scale = np.maximum(np.std(self.x, axis=0), .25)

    def predict(self, values):
        dist = (((self.x - values) / self.scale) ** 2).sum(axis=1)
        selected = np.argsort(dist, kind="stable")[:NEIGHBORS]
        weight = 1 / (1 + dist[selected])
        return float(np.average(self.y[selected], weights=weight))


def freeze(cfg):
    rows = training(cfg)
    tests = []
    for profile in ("historical", "coordinated", "dispersed"):
        predictor = Predictor([r for r in rows if r["profile"] != profile])
        for row in rows:
            if row["profile"] == profile:
                tests.append(([predictor.predict(values) for values in row["features"]], row["net"]))
    results = []
    for threshold in THRESHOLDS:
        net, enters = 0.0, 0
        for scores, realized in tests:
            predicted = sum(max(0, x) for x in scores) / len(scores) - cfg["quote_price"]
            if predicted > threshold + joint.EPS:
                enter = [v if s > joint.EPS else 0 for s, v in zip(scores, realized, strict=True)]
                net += sum(enter) / len(enter) - cfg["quote_price"]
                enters += 1
        results.append(dict(margin=threshold, net=net, entries=enters))
    picked = max(results, key=lambda row: (row["net"], -row["entries"], -row["margin"]))
    return dict(selected=picked, cross_validated=results, examples=rows,
                source=study.files.sha(study.prior.SEAL.read_bytes()))


def grade(cfg):
    fitted = study.files.load(FIT)
    model = Predictor(fitted["examples"])
    cutoff = fitted["selected"]["margin"]
    labels = study.tariffs_for(cfg)
    tariffs = tuple(labels.values())
    manifest = study.files.load(study.MANIFEST)
    profiles, trace = {}, {}
    for name, term, receiver, market, slots, groups, _ in study.prior.prior.panel_data(cfg, manifest):
        key = f"{name}/{term}"
        profiles[key], trace[key] = Counter(), []
        for i, case in enumerate(market):
            if not study.prior.forecast(case, tariffs)[0]:
                continue
            pair = joint.paired.Pair(receiver.compiled, slots[i], tuple(receiver.policies[x] for x in ("fifo", "reorder")),
                                     groups)
            try:
                planner = joint.Planner(pair, cfg["shadow_prices"][-1], cfg["quote_price"], cfg["episode_cap"],
                                        "menu", cfg["virtual_samples"], cfg["seed"] + i)
                state = planner.new(tariffs)
                quote = next(iter(planner.quotes(state)), None)
                if quote is None:
                    continue
                scores = {t: model.predict(signals(case, pair, t)) for t in tariffs}
                value = sum(max(0, s) for s in scores.values()) / len(scores) - quote.cost
                profiles[key]["offered"] += len(scores)
                if value <= cutoff + joint.EPS:
                    continue
                for style, actual in labels.items():
                    after = planner.priced(state, quote, actual.fee(quote.quote.delay))
                    start = min(scores[t] for t in after.tariffs) > joint.EPS
                    row = potential(cfg, pair, receiver.batches[i], case, actual, quote.cost) if start else study.default()
                    row.update(style=style, authority=case.authority, quote=quote.cost, score=value, entered=start)
                    cost = row["paid"] + quote.cost
                    gross = row.get("gross", 0)
                    profiles[key].update(dict(quotes=1, started=int(start), gross=gross, paid=cost, net=gross - cost,
                                              accepted=int(row["accept"]), harmful=int(row["accept"] and gross < 0)))
                    trace[key].append(row)
            finally:
                pair.close()
        profiles[key] = dict(profiles[key])
    return dict(profiles=profiles, actions=trace, fit=study.files.sha(FIT.read_bytes()),
                source=study.files.sha(study.MANIFEST.read_bytes()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--fit", action="store_true")
    modes.add_argument("--record", action="store_true")
    args = parser.parse_args()
    cfg = study.files.load(study.PROTOCOL)
    if args.fit:
        item = freeze(cfg)
        study.record(FIT, item)
        print(item["selected"])
    else:
        summary = grade(cfg)
        summary = json.loads(json.dumps(summary))
        if args.record:
            study.record(OUT, summary)
        elif summary != study.files.load(OUT):
            raise ValueError("Transported admission scores did not reproduce")
        total = Counter()
        for values in summary["profiles"].values():
            total.update(values)
        print(dict(total))
