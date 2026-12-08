"""Isolate the joint delay law's contribution to planning informative schedules."""

import argparse
from collections import defaultdict
from itertools import product

import vintage_queue_contract_learning as learn
import vintage_queue_contract_learning_experiment as study
import vintage_queue_growth_window as growth

OUT = study.SUMMARY.with_name("vintage_queue_contract_learning_dependence.json")


def replace_revelation(arm, width, mode):
    """Change only the predicted chance of learning the contract, keeping both bills' means."""
    left, right = defaultdict(float), defaultdict(float)
    total_a, total_b = 0.0, 0.0
    for (a, b), mass in arm.distribution:
        left[learn.bucket(a, width)] += mass
        right[learn.bucket(b, width)] += mass
        total_a += a * mass
        total_b += b * mass
    if mode == "independent":
        return min(1.0, max(0.0, 1 - sum(left[k] * right[k] for k in left)))
    return float(learn.bucket(total_a, width) != learn.bucket(total_b, width))


def projected(forecast, rate, width, mode):
    arms = forecast.arms
    actual = forecast.statistics(rate, width)
    if mode == "joint":
        return actual
    return tuple(tuple((a, b, replace_revelation(arm, width, mode))
                       for (a, b, _), arm in zip(stats, conditional, strict=True))
                 for stats, conditional in zip(actual, arms, strict=True))


def paired_example():
    always = learn.Arm(4, (((1, 1), 1.0),))
    aligned = learn.Arm(3.62, (((0, 0), 0.5), ((4, 2), 0.5)))
    opposed = learn.Arm(3.62, (((0, 2), 0.5), ((4, 0), 0.5)))
    example = {}
    for name, coupled in (("aligned", aligned), ("opposed", opposed)):
        values = (always.statistics(1, 1), coupled.statistics(1, 1))
        plan, _ = learn.dispatch_plan(0.5, 0.5, (values, values), 0.12, 1, (), 1, 1)
        naive = (values[0], (*values[1][:2], replace_revelation(coupled, 1, "independent")))
        approximate, _ = learn.dispatch_plan(0.5, 0.5, (naive, naive), 0.12, 1, (), 1, 1)
        example[name] = dict(predicted_costs=values[1][:2], match_probability=1 - values[1][2],
                             schedule=plan.actions[0], independent_schedule=approximate.actions[0])
    return example


def run():
    for path, digest in study.files.load(study.SEAL).items():
        if study.files.sha((study.ROOT / path).read_bytes()) != digest:
            raise ValueError(f"Contract learning ablation input changed: {path}")
    cfg = study.files.load(study.PROTOCOL)
    pconf, cconf, qconf, _, base = study.prior.prior.prior.configs()
    qconf |= {"seed": cfg["seed"]}
    releases = study.files.load(study.queue.prior.PARENT.parent.prior.prior.PROTOCOL)["receiver_vintages"]
    assets = study.files.load(study.MANIFEST)["assets"]
    books = {code: tuple(growth.editions(study.archive.philly.archive, code, row, releases))
             for code, row in assets.items()}
    data = {k: tuple(study.queue.archived_batches(qconf, base, books, releases, k))
            for k in qconf["macro_profiles"]}
    data["edgar"] = tuple(sorted(study.queue.sec_batches(qconf, base), key=lambda b: b.authority.split("/")[1]))
    profiles = {}
    baseline = study.files.load(study.SUMMARY)["profiles"]
    rules = {"plain": study.choices()["F"], "tools": study.choices()["E"]}
    controls = {"plain": "bill_lookahead", "tools": "bill_tools_lookahead"}
    for term, layout in (("early", pconf["early_layout"]), ("late", qconf["layouts"]["elastic"])):
        for label, cases in data.items():
            sec = label == "edgar"
            days = tuple(x.authority.split("/")[1] if sec else x.authority for x in cases)
            origins = tuple(x.authority.split("/")[0] if sec else "macro" for x in cases)
            receiver = study.prior.prior.prior.Receiver(pconf, cconf, qconf, base, layout, cases, origins)
            market = study.collect(receiver, days, ((0, 1), tuple(layout["exports"])))
            for rate, width in product(cfg["rates"], cfg["bucket_widths"]):
                features = {mode: [projected(row.public, rate, width, mode) for row in market]
                            for mode in ("joint", "independent", "means")}
                for path in cfg["paths"]:
                    active = study.calendar_path(market, path)
                    key = f"{label}/{term}/rate{rate}/band{width}/{path}"
                    result = {}
                    for name, rule in rules.items():
                        result[name] = {mode: study.totals(study.rollout(market, x, cfg, rate, width, active, rule))
                                        for mode, x in features.items()}
                        if result[name]["joint"] != baseline[key][controls[name]]:
                            raise ValueError("The joint-law control differs from the sealed replay")
                    profiles[key] = result
    return dict(source=study.files.sha(study.SEAL.read_bytes()), paired=paired_example(), profiles=profiles)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    results = study.json.loads(study.json.dumps(run(), sort_keys=True))
    if args.record:
        study.record(OUT, results)
    elif results != study.files.load(OUT):
        raise ValueError("Dependence ablation did not reproduce")
    print(f"Verified dependency of learning value on joint delays in {len(results['profiles'])} replay panels")
