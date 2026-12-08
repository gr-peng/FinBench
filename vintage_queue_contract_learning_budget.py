"""Compare registry selection with equal-cost uniform and evenly spaced lookups."""

import argparse
from itertools import groupby, product
from random import Random

import vintage_queue_contract_learning as learn
import vintage_queue_contract_learning_experiment as study
import vintage_queue_growth_window as growth

OUT = study.SUMMARY.with_name("vintage_queue_contract_learning_budget.json")
SEEDS = tuple(range(4401, 4417))


def placed(n, budget):
    return {(2 * j + 1) * n // (2 * budget) for j in range(budget)}


def committed(cases, forecasts, cfg, rate, width, active, appointments):
    """Appointments are fixed before dispatch; feedback from this date is deferred."""
    p, count, total, regret = 0.5, 0, 0, 0
    hazard, fee = cfg["hazard"], cfg["registry_fee"]
    for index, (day, group) in enumerate(groupby(enumerate(zip(cases, forecasts, strict=True)),
                                                key=lambda item: item[1][0].day)):
        p = learn.predict(p, hazard) if index else p
        posterior = p
        real = active[day]
        for i, (row, public) in group:
            scheduled = i in appointments
            prior = float(real) if scheduled else p
            plan, _ = learn.dispatch_plan(prior, row.public.q, public, hazard, 0, (), row.public.fee, fee)
            selected = plan.actions[0]
            actual = row.base[selected] + rate * row.delays[selected][real]
            regret += actual - min(row.base[a] + rate * row.delays[a][real] for a in (0, 1))
            actual_bucket = learn.bucket(row.delays[selected][real], width)
            posterior = learn.reconcile(float(real) if scheduled else posterior,
                                        row.delays[selected], actual_bucket, width)
            count += scheduled
            total += actual + fee * scheduled
        p = posterior
    if count != len(appointments):
        raise ValueError("Matched lookup budget differs from the actual appointment charges")
    return dict(cost=total, regret=regret, calls=count)


def evaluate():
    for rel, checksum in study.files.load(study.SEAL).items():
        if study.files.sha((study.ROOT / rel).read_bytes()) != checksum:
            raise ValueError(f"Registry budget input changed: {rel}")
    cfg = study.files.load(study.PROTOCOL)
    pconf, cconf, qconf, _, base = study.prior.prior.prior.configs()
    qconf |= {"seed": cfg["seed"]}
    releases = study.files.load(study.queue.prior.PARENT.parent.prior.prior.PROTOCOL)["receiver_vintages"]
    assets = study.files.load(study.MANIFEST)["assets"]
    books = {key: tuple(growth.editions(study.archive.philly.archive, key, row, releases))
             for key, row in assets.items()}
    cases = {key: tuple(study.queue.archived_batches(qconf, base, books, releases, key))
             for key in qconf["macro_profiles"]}
    cases["edgar"] = tuple(sorted(study.queue.sec_batches(qconf, base), key=lambda b: b.authority.split("/")[1]))
    profiles = {}
    summary = study.files.load(study.SUMMARY)["profiles"]
    for term, layout in (("early", pconf["early_layout"]), ("late", qconf["layouts"]["elastic"])):
        for name, batches in cases.items():
            sec = name == "edgar"
            days = tuple(b.authority.split("/")[1] if sec else b.authority for b in batches)
            origins = tuple(b.authority.split("/")[0] if sec else "macro" for b in batches)
            receiver = study.prior.prior.prior.Receiver(pconf, cconf, qconf, base, layout, batches, origins)
            market = study.collect(receiver, days, ((0, 1), tuple(layout["exports"])))
            for rate, width in product(cfg["rates"], cfg["bucket_widths"]):
                forecasts = [row.public.statistics(rate, width) for row in market]
                for path in cfg["paths"]:
                    tag = f"{name}/{term}/rate{rate}/band{width}/{path}"
                    target = summary[tag]["bill_registry"]
                    n, budget = len(market), target["registry"]
                    active = study.calendar_path(market, path)
                    periodic = committed(market, forecasts, cfg, rate, width, active, placed(n, budget))
                    random = {str(seed): committed(market, forecasts, cfg, rate, width, active,
                                                  set(Random(seed).sample(range(n), budget))) for seed in SEEDS}
                    profiles[tag] = dict(target=target["cost"], budget=budget, periodic=periodic, random=random)
    return dict(source=study.files.sha(study.SEAL.read_bytes()), profiles=profiles)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    output = evaluate()
    if args.record:
        study.record(OUT, output)
    elif output != study.files.load(OUT):
        raise ValueError("Matched registry budget replay did not reproduce")
    print(f"Verified matched registry budgets in {len(output['profiles'])} panels")
