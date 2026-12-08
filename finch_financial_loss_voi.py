"""Compare myopic and exact Bayesian information value under the same evidence menu."""

import argparse
from collections import Counter, defaultdict
from functools import cache
from itertools import product

import finch_financial_loss_experiment as study


engine = study.engine
REPORT = study.REPORT.with_name("finch_financial_loss_voi.json")
DIVA = "https://arxiv.org/abs/2610.32181"


def choose(ledger, weights, *, lookahead):
    queries = [("full", None), *(("point", f) for f in next(iter(ledger.signatures.values()))), ("decision", None)]

    def stop(worlds):
        costs = [sum(weights[w] * ledger.decision.losses[w][index] for w in worlds)
                 for index in range(len(engine.ACTIONS))]
        index = min(range(len(costs)), key=costs.__getitem__)
        return costs[index], engine.ACTIONS[index]

    @cache
    def plan(worlds):
        best_cost, best_step = stop(worlds)
        for query in queries:
            branches = ledger.decision.partitions(worlds, query)
            if len(branches) == 1:
                continue
            inquiry = ledger.prices.charge(query) * sum(weights[w] for w in worlds)
            continuation = sum((plan(branch) if lookahead else stop(branch))[0] for branch in branches)
            if inquiry + continuation < best_cost - 1e-10:
                best_cost, best_step = inquiry + continuation, query
        return best_cost, best_step

    return plan(ledger.worlds)[1]


def run(provider, reset, lookahead):
    ledger = engine.Ledger(provider, provider.open(), engine.Policy("sticky", feedback=True))
    count = len(ledger.signatures)
    posterior = dict.fromkeys(ledger.signatures, 1 / count)
    previous, spell, worst = None, 0, 0
    score = Counter()
    for index, actual in enumerate(provider.actual):
        if previous != actual:
            previous, spell = actual, 0
        weights = {w: (1 - reset) * mass + reset / count for w, mass in posterior.items()}
        provider.start(index)
        ledger.start(index)
        while isinstance(step := choose(ledger, weights, lookahead=lookahead), tuple):
            ledger.read(provider.request(step), step)
        ledger.authorize(step)
        paid = ledger.read(provider.settle(step), ("settle", step))
        denominator = sum(weights[w] for w in ledger.worlds)
        posterior = {w: (weights[w] / denominator if w in ledger.worlds else 0) for w in weights}
        regret = paid - min(ledger.decision.costs[actual])
        spell += regret
        worst = max(worst, spell)
        score.update(views=1, paid_ticks=paid, regret_ticks=regret, wrong=int(regret > 0))
    score["evidence_ticks"] = ledger.metrics["evidence_ticks"]
    score["avoidable_ticks"] = score["regret_ticks"] + score["evidence_ticks"]
    score["worst_spell_regret"] = worst
    return dict(score)


def measure():
    spec, signatures, archives, _ = study.inputs()
    result = defaultdict(dict)
    for price, reset, lookahead in product(spec["prices"], (0.05, 0.25, 1.0), (False, True)):
        cases = []
        for archive, layout, schedule in product(archives, spec["layouts"], spec["schedules"]):
            sequence = study.offers(archives[archive], spec["layouts"][layout], spec["invoice_ticks_per_unit"])
            switches = [(percent * len(sequence) // 100, world) for percent, world in spec["schedules"][schedule]]
            route = study.finch.expand(switches, len(sequence))
            provider = engine.Provider("decision-voi", signatures, sequence, route, engine.Prices(**spec["prices"][price]))
            cases.append(run(provider, reset, lookahead))
        label = f"{'voi_dp' if lookahead else 'voi_myopic'}/{reset:.2f}"
        result[price][label] = study.rollup(cases)
    return dict(prior="Each view keeps posterior mass with 1-hazard and independently redraws uniformly otherwise",
                evidence="Exact outcome likelihoods from registered signatures; post-action authenticated invoice also conditions",
                reference=DIVA, totals=dict(result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    result = measure()
    if parser.parse_args().record:
        study.save(REPORT, result)
    elif study.load(REPORT) != result:
        raise ValueError("The Bayesian decision evidence comparison changed")
    for price, rows in result["totals"].items():
        print(price, {k: (v["avoidable_ticks"], v["worst_spell_regret"]) for k, v in rows.items()})
