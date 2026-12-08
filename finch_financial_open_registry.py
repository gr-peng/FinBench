"""Test when a learned capability registry can still authorize decisions after a new backend arrives."""

import argparse
from collections import Counter, defaultdict
from itertools import combinations, product
import json

import finch_financial_loss_experiment as study


engine = study.engine
REPORT = study.REPORT.with_name("finch_financial_open_registry.json")
UNAVAILABLE = "!UNAVAILABLE"


def normalize(signature):
    return {family: engine.OK if status == engine.OK else UNAVAILABLE for family, status in signature.items()}


def registry(known, mode):
    if mode not in ("seen", "pairs", "marginals", "binary"):
        raise ValueError("Unknown capability registry model")
    if mode == "seen":
        return known.copy()
    families = tuple(next(iter(known.values())))
    domains = [sorted({outcome[family] for outcome in known.values()}) if mode != "binary"
               else (engine.OK, UNAVAILABLE) for family in families]
    pairs = {pair: {tuple(sig[f] for f in pair) for sig in known.values()} for pair in combinations(families, 2)}
    closure = known.copy()
    for possible in product(*domains):
        signature = dict(zip(families, possible))
        if signature in known.values():
            continue
        if mode == "pairs" and any(tuple(signature[f] for f in pair) not in observed for pair, observed in pairs.items()):
            continue
        closure["possible/" + "".join("1" if s == engine.OK else "0" for s in possible)] = signature
    return closure


class WorldProvider(engine.Provider):
    """Sign a public registry while observations and settlement come from the physical fixture."""

    def __init__(self, public, physical, offers, actual, prices):
        if not set(actual) <= physical.keys():
            raise ValueError("Some physical backend fixtures are missing")
        super().__init__("unseen-backend", public, offers, (next(iter(public)),) * len(offers), prices)
        self.actual, self.physical = actual, physical

    def start(self, index):
        super().start(index)
        self.decision = engine.QuotedDecision(self.offers[index], self.physical)


def measure_episode(environment, nominal, budget):
    policy = engine.Policy("loss", budget, decision_quote=True, feedback=True)
    ledger = engine.Ledger(environment, environment.open(), policy)
    ledger.nominal = tuple(nominal)
    score = Counter(views=0, new_views=0, evidence_ticks=0, regret_ticks=0, new_regret_ticks=0, contradictions=0,
                    unfinished=0, uncertified_settlement=0, bound_exceeded=0, worst_spell_regret=0)
    spell, previous, witness = 0, None, None
    for view, actual in enumerate(environment.actual):
        if previous != actual:
            previous, spell = actual, 0
        environment.start(view)
        ledger.start(view)
        settled = False
        try:
            while (query := ledger.next_query()) is not None:
                receipt = environment.request(query)
                score["evidence_ticks"] += environment.prices.charge(query)
                ledger.read(receipt, query)
            action = ledger.recommend()
            ledger.authorize(action)
            settlement = environment.settle(action)
            settled = True
            regret = environment.decision.losses[actual][engine.ACTIONS.index(action)]
            spell += regret
            score.update(views=1, new_views=int(actual not in nominal), regret_ticks=regret,
                         new_regret_ticks=regret if actual not in nominal else 0)
            score["worst_spell_regret"] = max(score["worst_spell_regret"], spell)
            if spell > budget and witness is None:
                score["bound_exceeded"] = 1
                witness = dict(view=view, offer=environment.offers[view].body, action=action, true_regret=regret,
                               actual=actual, spell_regret=spell, compatible=ledger.worlds)
            ledger.read(settlement, ("settle", action))
        except ValueError as error:
            if str(error) != "Evidence contradicts the within-view registry":
                raise
            score.update(contradictions=1, unfinished=len(environment.offers) - score["views"],
                         uncertified_settlement=int(settled))
            break
    return dict(score), witness


def splits(observed):
    for holdout in observed:
        yield "observed", holdout, {w: sig for w, sig in observed.items() if w != holdout}, observed
    joined = observed["calc_native"] | {"sheet_here": UNAVAILABLE, "system_metadata": UNAVAILABLE}
    new_marginal = observed["calc_native"] | {"row_here": UNAVAILABLE}
    yield "controlled", "new_combination", observed, {**observed, "new_combination": joined}
    yield "controlled", "new_marginal", observed, {**observed, "new_marginal": new_marginal}


def measure():
    spec, exact, archives, _ = study.inputs()
    observed = {world: normalize(signature) for world, signature in exact.items()}
    prices = engine.Prices(**spec["prices"]["cheap_action_quote"])
    collection, examples = defaultdict(list), {}
    modes = ("seen", "pairs", "marginals", "binary")
    for source, held, known, physical in splits(observed):
        near = min(known, key=lambda w: sum(known[w][f] != status for f, status in physical[held].items()))
        registries = {mode: registry(known, mode) for mode in modes}
        for archive, layout, budget in product(archives, spec["layouts"], (0, 4)):
            offers = study.offers(archives[archive], spec["layouts"][layout], spec["invoice_ticks_per_unit"])
            episode = study.finch.expand(((0, near), (len(offers) // 3, held), (2 * len(offers) // 3, near)), len(offers))
            for mode, public in registries.items():
                provider = WorldProvider(public, physical, offers, episode, prices)
                totals, witness = measure_episode(provider, known, budget)
                cover = physical[held] in public.values()
                totals.update(scheduled=len(offers), scheduled_new=episode.count(held), episodes=1, registry_size=len(public),
                              modeled_episodes=int(cover))
                if cover and (totals["unfinished"] or totals["contradictions"] or witness):
                    raise AssertionError("A represented profile was not safely handled")
                for key in ((source, budget, mode), (held, budget, mode)):
                    collection[key].append(totals)
                    if witness and "/".join(map(str, key)) not in examples:
                        examples["/".join(map(str, key))] = dict(archive=archive, layout=layout, **witness)
    return dict(modes=list(modes), budgets=[0, 4], loss_baseline="Best action on the actual physical profile",
                summary={"/".join(map(str, key)): study.rollup(rows) for key, rows in collection.items()},
                first_violations=examples)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    result = json.loads(json.dumps(measure()))
    if parser.parse_args().record:
        study.save(REPORT, result)
    elif study.load(REPORT) != result:
        raise ValueError("The open-registry replay changed")
    for name in ("observed", "controlled", "new_combination", "new_marginal"):
        for budget in result["budgets"]:
            print(name, budget, {m: tuple(result["summary"][f"{name}/{budget}/{m}"][k]
                                         for k in ("views", "unfinished", "evidence_ticks",
                                                   "bound_exceeded", "worst_spell_regret"))
                                  for m in result["modes"]})
