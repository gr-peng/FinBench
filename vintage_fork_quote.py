"""Measure the value of learning the successor contract at a paid-action fork."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import vintage_fork_learning as learner
import vintage_fork_learning_experiment as pilot
import vintage_intervention_experiment as interventions
import vintage_intervention_philadelphia as philly
import vintage_lifecycle_engine as life
import vintage_staggered_experiment as market

files = market.files
cohort = market.cohort
PROTOCOL = market.PROTOCOL.with_name("vintage_fork_quote_protocol.json")
MANIFEST = PROTOCOL.with_name("vintage_fork_quote_sources.json")
FIT = cohort.writers.OUT / "vintage_fork_quote_fit.json"
OUT = cohort.writers.OUT / "vintage_fork_quote.json.gz"
SUMMARY = cohort.writers.OUT / "vintage_fork_quote_summary.json"
SEAL = cohort.writers.OUT / "vintage_fork_quote_sha256.json"
FEE = 4
OFFERS = (0, 16)


class QuoteDesk:
    def __init__(self, offer, inverted=False):
        if offer not in OFFERS:
            raise ValueError("The booking notice requires a registered successor offer")
        self.offer = offer
        self.inverted = inverted
        self.paid = 0

    def buy(self):
        if self.paid:
            raise ValueError("Only one successor booking notice is available")
        self.paid = FEE
        return int((self.offer == 16) != self.inverted)


def branch(client, age, offer):
    world = client.world
    phases = list(world.phases)
    phases[age + 1] = replace(phases[age + 1], price=offer)
    return replace(client, world=life.Lifecycle(phases, world.initial, world.open_if_extended))


def execute(client, age, start, parent, regime, tree, desk, *, force=False, early=False):
    world = client.world

    def decision(public, regions, overlap, audit):
        visible = start[1] if early else public
        if force:
            value = desk.buy()
            return learner.act(tree, visible, lambda: value)
        return learner.act(tree, visible, desk.buy if desk is not None else None)

    actor = learner.ForkStream(world.phases[age], start[0], decision)
    for req in world.phases[age].requests:
        actor.run(req)
    selected = 3 if actor.strategy.break_even else 0
    exact = world.transition(age, start[0], selected)
    if actor.metrics["wrong"] or actor.metrics["unsupported"] or actor.cost != exact.cash or actor.raw.keys() != exact.observed:
        raise ValueError("The paid booking notice changed the acquisition engine")
    cost = start[2] + actor.cost
    observed = frozenset(actor.raw)
    for i in range(age + 1, len(world.phases)):
        a, _, _ = interventions.parent_action(world, i, observed, parent, regime)
        out = world.transition(i, observed, a)
        observed = out.observed
        cost += out.cash
    return cost, selected


def cases(editions, layout, parent, regime):
    age = layout["dispatch_age"]
    for key, client in market.clients(editions, layout, "stable"):
        start = learner.entry(client, age, parent, regime)
        if start is None:
            continue
        ref = None
        recorded = {}
        for offer in OFFERS:
            path = branch(client, age, offer)
            before, snapshot, alternate, regional = pilot.fixed_replays(path, age, start, parent, regime)
            actual = snapshot.fork, snapshot.cost, regional.cost, frozenset(snapshot.raw), frozenset(regional.raw)
            if ref is not None and actual != ref:
                raise ValueError("A successor contract changed received current-release evidence")
            ref = actual
            recorded[offer] = path, before, alternate
        yield key, start, ref[0], recorded


def registration():
    home = cohort.writers.ROOT
    return {str(p.relative_to(home)): files.sha(p.read_bytes()) for p in
            (PROTOCOL, pilot.FIT, pilot.SEAL, home / "vintage_fork_quote.py")}


def train():
    origins = pilot.developmental_assets()
    stock = files.load(market.PROTOCOL)
    fields = files.load(pilot.PROTOCOL)["training"]["surfaces"]["late"]
    pubs = {s: list(philly.editions(s, c, stock["vintages"])) for s, c in origins.items()}
    rows = []
    for key, _, fork, matched in cases(pubs, stock["arrival"], pilot.operator(), "ordinary"):
        if fork is None:
            continue
        for offer, (_, before, after) in matched.items():
            rows.append(learner.Row(key.split("/", 1)[0], fork, after - before, int(offer == 16), FEE))
    fitted = {"registered": registration(), "rows": len(rows), "origins": {s: f["sha256"] for s, f in origins.items()},
              "hidden": learner.select(rows, fields, False), "booking": learner.select(rows, fields, True)}
    interventions.scope.recorded(FIT, fitted)
    return fitted


def download(spec):
    if files.load(FIT)["registered"] != registration():
        raise ValueError("Booking policies must be frozen first")
    with ThreadPoolExecutor(max_workers=2) as loaders:
        assets = dict(loaders.map(philly.acquire, spec["holdout"]["codes"].items()))
    interventions.scope.recorded(MANIFEST, {"fit": files.sha(FIT.read_bytes()), "assets": assets})
    print(f"Pinned {len(assets)} independent booking-test workbooks", flush=True)


def evaluate(spec, model):
    manifest = files.load(MANIFEST)
    if manifest["fit"] != files.sha(FIT.read_bytes()) or set(manifest["assets"]) != set(spec["holdout"]["codes"]):
        raise ValueError("The paired receiver does not match the frozen booking experiment")
    books = {s: list(philly.editions(s, m, spec["holdout"]["vintages"])) for s, m in manifest["assets"].items()}
    stock = files.load(market.PROTOCOL)["arrival"]
    age, parent = stock["dispatch_age"], pilot.operator()
    previous = files.load(pilot.FIT)["models"]
    result, ambiguity, witnesses = defaultdict(Counter), defaultdict(Counter), {}
    for regime in ("ordinary", "limited_index"):
        for key, start, fork, pair in cases(books, stock, parent, regime):
            source = key.split("/", 1)[0]
            delta = {p: a - b for p, (_, b, a) in pair.items()}
            value = min(0, sum(delta.values())) - sum(min(0, z) for z in delta.values())
            if value:
                witnesses[f"{regime}/{key}"] = {"prefix": fork, "no_snapshot": delta[0], "cheap_snapshot": delta[16],
                                                "paired_regret_without_quote": value}
            for group in ("all", source):
                ambiguity[f"{regime}/{group}"].update(pairs=1, forks=int(fork is not None), conflicting=int(value > 0),
                                                       unavoidable_regret_without_quote=value)
            for offer, (client, baseline, alternative) in pair.items():
                labels = {"previous_early": (previous["early"]["tree"], False, False, False),
                          "previous_late": (previous["late"]["tree"], False, False, False),
                          "hidden": (model["hidden"]["tree"], False, False, False),
                          "selective_booking": (model["booking"]["tree"], True, False, False),
                          "mandatory_booking": (model["booking"]["tree"], True, True, False),
                          "incorrect_booking": (model["booking"]["tree"], True, False, True),
                          "oracle_same_prefix": (int(sum(delta.values()) < 0), False, False, False),
                          "oracle_branch": (int(delta[offer] < 0), False, False, False)}
                checked = {}
                for name, (tree, enabled, force, wrong) in labels.items():
                    desk = QuoteDesk(offer, wrong) if enabled else None
                    spent, chosen = execute(client, age, start, parent, regime, tree, desk, force=force,
                                            early=name == "previous_early")
                    if spent != (baseline if chosen == 3 else alternative):
                        raise ValueError("The booking decision escaped both matched operational paths")
                    fee = desk.paid if desk is not None else 0
                    checked[name] = chosen, spent
                    for group in ("all", source):
                        result[f"{regime}/{group}/{offer}/{name}"].update(
                            cases=1, edited=int(chosen == 0), bills=spent, fee=fee, purchases=int(fee != 0),
                            savings=baseline - spent - fee, regret=spent + fee - min(baseline, alternative),
                            operational_harm=int(spent > baseline), net_harm=int(spent + fee > baseline),
                        )
                if checked["selective_booking"] != checked["mandatory_booking"]:
                    raise ValueError("Omitting a non-pivotal quote changed a decision")
        print(f"Verified paired future-offer learning on {regime}", flush=True)
    return {"metrics": dict(result), "ambiguity": dict(ambiguity), "conflicting_pairs": witnesses}


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    stage = args.add_mutually_exclusive_group()
    for option in ("fit", "download", "record"):
        stage.add_argument(f"--{option}", action="store_true")
    mode = args.parse_args()
    spec = files.load(PROTOCOL)
    if mode.download:
        download(spec)
    else:
        selected = train()
        if mode.fit:
            print(f"Froze booking and roster-only policies using {selected['rows']} development branch outcomes", flush=True)
        else:
            results = evaluate(spec, selected)
            files.save(OUT, results)
            files.save(SUMMARY, {k: v for k, v in results.items() if k != "conflicting_pairs"})
            root = cohort.writers.ROOT
            files_for_seal = [PROTOCOL, FIT, MANIFEST, OUT, SUMMARY, root / "vintage_fork_quote.py",
                              *(philly.archive.RAW / a["file"] for a in files.load(MANIFEST)["assets"].values())]
            checks = {str(p.relative_to(root)): files.sha(p.read_bytes()) for p in files_for_seal}
            if mode.record:
                interventions.scope.recorded(SEAL, checks)
            elif files.load(SEAL) != checks:
                raise ValueError("The frozen booking results did not reproduce")
