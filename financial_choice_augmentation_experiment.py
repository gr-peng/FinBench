"""Independent controls for priced complementarity of licensed and private evidence."""

import argparse
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

from financial_choice_overlap_experiment import summarize
from financial_choice_proof import Alternative, Quote, Tier
from financial_choice_retry import (
    RETRY_AUGMENTED,
    RETRY_BASE,
    RETRY_BRANCH,
    RETRY_LAZY_OVERLAP,
)
from financial_choice_retry_experiment import Episode, Phase, dialect_replay
from financial_choice_rpc_experiment import ROOT, Bundle
from financial_choice_schedule import ProtectedSchedule
from financial_choice_supplier import DIALECTS
from sqlite_financial_contract_transfer import billing

OUT = ROOT / "financial_choice_augmentation.json"
TRACES = ROOT / "financial_choice_augmentation_traces.json"
BOUND = ROOT / "financial_choice_augmentation_bound.json"
DIAGNOSTIC = ROOT / "financial_choice_supplement_budget_diagnostic.json"
MODES = (RETRY_BASE, RETRY_BRANCH, RETRY_LAZY_OVERLAP, RETRY_AUGMENTED)


def panel():
    dialects = tuple(DIALECTS)
    shapes = product((1, 2), ("bridge", "memo"), (0, 1), ("none", "short", "exact", "spare"), ((1, 3), (2, 4)))
    for i, (width, product_role, bit, slack_group, prices) in enumerate(shapes):
        licensed = tuple(f"approved-{j}" for j in range(width))
        fees = (2, 3)[:width]
        target = sum(fees)
        slack = {"none": 0, "short": target - 1, "exact": target, "spare": target + 2}[slack_group]
        rates = {"old": 1} | dict(zip(licensed, fees, strict=True))
        roles = ("old", "bridge", "unseen", "memo", "aux", *licensed)
        a_tier = Tier(5, 1, tuple(int(role == "old") for role in roles))
        b_tiers = tuple(Tier(8, width + 1, tuple(int(role in (*licensed, extra)) for role in roles))
                        for extra in ("bridge", "unseen"))
        quote = Quote(f"complement-{width}", roles, 20, (
            Alternative("a", 4, (a_tier,)), Alternative("b", 3, b_tiers),
        ))
        catalog = (("first", "aggregate", ("aux",), prices[0]),
                   ("later", "aggregate", ("aux", product_role), prices[1]))
        bundle = Bundle(quote, tuple(f"baseline:{field}" for field in roles), tuple(f"later:{field}" for field in roles),
                        rates, "complement", dialects[i % len(dialects)], ())
        phase = Phase("initial", 1 + sum(prices), catalog, (1,) * len(roles), (0, bit, 0, 1, 1, *((1,) * width)))
        yield Episode(f"complement-{i}", bundle, f"complement-{product_role}-{bit}-{slack_group}", rates,
                      ("a", "b"), sum(prices), slack, (phase,), rank="cheapest")


def observable_without_later(episode):
    phase, = episode.phases
    public_roles = set(episode.rates).union(phase.catalog[0][2])
    return tuple((i, bit) for i, (role, bit) in enumerate(zip(episode.bundle.quote.required, phase.after, strict=True))
                 if role in public_roles)


def certifiable_from(episode, observed):
    quote = episode.bundle.quote
    known = dict(observed)
    missing = [i for i in range(len(quote.required)) if i not in known]
    forced = set(episode.choices)
    for unknown in product((0, 1), repeat=len(missing)):
        world = known | dict(zip(missing, unknown, strict=True))
        prices = quote.prices(tuple(world[i] for i in range(len(quote.required))))
        cheapest = min(prices.values())
        forced = {name for name in forced if prices[name] == cheapest}
        if not forced:
            break
    return bool(forced)


def retention_bound(episodes, rows):
    """Count necessary purchases in paired worlds that share all earlier evidence."""
    indexed = {row["episode"]: row["modes"] for row in rows}
    pairs = defaultdict(list)
    for episode in episodes:
        phase, = episode.phases
        observed = observable_without_later(episode)
        key = (episode.bundle.quote, phase.catalog, tuple(episode.rates.items()), episode.headroom, observed)
        pairs[key].append(episode)
    needed = unproductive = guarded = successful_pairs = 0
    for group in pairs.values():
        if len(group) != 2:
            raise ValueError("An indistinguishability pair must have two possible private outcomes")
        reference = [indexed[episode.name][RETRY_BRANCH]["correct"] for episode in group]
        for episode in group:
            guarded += any(row[0] == "later" for step in indexed[episode.name][RETRY_AUGMENTED]["chain"]
                           for row in step["purchases"])
        if any(reference) and not certifiable_from(group[0], observable_without_later(group[0])):
            needed += len(group)
            unproductive += sum(not effect for effect in reference)
            successful_pairs += 1
    return {"pairs": len(pairs), "pairs_with_required_purchase": successful_pairs, "required_purchases": needed,
            "required_purchases_without_effect": unproductive, "guarded_purchases": guarded}


def run():
    episodes = list(panel())
    with TemporaryDirectory(prefix="priced-evidence-complementarity-") as directory, ThreadPoolExecutor(max_workers=2) as pool:
        tasks = [pool.submit(dialect_replay, Path(directory) / dialect, dialect,
                             [episode for episode in episodes if episode.bundle.dialect == dialect], MODES)
                 for dialect in DIALECTS]
        rows = [row for task in tasks for row in task.result()]
    return json.loads(json.dumps(summarize(rows))), json.loads(json.dumps(rows)), retention_bound(episodes, rows)


def replay_budget_diagnostic():
    fixture = billing.load(DIAGNOSTIC)
    quote = Quote.from_json(fixture["quote"])
    results = {}
    for limit in fixture["allowances"]:
        solver = ProtectedSchedule(quote, quote.actions, fixture["rates"], fixture["order"],
                                   "isolate_branch", fixture["proof_limit"])
        posted = solver.probe(fixture["before"], fixture["truth"].__getitem__, allowance=int(limit))
        results[limit] = {"posted": posted, "reads": list(solver.observations), "fee": solver.fee}
    if results != fixture["allowances"]:
        raise ValueError("The frozen larger-allowance diagnostic changed")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--record", action="store_true")
    modes.add_argument("--budget-diagnostic", action="store_true")
    args = parser.parse_args()
    if args.budget_diagnostic:
        print(json.dumps(replay_budget_diagnostic()))
        raise SystemExit(0)
    report, rows, bound = run()
    if args.record:
        billing.save(OUT, report)
        billing.save(TRACES, rows)
        billing.save(BOUND, bound)
    elif billing.load(OUT) != report or billing.load(TRACES) != rows or billing.load(BOUND) != bound:
        raise ValueError("The frozen complementarity replay changed")
    print(json.dumps({key: row for key, row in report["outcomes"].items() if key.startswith("complement/")}))
