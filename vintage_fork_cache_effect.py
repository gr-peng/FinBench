"""Locate the last release needed to distinguish the costs of two fork actions."""

import argparse
from collections import Counter, defaultdict
from dataclasses import replace
from itertools import product

import vintage_fork_quote_value as valuation

quote = valuation.quote
market = valuation.market
files = valuation.files
OUT = valuation.OUT.with_name("vintage_fork_cache_effect.json.gz")
SUMMARY = valuation.SUMMARY.with_name("vintage_fork_cache_effect_summary.json")
SEAL = valuation.SEAL.with_name("vintage_fork_cache_effect_sha256.json")


def cost_until_merge(world, age, entered, parent, regime):
    left = world.transition(age, entered, 3)
    right = world.transition(age, entered, 0)
    costs = [right.cash - left.cash]
    merge = age if left.observed == right.observed else None
    count_only = set()
    snapshot_barrier = False
    for i in range(age + 1, len(world.phases)):
        if merge is not None:
            break
        if len(left.observed) == len(right.observed):
            count_only.add(i - age)
        default, _, _ = quote.interventions.parent_action(world, i, left.observed, parent, regime)
        other, _, _ = quote.interventions.parent_action(world, i, right.observed, parent, regime)
        if default == other == quote.life.POLICIES.index("snapshot"):
            costs.append(0)
            merge = i
            snapshot_barrier = True
            break
        left = world.transition(i, left.observed, default)
        right = world.transition(i, right.observed, other)
        costs.append(right.cash - left.cash)
        if left.observed == right.observed:
            merge = i
    return costs, None if merge is None else merge - age, sorted(count_only), snapshot_barrier


def prolonged_outage(client, age, start, parent, regime):
    world = client.world
    phases = (*world.phases[:age + 1], *(replace(phase, price=0) for phase in world.phases[age + 1:]))
    altered = replace(client, world=quote.life.Lifecycle(phases, world.initial, world.open_if_extended))
    snapshot, first, regional, _ = valuation.first.fixed_replays(altered, age, start, parent, regime)
    return altered, snapshot, regional, first.fork


def evaluate():
    plan = files.load(market.PROTOCOL)["arrival"]
    age = plan["dispatch_age"]
    parent = valuation.first.operator()
    observed = files.load(valuation.OUT)["rows"]
    effects, stats = {}, defaultdict(Counter)
    for (partition, books), regime in product(valuation.load_sources(), ("ordinary", "limited_index")):
        for key, start, prefix, pair in quote.cases(books, plan, parent, regime):
            case = f"{partition}/{regime}/{key}"
            if prefix is None:
                continue
            client, snapshot, regional, fixed_prefix = prolonged_outage(pair[0][0], age, start, parent, regime)
            if fixed_prefix != prefix:
                raise ValueError("A prolonged outage changed evidence available at the fork")
            costs = {}
            for offer, (branch, snapshot, regional) in (*pair.items(), ("prolonged_outage", (client, snapshot, regional))):
                world = branch.world
                components, merge, same_count, barrier = cost_until_merge(world, age, start[0], parent, regime)
                full = len(world.phases) - age
                effect = sum(components)
                fixed_two = sum(components[:2])
                if effect != regional - snapshot or (offer in quote.OFFERS and effect != observed[case]["delta"][str(offer)]):
                    raise ValueError("Merging equal states changed the exact full-replay estimate")
                costs[str(offer)] = dict(deltas=components, cache_merge=merge, equal_size_only=same_count,
                                         snapshot_barrier=barrier)
                for group in ("all", key.split("/", 1)[0]):
                    row = stats[f"{partition}/{regime}/{group}/{offer}"]
                    row.update(forks=1, full_pair_releases=full, replayed_pair_releases=len(components) - int(barrier),
                               tail_omitted_pair_releases=full - len(components),
                               snapshot_barriers=int(barrier),
                               first_step_regional=int(components[0] < 0), lifetime_regional=int(effect < 0),
                               first_step_regressions=int(components[0] < 0 < effect),
                               first_step_missed_gains=int(effect < 0 <= components[0]),
                               fixed_two_abs_error=abs(fixed_two - effect),
                               fixed_two_direction_errors=int((fixed_two < 0) != (effect < 0)),
                               fixed_two_regret=(effect if fixed_two < 0 else 0) - min(0, effect),
                               equal_size_unequal_cache=int(bool(same_count)))
                    row[f"merge_{merge}"] += 1
            effects[case] = costs
    return {"summary": dict(stats), "effects": effects}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    results = evaluate()
    files.save(OUT, results)
    files.save(SUMMARY, results["summary"])
    home = market.cohort.writers.ROOT
    entries = (OUT, SUMMARY, valuation.SEAL, home / "vintage_fork_cache_effect.py")
    fingerprints = {str(p.relative_to(home)): files.sha(p.read_bytes()) for p in entries}
    if args.record:
        quote.interventions.scope.recorded(SEAL, fingerprints)
    elif files.load(SEAL) != fingerprints:
        raise ValueError("Cache merge analysis failed archive replay")
    print(f"Verified cache effects through deterministic merge on {len(results['effects'])} fork pairs", flush=True)
