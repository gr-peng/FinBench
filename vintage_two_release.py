"""Audit cross-release externalities of first-stage financial archive acquisition."""

import argparse
from collections import Counter, defaultdict
from itertools import islice, product

import vintage_stream_data as data
import vintage_stream_engine as engine
import vintage_stream_experiment as reference

writers = data.writers
PROTOCOL = writers.PROTOCOL.with_name("vintage_two_release_protocol.json")
OUT = writers.OUT / "vintage_two_release.json"
SEAL = writers.OUT / "vintage_two_release_sha256.json"
POLICIES = ("shared_hybrid", "regional", "index_upfront", "snapshot")


def execute(past, current, earlier, reqs, n, fees, name):
    actor = engine.Stream(engine.Source(past, current), earlier, fees, engine.STRATEGIES[name])
    for q in islice(reqs, n):
        actor.run(q)
    if actor.metrics["wrong"] or actor.metrics["unsupported"]:
        raise ValueError("An acquisition path emitted an unsupported result")
    return actor.cost, actor.raw


def portfolios(march, june, september, earlier, req_a, req_b, n, m, final_price):
    first_fees = engine.Tariffs(snapshot=64, block=1, index=8)
    second_fees = engine.Tariffs(snapshot=final_price or 1, block=1, index=8)
    final_menu = POLICIES if final_price else POLICIES[:-1]
    costs = {}
    local = {}
    for entry in POLICIES:
        before, stored = execute(march, june, earlier, req_a, n, first_fees, entry)
        previous = data.Earlier(stored, {}, 0, 0, 0)
        local[entry] = before
        for method in final_menu:
            after, _ = execute(june, september, previous, req_b, m, second_fees, method)
            costs[entry, method] = before, after, len(stored)
    least = min(local.values())
    # Give ties in the first-stage decision the favorable later price.
    greedy = min((k for k in costs if local[k[0]] == least), key=lambda k: (sum(costs[k][:2]), k))
    joint = min(costs, key=lambda k: (sum(costs[k][:2]), k))
    return greedy, joint, costs


def run():
    original = list(data.editions())
    pairs = [(original[i], original[i + 1]) for i in (0, 2)]
    totals = defaultdict(Counter)
    witnesses = {}
    for ((series, march, june, windows_a), (_, middle, september, windows_b)) in pairs:
        if june != middle:
            raise ValueError("Expected adjacent versions from the same series")
        alias = series.split("/")[0]
        for a, b, seed in product(data.FAMILIES, data.FAMILIES, data.SEEDS):
            req_a, audits = data.schedule(windows_a, a, seed)
            req_b, _ = data.schedule(windows_b, b, seed)
            earlier = data.earlier_reads(march, audits)
            for n, m, price in product((4, 16), (16, 64), (16, 64, 160, None)):
                g, j, costs = portfolios(march, june, september, earlier, req_a, req_b, n, m, price)
                greedy, joint = [sum(costs[k][:2]) for k in (g, j)]
                tag = f"{alias}/{price if price is not None else 'no_snapshot'}"
                stats = totals[tag]
                stats["comparisons"] += 1
                stats["strict"] += greedy > joint
                stats["first_buy_joint"] += j[0] == "snapshot" and g[0] != "snapshot"
                stats["myopic_total"] += greedy
                stats["joint_total"] += joint
                gap = greedy - joint
                if gap > witnesses.get(tag, {}).get("difference", 0):
                    witnesses[tag] = dict(
                        difference=gap, first_family=a, second_family=b, seed=seed,
                        horizons=[min(n, len(req_a)), min(m, len(req_b))],
                        myopic=list(g), joint=list(j),
                        costs={"/".join(key): dict(first=v[0], second=v[1], retained=v[2])
                               for key, v in costs.items()})
    writers.files.save(OUT, dict(costs=totals, witnesses=witnesses))
    return sum(x["comparisons"] for x in totals.values())


def signatures():
    paths = [OUT, PROTOCOL, reference.SEAL, writers.ROOT / "vintage_two_release.py"]
    return {str(p.relative_to(writers.ROOT)): writers.files.sha(p.read_bytes()) for p in paths}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--record", action="store_true")
    args = p.parse_args()
    n = run()
    checks = signatures()
    if args.record:
        if SEAL.exists():
            raise ValueError("Two-release reference already exists")
        writers.files.save(SEAL, checks)
    elif SEAL.exists() and checks != writers.files.load(SEAL):
        raise ValueError("Two-release replay differs")
    print(f"Checked {n} two-release choices with correctly versioned carryover")
