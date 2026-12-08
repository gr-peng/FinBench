"""Grade how much a better choice of the next shadow could save at matched evidence."""

import argparse
from collections import Counter
from itertools import product

import vintage_queue_paired_stop as stop
import vintage_queue_paired_stop_experiment as study

OUT = study.SUMMARY.with_name(f"{study.NAME}_oracle.json")


def hindsight(pair, candidates, read, price, cap, depth):
    """Find the cheapest certifiable cut of two realized paths, with hindsight over interleavings."""
    cursors, support = pair.initial()
    board = {(0, 0): (0.0, cursors, support, ())}
    witness = None
    known = {}
    rows = range(len(pair.slots) + 1)
    for i, j in product(rows, rows):
        if (i, j) not in board:
            continue
        paid, cursors, support, steps = board[i, j]
        bound = pair.bound(cursors, support, candidates, depth=depth)
        if bound[0] > paid + 1e-9:
            score = (paid, i + j, steps)
            if witness is None or score < witness[:3]:
                witness = (*score, bound)
        for arm in range(2):
            action = pair.action(arm, cursors[arm])
            if action is None:
                continue
            options = pair.outcomes(action, support)
            if action not in known:
                known[action] = pair.observe(action, read)
            next_cursors, next_support = pair.advance(cursors, support, arm, known[action], options)
            future = paid + (price if len(options) > 1 else 0)
            path = (*steps, arm)
            key = (i + (arm == 0), j + (arm == 1))
            prior = board.get(key)
            if prior is not None and (prior[1], prior[2]) != (next_cursors, next_support):
                raise ValueError("Fixed paired prefixes yielded different evidence across interleavings")
            if future <= cap + 1e-9 and (prior is None or (future, path) < (prior[0], prior[3])):
                board[key] = (future, next_cursors, next_support, path)
    return dict(cost=witness[0] if witness is not None else None,
                path=list(witness[2]) if witness is not None else None,
                interval=list(witness[3]) if witness is not None else None, reachable_prefixes=len(board))


def run():
    for path, digest in study.files.load(study.SEAL).items():
        if study.files.sha((study.ROOT / path).read_bytes()) != digest:
            raise ValueError(f"Paired-execution input changed: {path}")
    cfg = study.files.load(study.PROTOCOL)
    manifest = study.files.load(study.MANIFEST)
    histories = study.files.load(study.TRACE)
    price = cfg["shadow_prices"][0]
    stats, ceiling = Counter(), {}
    for name, term, receiver, market, slots, cohorts, _ in study.prior.panel_data(cfg, manifest):
        for style in cfg["tariffs"]:
            key = f"{name}/{term}/{style}/exact/price{price}"
            prior = histories[key]
            rows = [p for p in zip(prior["active"], prior["balanced"], prior["full"], strict=True)]
            ceiling[key] = []
            for i, (active, balanced, full) in enumerate(rows):
                if not active["offered"] or active["gain"] <= 0:
                    continue
                stats["positive_offers"] += 1
                pair = stop.Pair(receiver.compiled, slots[i], tuple(receiver.policies[x] for x in ("fifo", "reorder")),
                                 cohorts)
                try:
                    oracle = hindsight(pair, (study.prior.previous.TRUTH[style],), study.make_reader(receiver.batches[i]),
                                       price, cfg["trial_cap"], cfg["reachable_depth"])
                finally:
                    pair.close()
                best = oracle["cost"]
                stats["certifiable"] += best is not None
                stats["certified_active"] += active["accept"]
                stats["certified_balanced"] += balanced["accept"]
                stats["certified_full"] += full["accept"]
                stats["best_certifiable_missed"] += best is not None and not active["accept"]
                if best is not None:
                    stats["hindsight_net"] += active["gain"] - best
                    for policy, row in (("active", active), ("balanced", balanced), ("full", full)):
                        if row["accept"] and row["paid"] <= cfg["trial_cap"] and row["paid"] < best - 1e-9:
                            raise ValueError(f"{policy} was cheaper than the hindsight acquisition path")
                ceiling[key].append(dict(oracle=oracle, authority=market[i].authority, gain=active["gain"],
                                         active=[active["accept"], active["paid"]],
                                         balanced=[balanced["accept"], balanced["paid"]],
                                         full=[full["accept"], full["paid"]]))
    return dict(stats=dict(stats), profiles=ceiling, source=study.files.sha(study.SEAL.read_bytes()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    output = run()
    if args.record:
        study.record(OUT, output)
    elif output != study.files.load(OUT):
        raise ValueError("Hindsight path audit did not reproduce")
    print(output["stats"])
