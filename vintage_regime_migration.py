"""Reuse certified binary audit records when the business caller adds a category."""

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import product

import vintage_probe_writer as writers
import vintage_regime_experiment as study
import vintage_regime_monitor as monitor

PROTOCOL = writers.PROTOCOL.with_name("vintage_regime_receipt_protocol.json")
OUT = writers.OUT / "vintage_regime_migration.json"
SEAL = writers.OUT / "vintage_regime_migration_sha256.json"
ALL = 7
LAYOUTS = ("cold", "answer", "coarse", "answer_coarse", "fine")


def project_mask(counts, cutoff):
    if cutoff:
        return int(bool(counts & ((1 << cutoff) - 1))) | 2 * int(bool(counts >> cutoff))
    return counts


@lru_cache(maxsize=65536)
def possibilities(domains, previous_query, old_answer, new_query):
    frontier = {(a, 0): 1 for a in monitor.labels(domains[0])}
    for allowed in domains[1:]:
        nxt = defaultdict(int)
        for (a, n), counts in frontier.items():
            for b in monitor.labels(allowed):
                old_n = n + int((a == 0) != (b == 0))
                nxt[b, old_n] |= counts << int(a != b)
        frontier = nxt
    reachable = 0
    for (_, old_n), counts in frontier.items():
        answer = int(old_n >= previous_query) if previous_query else old_n
        if old_answer is None or old_answer == answer:
            reachable |= counts
    return project_mask(reachable, new_query)


@lru_cache(maxsize=32768)
def legacy(world, query, fee):
    binary = tuple(int(v != 0) for v in world)
    observed = (binary[0], *(monitor.UNKNOWN for _ in world[1:-1]), binary[-1])
    known = []
    while monitor.certify(observed, 2, query) is None:
        missing = [i for i, v in enumerate(observed) if v == monitor.UNKNOWN]
        if len(missing) > fee:
            return monitor.actual(binary, query), tuple(known), len(known), 1
        i = monitor.middle(observed, missing)
        known.append(i)
        observed = observed[:i] + (binary[i],) + observed[i + 1:]
    return monitor.actual(binary, query), tuple(known), len(known), 0


@lru_cache(maxsize=65536)
def reuse(world, old_q, new_q, fee, layout):
    old, purchased, old_cells, old_full = legacy(world, old_q, fee)
    domains = [1 << world[0], *(ALL for _ in world[1:-1]), 1 << world[-1]]
    old_constraint = old if layout in ("answer", "answer_coarse") else None
    for i in purchased:
        if layout in ("coarse", "answer_coarse"):
            domains[i] = 1 if world[i] == 0 else 6
        if layout == "fine":
            domains[i] = 1 << world[i]
    answer = monitor.actual(world, new_q)
    new_cells, full, invalid = 0, 0, 0
    while True:
        mask = possibilities(tuple(domains), old_q, old_constraint, new_q)
        if not mask:
            full, invalid = 1, 1
            break
        if not (mask & (1 << answer)):
            raise ValueError("Valid receipt ruled out the actual observed growth history")
        if mask.bit_count() == 1:
            break
        unresolved = [i for i, domain in enumerate(domains) if domain.bit_count() > 1]
        if len(unresolved) > fee:
            full = 1
            break
        shape = tuple(monitor.UNKNOWN if i in unresolved else (b.bit_length() - 1)
                      for i, b in enumerate(domains))
        pos = monitor.middle(shape, unresolved)
        domains[pos] = 1 << world[pos]
        new_cells += 1
    return dict(requests=1, old_cells=old_cells, old_full=old_full,
                old_receipt_interior_cells=len(purchased), read_cells=new_cells,
                full=full, cost=new_cells + full * fee, no_new_reads=int(new_cells == full == 0),
                invalid=invalid,
                stored_answer=int(old_constraint is not None),
                stored_cells=len(purchased) if layout in ("coarse", "answer_coarse", "fine") else 0)


def exhaustive():
    checked = 0
    for gap in range(1, 4):
        for domains in product(range(1, ALL + 1), repeat=gap + 1):
            completions = tuple(product(*(tuple(monitor.labels(d)) for d in domains)))
            for old_q in (0, 2):
                valid_old_values = range(gap + 1) if old_q == 0 else range(2)
                for old_answer in (None, *valid_old_values):
                    # The reference computes the two answers directly on the fully observed sequence.
                    accepted = [w for w in completions if old_answer is None or
                                monitor.actual(tuple(int(v != 0) for v in w), old_q) == old_answer]
                    for new_q in (0, 2):
                        outcomes = {monitor.actual(w, new_q) for w in accepted}
                        if set(monitor.labels(possibilities(domains, old_q, old_answer, new_q))) != outcomes:
                            raise ValueError("Receipt compiler and explicit completions disagree")
                        checked += 1
    return checked


def receivers():
    yield "ons", study.ons()
    yield "eu/display", study.eurostat("eu", True)
    yield "ea/display", study.eurostat("ea", True)


def run():
    score = {}
    for source, archive in receivers():
        groups, periods, _, _ = study.histories(archive)
        panel = {}
        for name, worlds in groups.items():
            totals = defaultdict(Counter)
            examples = {}
            for world, n in worlds.items():
                for fee in study.FEES:
                    for old_q, new_q in product((0, 2), repeat=2):
                        prefix = f"{old_q}/{new_q}/{fee}"
                        cold = reuse(world, old_q, new_q, fee, "cold")
                        for layout in LAYOUTS:
                            rec = reuse(world, old_q, new_q, fee, layout)
                            pair = dict(rec, cheaper=int(rec["cost"] < cold["cost"]),
                                        dearer=int(rec["cost"] > cold["cost"]))
                            key = prefix + "/" + layout
                            if pair["cheaper"] and key not in examples:
                                examples[key] = dict(abstract_history=world, cold_cost=cold["cost"],
                                                     warm_cost=rec["cost"])
                            for metric, v in pair.items():
                                totals[key][metric] += v * n
            panel[name] = dict(periods=len(periods[name]), intervals=worlds.total(),
                               comparisons=totals, witnesses=examples)
        score[source] = panel
    checks = exhaustive()
    writers.files.save(OUT, dict(partial_state_checks=checks, panels=score))
    return checks


def signatures():
    paths = [OUT, PROTOCOL, study.SEAL, writers.ROOT / "vintage_regime_migration.py"]
    return {str(p.relative_to(writers.ROOT)): study.archives.vint.codec.itch.digest(p) for p in paths}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--record", action="store_true")
    args = p.parse_args()
    writers.files.load(PROTOCOL)
    n = run()
    sig = signatures()
    if args.record:
        if SEAL.exists():
            raise ValueError("Migration reference already exists")
        writers.files.save(SEAL, sig)
    elif SEAL.exists() and sig != writers.files.load(SEAL):
        raise ValueError("Migration replay differs")
    print(f"Verified {n:,} receipt constraints and scored cross-caller reuse")
