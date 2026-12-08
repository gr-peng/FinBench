"""Measure which incorrect financial rules can be rejected using only observed historical labels."""

from collections import Counter, defaultdict
import hashlib
from itertools import product
import random

import quantlib_calendar_data as files
import receipt_legacy_corporate as corporate
import receipt_legacy_data as data
import receipt_new_vintages as index
import receipt_regular_bench as bench
import receipt_regular_specs as spec

PROTOCOL = spec.PROTOCOL.parent / "financial_label_protocol.json"
OUT = spec.FROZEN.parent / "receipt_financial_label_benchmark.json"
BUDGETS = (1, 4, 16, 64)
POLICIES = ("uniform", "frequency", "disagreement")


def inventories():
    populations = {k: Counter() for k in ("early_cpi", "late_production", "corporate")}

    def add(ep, pop):
        for vals in ep.rows:
            pop[tuple(int(v > ep.threshold) for v in vals)] += 1

    for ep in data.history({}, (12, 36), (1, 7), (-5000, 0, 2500, 10000)):
        start, end = ep.key.split("/")[0].split("..")
        _, prefix, pat, _ = index.SERIES[ep.group]
        if ep.group == "cpi" and index.vintage_id(end, prefix, pat) <= 2010 * 12 + 11:
            add(ep, populations["early_cpi"])
        if (
            ep.group == "production"
            and index.vintage_id(start, prefix, pat) >= 2015 * 12
        ):
            add(ep, populations["late_production"])
    for ep in corporate.windows({}):
        add(ep, populations["corporate"])
    return populations


def pool(task, raw):
    machines = []
    provenance = defaultdict(list)
    invalid = []
    for label, row in sorted(raw.items()):
        if label.split("/")[0] != task:
            continue
        for method in bench.METHODS:
            k = f"{label}/{method}"
            try:
                m = spec.parse(row[method]["source"])
            except ValueError:
                invalid.append(k)
                continue
            position = next(
                (i for i, v in enumerate(machines) if spec.witness(v, m) is None),
                len(machines),
            )
            if position == len(machines):
                machines.append(m)
            provenance[position].append(k)
    return machines, provenance, invalid


def seed_int(task, seed):
    return int.from_bytes(
        hashlib.sha256(f"financial-label-receiver/{task}/{seed}".encode()).digest()[:8],
        "big",
    )


def acquire(words, freq, predictions, size, query_label, policy, seed, budgets=BUDGETS):
    rng = random.Random(seed)
    order = list(range(len(words)))
    rng.shuffle(order)
    remaining = list(order)
    active = (1 << size) - 1
    all_h = active
    history = []
    checkpoints = {}
    for b in budgets:
        while active and remaining and len(history) < b:
            if policy == "uniform":
                choice = remaining[0]
            elif policy == "frequency":
                choice = rng.choices(
                    remaining, weights=[freq[i] for i in remaining], k=1
                )[0]
            elif policy == "disagreement":

                def criterion(i):
                    p = predictions[i]
                    yes = (p & active).bit_count()
                    overall = p.bit_count()
                    return yes * (active.bit_count() - yes), overall * (size - overall)

                choice = max(remaining, key=criterion)
            else:
                raise ValueError("Unknown observed-label selector")
            remaining.remove(choice)
            answer = query_label(words[choice])
            active &= predictions[choice] if answer else all_h ^ predictions[choice]
            history.append(dict(word=words[choice], answer=bool(answer)))
        checkpoints[b] = (active, len(history))
    return checkpoints, history


def run():
    raw = files.load(spec.FROZEN)["programs"]
    populations = inventories()
    train = populations["early_cpi"]
    words = sorted(train, key=lambda w: (len(w), w))
    freq = [train[w] for w in words]
    groups = {}
    aggregate = defaultdict(lambda: defaultdict(Counter))
    for task in spec.TASKS:
        machines, provenance, invalid = pool(task, raw)
        size = len(machines)
        every = (1 << size) - 1
        predictions = [
            sum(int(m.flag(w)) << i for i, m in enumerate(machines)) for w in words
        ]
        reference = spec.reference(task)
        formal = [spec.witness(m, reference) for m in machines]
        transfers = {}
        for name in ("late_production", "corporate"):
            expected = {w: spec.truth(task, w) for w in populations[name]}
            transfers[name] = []
            for m in machines:
                failures = [w for w, truth in expected.items() if m.flag(w) != truth]
                first = min(failures, key=lambda w: (len(w), w), default=None)
                transfers[name].append(
                    dict(
                        wrong=sum(populations[name][w] for w in failures),
                        first_failure=first,
                    )
                )

        def grade(active, paid):
            ids = [i for i in range(size) if (active >> i) & 1]
            return dict(
                labels=paid,
                survivors=len(ids),
                incorrect_survivors=sum(formal[i] is not None for i in ids),
                no_survivor=not ids,
                correct_available=any(formal[i] is None for i in ids),
                only_wrong_survive=bool(ids)
                and all(formal[i] is not None for i in ids),
                **{
                    name + "_failing_survivors": sum(rows[i]["wrong"] > 0 for i in ids)
                    for name, rows in transfers.items()
                },
            )

        exhaustive = every
        for w, p in zip(words, predictions, strict=True):
            exhaustive &= p if spec.truth(task, w) else every ^ p
        snapshots = {}
        for policy, seed in product(POLICIES, range(16)):
            cells, trace = acquire(
                words,
                freq,
                predictions,
                size,
                lambda w: spec.truth(task, w),
                policy,
                seed_int(task, seed),
            )
            by_budget = {}
            for b, (live, paid) in cells.items():
                stats = grade(live, paid)
                aggregate[f"{policy}/{b}"][str(seed)].update(stats)
                by_budget[b] = dict(
                    stats, survivor_ids=[i for i in range(size) if (live >> i) & 1]
                )
            snapshots[f"{policy}/{seed}"] = dict(budgets=by_budget, trace=trace)
        groups[task] = dict(
            provenance=provenance,
            invalid=invalid,
            formal_counterexamples=formal,
            transfers=transfers,
            all_labels=grade(exhaustive, len(words)),
            exhaustive_ids=[i for i in range(size) if (exhaustive >> i) & 1],
            snapshots=snapshots,
        )
    files.save(
        OUT,
        dict(
            groups=groups,
            aggregate=aggregate,
            corpus={
                k: dict(observations=sum(v.values()), distinct_words=len(v))
                for k, v in populations.items()
            },
            protocol_sha256=files.sha(PROTOCOL.read_bytes()),
            frozen_sha256=files.sha(spec.FROZEN.read_bytes()),
        ),
    )
    print(
        "Available historical labels",
        {k: (sum(v.values()), len(v)) for k, v in populations.items()},
        flush=True,
    )
    print(
        "Exhaustive historical survivors",
        {k: (len(r["provenance"]), r["all_labels"]) for k, r in groups.items()},
        flush=True,
    )
    for p in POLICIES:
        print(
            p,
            {
                b: sorted(
                    v["incorrect_survivors"] for v in aggregate[f"{p}/{b}"].values()
                )
                for b in BUDGETS
            },
            flush=True,
        )


if __name__ == "__main__":
    run()
