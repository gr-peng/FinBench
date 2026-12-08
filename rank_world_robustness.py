"""Match underlying execution cost and test multi-record changes across independent training seeds."""

import argparse
import itertools
import json
import random
from collections import Counter, defaultdict

import rank_companyfacts as sec
import rank_evidence_bounds as bounds
import rank_transfer_data as data
import rank_world_induction as base
from native_route_bench import OUT as RESULTS
from quantlib_calendar_data import load, save, sha

PROTOCOL = data.ROOT / "finite_world_robustness.json"
FROZEN = RESULTS / "rank_robust_policies.json"
OUT = RESULTS / "rank_world_robustness.json"


def freeze():
    groups = base.simulate()
    ordered = sorted(groups, key=lambda k: json.dumps(k))
    structured = {}
    for k in ordered:
        edits, size, new, rank, require = k
        p = {
            "pivot": 4,
            "old_score": 0,
            "new_score": new,
            "k": rank,
            "value_required": require,
        }
        structured[k] = base.features(edits, size, p, "ordinal")
    programs, budgets = {}, {}
    for seed in range(12):
        rng = random.Random(f"rank-evidence-robust/{seed}")
        keys = ordered.copy()
        rng.shuffle(keys)
        exact_cost = sum(sum(groups[k].values()) for k in keys[:256])
        if exact_cost > len(keys):
            raise ValueError("Insufficient distinct one-world controls")
        labels = {
            k: int(rng.randrange(sum(groups[k].values())) < groups[k][1])
            for k in keys[:exact_cost]
        }
        for method, count in (
            ("paired", 256),
            ("one_same_groups", 256),
            ("one_same_executions", exact_cost),
        ):
            samples = []
            for k in keys[:count]:
                votes = groups[k]
                label = (
                    (-1 if len(votes) == 2 else next(iter(votes)))
                    if method == "paired"
                    else labels[k]
                )
                samples.append((structured[k], label))
            name = f"{method}/{seed:02d}"
            programs[name] = base.tree(samples, list(samples[0][0]))
            budgets[name] = {
                "visible_groups": count,
                "execution_labels": exact_cost if method == "paired" else count,
            }
    save(
        FROZEN,
        {
            "programs": programs,
            "budgets": budgets,
            "protocol_sha256": sha(PROTOCOL.read_bytes()),
        },
    )


def stress():
    rng = random.Random("rank-multirecord-stress/v1")
    for i in range(768):
        n = (8, 20, 50)[i % 3]
        old = {j: rng.randint(-9, 9) for j in range(n)}
        new = old.copy()
        for j in rng.sample(range(n), rng.randint(1, n // 2)):
            new[j] = rng.randint(-9, 9)
        if rng.getrandbits(1):
            del new[rng.randrange(n)]
        if rng.getrandbits(1):
            new[n] = rng.randint(-9, 9)
        yield data.Window(str(i), n, 0, "simulated", "integer", old, new)


def score(windows, learned, synthetic):
    counts = defaultdict(Counter)
    for w in windows:
        edits = w.changes()
        ranks = (
            (1, (w.width + 3) // 4, (w.width + 1) // 2, w.width)
            if synthetic
            else base.RANKS
        )
        for k, require in itertools.product(ranks, (False, True)):
            p = data.request(w, k, require)
            forced, _ = bounds.bounds_from_feed(edits, len(w.before), p)
            gold = data.correct(w, p)
            if forced is not None and forced is not gold:
                raise ValueError("Inconsistent visible certificate")
            x = base.features(edits, len(w.before), p, "ordinal")
            for name, policy in learned.items():
                action = base.predict(policy, x)
                counts[name].update(
                    n=1,
                    ambiguous=forced is None,
                    strict_correct=action is forced,
                    avoidable_reads=action is None and forced is not None,
                    unjustified_certainty=action is not None and forced is None,
                    wrong_when_determined=action is not None
                    and forced is not None
                    and action is not forced,
                    after_read_correct=action is None or action is gold,
                )
    return counts


def run():
    trained = load(FROZEN)
    if trained["protocol_sha256"] != sha(PROTOCOL.read_bytes()):
        raise ValueError("Robustness protocol changed")
    days, _, _ = sec.extract(base.TAGS)
    learned = trained["programs"] | {
        "primary/256": load(base.FROZEN)["programs"]["ordinal/worlds/256"]["tree"]
    }
    result = {
        "sec_reanalysis": score(sec.replay(days, min_size=10), learned, False),
        "synthetic_stress": score(stress(), learned, True),
        "costs": trained["budgets"],
        "policies_sha256": sha(FROZEN.read_bytes()),
        "primary_sha256": sha(base.FROZEN.read_bytes()),
    }
    save(OUT, result)
    for name in ("sec_reanalysis", "synthetic_stress"):
        print(name, result[name]["primary/256"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", action="store_true")
    flags = parser.parse_args()
    freeze() if flags.freeze else run()
