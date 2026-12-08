"""Spend a shared review budget on bills that can distinguish deployable policies."""

import argparse
from collections import Counter
from dataclasses import dataclass
from itertools import accumulate, combinations, product
from random import Random

import vintage_fork_audit_experiment as study

files = study.files
OUT = study.OUT.with_name("vintage_fork_scope_audit.json.gz")
SUMMARY = study.SUMMARY.with_name("vintage_fork_scope_audit_summary.json")
SEAL = study.SEAL.with_name("vintage_fork_scope_audit_sha256.json")
BUDGETS = (128, 256, 448, 600, 760)


@dataclass(frozen=True)
class Tape:
    key: str
    public: dict
    envelopes: tuple
    exact: int


def tapes(books, spec):
    fee = spec["fee"]
    for key, scenario, _, prefix, history, evidence, truth in study.trades(books, spec, ("ordinary",)):
        rows = tuple(study.audit.inspect(history, evidence(), fee, n * fee, "merge") for n in range(len(history) + 1))
        for left, right in zip(rows, rows[1:]):
            if not left.lower <= right.lower <= truth <= right.upper <= left.upper:
                raise ValueError("A paid receipt widened the feasible counterfactual set")
        yield Tape(f"{scenario}/{key}", prefix, rows, truth)


def collect_trees(model):
    previous = files.load(study.pilot.FIT)["models"]["late"]["tree"]
    return {"keep": 0, "always_regional": 1, "prior_late": previous,
            "fixed_two": model["models"]["fixed_two"]["tree"],
            "reviewed_lifetime": model["models"]["merge"]["tree"]}


def candidates(cases, trees):
    return {label: frozenset(i for i, row in enumerate(cases) if study.learner.act(tree, row.public))
            for label, tree in trees.items()}


def difference(left, right, current):
    """Range for cost(left policy) minus cost(right policy), sharing the same unknown bills."""
    adds, subtracts = left - right, right - left
    return (sum(current[i].lower for i in adds) - sum(current[i].upper for i in subtracts),
            sum(current[i].upper for i in adds) - sum(current[i].lower for i in subtracts))


def affordable_targets(sets, best, current, choices):
    reachable = frozenset(choices)
    for target, enabled in sets.items():
        low, high = difference(enabled, sets[best], current)
        if low >= 0:
            continue
        disputed = sorted((enabled ^ sets[best]) & reachable,
                          key=lambda i: (current[i].lower - current[i].upper, i))
        improvement = accumulate(current[i].upper - current[i].lower for i in disputed)
        for necessary, maximum in enumerate(improvement, 1):
            if maximum > high:
                yield necessary, high, target, disputed
                break


def selection(cases, sets, fee, cap, ordering, seed, *, first_supported=False):
    positions = [0] * len(cases)
    current = [case.envelopes[0] for case in cases]
    rng = Random(seed)
    trail = []

    def width(i):
        return current[i].upper - current[i].lower

    for _ in range(cap // fee):
        best = min(sets, key=lambda name: (difference(sets[name], sets["keep"], current)[1], name != "keep", name))
        if first_supported and best != "keep":
            break
        choices = [i for i, row in enumerate(current) if row.stop == "budget"]
        if ordering == "contrast":
            contenders = [name for name in sets if difference(sets[name], sets[best], current)[0] < 0]
            if not contenders:
                break
            challenger = min(contenders, key=lambda name: (difference(sets[name], sets[best], current)[0], name))
            relevant = sets[best] ^ sets[challenger]
            choices = [i for i in choices if i in relevant]
        elif ordering == "affordable":
            affordable = min(affordable_targets(sets, best, current, choices), default=None)
            choices = affordable[-1] if affordable is not None else []
        if not choices:
            break
        i = rng.choice(choices) if ordering == "random" else max(choices, key=lambda j: (width(j), -j))
        past = current[i]
        positions[i] += 1
        current[i] = cases[i].envelopes[positions[i]]
        if current[i].acquired != past.acquired + 1:
            raise ValueError("Policy selection did not buy exactly one replayed bill")
        trail.append(cases[i].key)
    values = {k: difference(v, sets["keep"], current) for k, v in sets.items()}
    best = min(values, key=lambda name: (values[name][1], name != "keep", name))
    certified = all(difference(sets[best], others, current)[1] <= 0 for others in sets.values())
    return dict(paid=len(trail) * fee, choice=best, upper=values[best][1], certified_best=certified,
                purchased=trail, bounds=values)


def evaluate():
    cfg = files.load(study.PROTOCOL)
    model = files.load(study.FIT)
    known = study.pilot.developmental_assets()
    development = {name: known[name] for name in cfg["training_workbooks"]}
    held = files.load(study.MANIFEST)["assets"]
    train = tuple(tapes(study.editions(development, files.load(study.market.PROTOCOL)["vintages"]), cfg))
    test = tuple(tapes(study.editions(held, cfg["receiver_vintages"]), cfg))
    trees = collect_trees(model)
    train_masks, test_masks = candidates(train, trees), candidates(test, trees)
    true_train, true_test = ({name: sum(cases[i].exact for i in mask) for name, mask in masks.items()}
                             for cases, masks in ((train, train_masks), (test, test_masks)))
    gaps = Counter()
    beginning = [case.envelopes[0] for case in train]
    for left, right in combinations(train_masks, 2):
        paired_lo, paired_hi = difference(train_masks[left], train_masks[right], beginning)
        left_lo, left_hi = difference(train_masks[left], train_masks["keep"], beginning)
        right_lo, right_hi = difference(train_masks[right], train_masks["keep"], beginning)
        gaps.update(pairs=1, shared_width=paired_hi - paired_lo, separate_width=left_hi - left_lo + right_hi - right_lo)
    def assess(picked):
        selected = picked["choice"]
        improve = -true_test[selected]
        if true_train[selected] > picked["upper"]:
            raise ValueError("Selected policy exceeds its certified cost")
        return {**picked, "train_savings": -true_train[selected], "held_savings": improve,
                "held_net_if_total_paid": improve / len(cfg["tapes"]) - picked["paid"],
                "held_harm": sum(test[i].exact > 0 for i in test_masks[selected])}

    outcomes = {}
    for cap, ordering in product(BUDGETS, ("affordable", "contrast", "width", "random")):
        for seed in (range(8) if ordering == "random" else (0,)):
            picked = selection(train, train_masks, cfg["fee"], cap, ordering, seed)
            outcomes[f"{cap}/{ordering}/{seed}"] = assess(picked)
    preexisting = {k: train_masks[k] for k in ("keep", "always_regional", "prior_late")}
    first = {}
    for ordering in ("affordable", "contrast", "width", "random"):
        for seed in (range(8) if ordering == "random" else (0,)):
            picked = selection(train, preexisting, cfg["fee"], 760, ordering, seed, first_supported=True)
            first[f"{ordering}/{seed}"] = assess(picked)
    return {"train": true_train, "held": true_test, "difference_bounds": dict(gaps), "runs": outcomes,
            "first_support_with_preexisting_candidates": first}


if __name__ == "__main__":
    command = argparse.ArgumentParser(description=__doc__)
    command.add_argument("--record", action="store_true")
    args = command.parse_args()
    results = evaluate()
    files.save(OUT, results)
    summary = dict(results)
    for group in ("runs", "first_support_with_preexisting_candidates"):
        summary[group] = {k: {n: v for n, v in x.items() if n not in ("purchased", "bounds")}
                          for k, x in results[group].items()}
    files.save(SUMMARY, summary)
    paths = (OUT, SUMMARY, study.SEAL, study.ROOT / "vintage_fork_scope_audit.py")
    checks = {str(p.relative_to(study.ROOT)): files.sha(p.read_bytes()) for p in paths}
    if args.record:
        study.valuation.interventions.scope.recorded(SEAL, checks)
    elif files.load(SEAL) != checks:
        raise ValueError("Scope-guided shadow purchase failed deterministic replay")
    print(f"Verified scope comparisons across {len(results['runs']) + len(results['first_support_with_preexisting_candidates'])} purchase controls", flush=True)
