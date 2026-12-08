"""Synthesize the shortest native replay that distinguishes cache observers."""

import argparse
from collections import Counter
from dataclasses import dataclass
from functools import cache
from itertools import combinations, product
import json

import native_dependency_contracts as study
import native_dependency_history as deep


OUTPUT = study.receipts.REPORT.with_name("native_dependency_observers.json")
LANGUAGE = ("latest", "last_matching", "first_matching", "every_matching")
EVENTS = tuple(kind for kind in study.HISTORIES if kind != "cold")


@dataclass(frozen=True)
class Probe:
    version: str
    stage: str
    history: tuple

    @property
    def cost(self):
        return len(self.history) + 1

    @property
    def public(self):
        return dict(version=self.version, stage=self.stage, history=self.history)


def prediction(ledger, observer, probe):
    matches = tuple(kind for kind in probe.history if not kind.endswith("other_values"))
    if observer == "latest":
        focus = probe.history[-1:]
    elif observer == "last_matching":
        focus = matches[-1:]
    elif observer == "first_matching":
        focus = matches[:1]
    elif observer == "every_matching":
        focus = matches
    else:
        raise ValueError("Unknown structural cache observer")
    values = [ledger.predict(probe.stage, study.Setting(probe.version, False, False, kind))
              for kind in focus or ("cold",)]
    if False in values:
        return False
    return None if None in values else True


def menu(ledger, max_depth):
    probes = (Probe(version, stage, prefix)
              for length in range(1, max_depth + 1)
              for version, stage, prefix in product(study.NATIVE.VERSIONS[:-1], deep.STAGES, product(EVENTS, repeat=length)))
    results = {}
    for probe in probes:
        values = tuple(prediction(ledger, observer, probe) for observer in LANGUAGE)
        if None not in values and len(set(values)) == 2:
            results.setdefault(values, probe)
    return results


def planner(queries, names):
    @cache
    def solve(remaining):
        if len(remaining) <= 1:
            return 0, None
        choices = []
        for pattern, probe in queries.items():
            left = tuple(i for i in remaining if pattern[i])
            right = tuple(i for i in remaining if not pattern[i])
            if not left or not right:
                continue
            a, _ = solve(left)
            b, _ = solve(right)
            if a is not None and b is not None:
                choices.append((probe.cost + max(a, b), probe.cost, probe.stage, probe.history,
                                probe.version, pattern, probe))
        if not choices:
            return None, None
        cost, _, _, _, _, pattern, probe = min(choices)
        return cost, (pattern, probe)

    return solve(tuple(names))


def challenge(ledger, source):
    options = menu(ledger, 2)
    remaining = tuple(range(len(LANGUAGE)))
    paid, trace = 0, []
    predicted_worst, _ = planner(options, remaining)
    if predicted_worst is None:
        raise ValueError("The advertised observer library has no finite identifying probe tree")
    while len(remaining) > 1:
        _, decision = planner(options, remaining)
        if decision is None:
            raise ValueError("Contradictory observer evidence requires a broader runtime scope")
        predictions, selected = decision
        recipe = deep.check(selected.stage, selected.version, source, selected.history)
        with study.NATIVE.upstream(selected.version) as package:
            live = study.receipts.evaluate(package, recipe)
        scope = study.receipts.r.commitment(("ordered-cache-history", selected.public, source))
        ticket, bill = study.receipts.issued("cache-observer-proof", len(trace), scope, (selected.stage,),
                                             (selected.stage,), "witness",
                                             lambda _: study.receipts.test_value(recipe, live))
        accepted, _ = study.receipts.consumed(ticket, "cache-observer-proof", len(trace), scope,
                                             (selected.stage,), (selected.stage,), "witness")
        trace.append(dict(probe=selected.public, native_calls=bill, outcome=accepted, receipt=ticket,
                          predictions={LANGUAGE[i]: predictions[i] for i in remaining}))
        remaining = tuple(i for i in remaining if predictions[i] == accepted)
        paid += bill
    return dict(available=len(options), calls=paid, worst_calls=predicted_worst, trace=trace,
                chosen=LANGUAGE[remaining[0]])


def holdout(ledger, sources, active):
    # All triples of distinct public recipe members, plus repetitions picked independently of the outcomes.
    permutations = list(product(EVENTS, repeat=3))
    marked = sorted(permutations, key=lambda h: study.receipts.r.commitment(("held-history", h)))[:12]
    held = tuple(dict.fromkeys([*marked, *((a, b, a) for a, b in combinations(EVENTS, 2))]))
    methods = {"active": active, **{name: name for name in LANGUAGE}}
    tally = {name: Counter(tasks=0, missing=0, wrong_assures=0, wrong_denials=0) for name in methods}
    errors = {}
    count = 0
    for version in study.NATIVE.VERSIONS:
        with study.NATIVE.upstream(version) as package:
            for key, levels in sources.items():
                if key in study.DEV:
                    continue
                for stage, ordered in product(deep.STAGES, held):
                    probe = Probe(version, stage, ordered)
                    outcome, _ = study.receipts.evaluate(package, deep.check(stage, version, levels, ordered))
                    count += 1
                    for name, observer in methods.items():
                        result = prediction(ledger, observer, probe)
                        tally[name].update(tasks=1, missing=result is None,
                                           wrong_assures=result is True and not outcome,
                                           wrong_denials=result is False and outcome)
                        if result is not None and result != outcome and name not in errors:
                            errors[name] = dict(source=key, **probe.public, predicted=result, outcome=outcome)
    return dict(tasks=count, histories=held, results=tally, first_counterexamples=errors)


def measure():
    data = study.corpus()
    ledger, seeded = deep.base_ledger(study.capture(data))
    first = menu(ledger, 1)
    first_cost, _ = planner(first, range(len(LANGUAGE)))
    contest = challenge(ledger, data[study.DEV[1]])
    end = holdout(ledger, data, contest["chosen"])
    return study.canonical(dict(length_one_signatures=len(first), length_one_identifiable=first_cost is not None,
                                base_calibration=seeded["probe_calls"], observer_types=LANGUAGE,
                                live=contest, tested=end))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    result = measure()
    if args.record:
        study.receipts.save(OUTPUT, result)
    elif study.receipts.load(OUTPUT) != result:
        raise ValueError("The observer search no longer matches its native evidence")
    print(json.dumps(result))
