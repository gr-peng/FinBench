"""Test whether learned cache observers survive a real intervening cache reset."""

import argparse
from collections import Counter
from itertools import product
import json

import native_dependency_contracts as study
import native_dependency_history as deep
import native_dependency_observers as observers


OUTPUT = study.receipts.REPORT.with_name("native_dependency_cache_epoch.json")
NATIVE = study.NATIVE
HISTORY = (
    ("table_same", "vector_other_values"),
    ("vector_same", "table_other_values"),
    ("table_other_column", "table_same"),
    ("vector_other_values", "table_same"),
    ("vector_same", "table_same", "table_other_values"),
)
METHODS = ("first_ever", "verified_epoch", "unobserved_epoch_robust", "native")


def attest(namespace, index, scope, event):
    body = ("cache-context-event/v1", namespace, scope, index, event)
    return body, study.receipts.r.sign(study.receipts.KEY, body)


def scoped_history(namespace, scope, log):
    active = []
    for index, (body, signature) in enumerate(log):
        stamp = tuple(body), signature
        event, = study.receipts.r.verify(study.receipts.KEY, stamp, "cache-context-event/v1",
                                         namespace, scope, index)
        if event == "target":
            if index + 1 != len(log):
                raise ValueError("The authenticated target must end its history")
            return tuple(active)
        if event == "clear":
            active.clear()
        elif event in observers.EVENTS:
            active.append(event)
        else:
            raise ValueError("Unexpected cache event")
    raise ValueError("Missing authenticated target checkpoint")


def prepare(package, namespace, receipt_scope, version, stage, levels, calls, reset):
    recipe = deep.check(stage, version, levels, calls)
    rows = recipe.rows
    cache = package.utils._PREPARE_RETURNS_CACHE
    cache.clear()
    events = []
    for index, (kind, args) in enumerate(zip(calls, recipe.request["before"], strict=True)):
        if index == reset:
            cache.clear()
            events.append(attest(namespace, len(events), receipt_scope, "clear"))
        NATIVE.native_call(package, recipe.metric, rows, args)
        events.append(attest(namespace, len(events), receipt_scope, kind))
    if reset == len(calls):
        cache.clear()
        events.append(attest(namespace, len(events), receipt_scope, "clear"))
    events.append(attest(namespace, len(events), receipt_scope, "target"))
    return recipe, tuple(events)


def audited_target(package, recipe):
    answer = NATIVE.native_call(package, recipe.metric, recipe.rows, recipe.request["target"])
    return NATIVE.equal(answer, NATIVE.reference(recipe.metric, recipe.rows, recipe.request))


def actual(package, namespace, receipt_scope, version, stage, levels, calls, reset):
    recipe, events = prepare(package, namespace, receipt_scope, version, stage, levels, calls, reset)
    return audited_target(package, recipe), events


def forecast(ledger, version, stage, history):
    probe = observers.Probe(version, stage, history)
    return observers.prediction(ledger, "first_matching", probe)


def evaluate():
    sources = study.corpus()
    facts = study.capture(sources)
    ledger, base = deep.base_ledger(facts)
    scores = {name: Counter(tasks=0, native_queries=0, wrong_assures=0, wrong_denials=0) for name in METHODS}
    metrics = {r: {m: Counter() for m in METHODS} for r in NATIVE.VERSIONS}
    disagreements = Counter()
    examples = {}
    for version in NATIVE.VERSIONS:
        with NATIVE.upstream(version) as backend:
            for key, levels in sources.items():
                if key in study.DEV:
                    continue
                for stage, calls in product(deep.STAGES, HISTORY):
                    answer_unbroken, _ = actual(backend, "epoch-calibration/clean", "scope-marker",
                                                version, stage, levels, calls, None)
                    for reset in (None, 1, len(calls)):
                        scope = study.receipts.r.commitment((key, version, stage, calls, reset))
                        observed, log = actual(backend, "native-epoch", scope, version, stage, levels, calls, reset)
                        current = scoped_history("native-epoch", scope, log)
                        possibilities = {forecast(ledger, version, stage, calls[start:]) for start in range(len(calls)+1)}
                        guesses = {
                            "first_ever": forecast(ledger, version, stage, calls),
                            "verified_epoch": forecast(ledger, version, stage, current),
                            "unobserved_epoch_robust": next(iter(possibilities)) if len(possibilities) == 1 else None,
                            "native": None,
                        }
                        for method, guess in guesses.items():
                            counts = dict(tasks=1, native_queries=guess is None, wrong_assures=guess is True and not observed,
                                          wrong_denials=guess is False and observed)
                            scores[method].update(counts)
                            metrics[version][method].update(counts)
                        disagreements.update(pairs=int(reset is not None),
                                             same_calls_different_outcome=int(reset is not None and observed != answer_unbroken))
                        if reset is not None and observed != answer_unbroken:
                            examples.setdefault(stage, dict(version=version, stage=stage, calls=calls, reset=reset,
                                                            source=key, unbroken=answer_unbroken, after_reset=observed,
                                                            authenticated_events=log))
    return study.canonical(dict(calibration_calls=base["probe_calls"], ratios=scores, per_version=metrics,
                                alias_pairs=disagreements, witnesses=examples))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    values = evaluate()
    if args.record:
        study.receipts.save(OUTPUT, values)
    elif study.receipts.load(OUTPUT) != values:
        raise ValueError("The native reset-scope protocol changed")
    print(json.dumps({"all": values["ratios"], "scope_aliases": values["alias_pairs"]}))
