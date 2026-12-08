"""Release quoted actions from correlated uncertainty over the same cache epoch."""

import argparse
from collections import Counter
from dataclasses import replace
from functools import cache
from itertools import product
import json

import finch_financial_loss_experiment as billing
import native_dependency_cache_epoch as epoch
import native_dependency_contracts as study
import native_dependency_history as deep


OUTPUT = study.receipts.REPORT.with_name("native_dependency_joint_release.json")
ENGINE = billing.engine
STAGES = deep.STAGES
TAPES = (
    ("vector_same", "table_same"),
    ("table_same", "vector_same"),
    ("vector_other_values", "table_same"),
    ("table_other_values", "vector_same"),
    ("table_other_column", "vector_same", "table_same"),
    ("vector_same", "table_other_values", "table_same"),
)


def actions(offer, signature):
    skip = offer.skip
    claim = offer.supported if all(signature) else skip + offer.fee
    return tuple(action for action, cost in zip(ENGINE.ACTIONS, (skip, claim)) if cost == min(skip, claim))


def candidates(ledger, version, history, *, include_empty=False):
    states = set()
    tail = int(include_empty)
    for first in range(len(history) + tail):
        projection = [epoch.forecast(ledger, version, stage, history[first:]) for stage in STAGES]
        states.update(product(*((False, True) if value is None else (value,) for value in projection)))
    return tuple(sorted(states))


def marginal_box(states):
    return tuple(product(*(sorted({s[index] for s in states}) for index in range(len(STAGES)))))


def plan_action(offer, possibilities, verified):
    @cache
    def plan(states):
        compatible = [a for a in ENGINE.ACTIONS if all(a in actions(offer, s) for s in states)]
        if compatible:
            return 0, compatible[0], None
        alternatives = []
        for index in range(len(STAGES)):
            branches = tuple(tuple(state for state in states if state[index] is answer) for answer in (False, True))
            if all(branches):
                alternatives.append((1 + max(plan(branch)[0] for branch in branches), index))
        expected_bound, stage = min(alternatives)
        return expected_bound, None, stage

    truths = possibilities
    calls, decisions = 0, []
    while truths:
        _, relevant, oracle = plan(truths)
        if relevant is not None:
            return relevant, calls, decisions
        result = verified(oracle)
        decisions.append(STAGES[oracle])
        truths = tuple(state for state in truths if state[oracle] == result)
        calls += 1
    raise ValueError("The measured cache state is outside the release certificate")


def evaluate():
    data = study.corpus()
    ledger, calibrated = deep.base_ledger(study.capture(data))
    settings, _, archives, _ = billing.inputs()
    tape = [pair for rows in archives.values() for pair in rows if pair[1]["saving"] > 0]
    positive_quotes = billing.offers(tape, [STAGES], settings["invoice_ticks_per_unit"])
    totals = {name: Counter(tasks=0, target_queries=0, wrong=0)
              for name in ("fresh", "joint_no_tail_checkpoint", "marginal", "joint")}
    disagreements = Counter(need_point_marginal_only=0)
    examples = {}
    n = 0
    for version in study.NATIVE.VERSIONS:
        with study.NATIVE.upstream(version) as package:
            for source, levels in data.items():
                if source in study.DEV:
                    continue
                for history in TAPES:
                    joint = candidates(ledger, version, history)
                    broad = candidates(ledger, version, history, include_empty=True)
                    box = marginal_box(joint)
                    for reset in (None, *range(1, len(history))):
                        scope = study.receipts.r.commitment((source, version, history, n))
                        label = "decision-prefix"
                        first, events = epoch.prepare(package, label, scope, version, STAGES[0], levels, history, reset)
                        second = deep.check(STAGES[1], version, levels, history)
                        if (first.metric, first.rows, first.request["before"]) != (
                            second.metric, second.rows, second.request["before"]
                        ):
                            raise ValueError("The two targets do not start from the same prefix")
                        active = epoch.scoped_history(label, scope, events)
                        if not active or active[-1] != history[-1]:
                            raise ValueError("The runtime cannot attest the announced tail epoch")
                        stamp = epoch.attest(label, 0, scope, "tail-in-target-epoch")
                        study.receipts.r.verify(study.receipts.KEY, stamp, "cache-context-event/v1", label, scope, 0,
                                                "tail-in-target-epoch")
                        # Measure both targets separately from the witness used to choose the audited subset.
                        saved_cache = package.utils._PREPARE_RETURNS_CACHE.copy()
                        controls = []
                        for recipe in (first, second):
                            package.utils._PREPARE_RETURNS_CACHE = saved_cache.copy()
                            controls.append(epoch.audited_target(package, recipe))
                        raw = tuple(controls)
                        if raw not in joint:
                            raise ValueError("The measured target is outside the assumed cache epoch")
                        priced = replace(positive_quotes[n % len(positive_quotes)], name=scope)
                        eligible = actions(priced, raw)
                        expected = {"fresh": (eligible[0], len(STAGES), list(STAGES))}
                        for key, possible in (("joint", joint), ("marginal", box), ("joint_no_tail_checkpoint", broad)):
                            expected[key] = plan_action(priced, possible, lambda index: raw[index])
                        for key, (chosen, calls, _) in expected.items():
                            totals[key].update(tasks=1, target_queries=calls, wrong=chosen not in eligible)
                        if expected["marginal"][1] and not expected["joint"][1]:
                            disagreements.update(need_point_marginal_only=1)
                            examples.setdefault(version, dict(source=source, version=version, history=history,
                                                              possible_epoch_states=joint, marginal_box=box,
                                                              measured=raw, verdicts=expected, tail_checkpoint=stamp))
                        n += 1
    return study.canonical(dict(metrics=totals, protected_checkpoint_cases=disagreements,
                                first_disagreements=examples, native_calibration=calibrated["probe_calls"],
                                tape="Public audit quote costs on profitable archived pairs; matched reset positions before the tail"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    result = evaluate()
    if args.record:
        study.receipts.save(OUTPUT, result)
    elif study.receipts.load(OUTPUT) != result:
        raise ValueError("The joint-epoch release experiment changed")
    print(json.dumps({key: result[key] for key in ("metrics", "protected_checkpoint_cases")}))
