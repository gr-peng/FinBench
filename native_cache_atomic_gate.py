"""Fence financial actions with cache provenance at the atomic commit point."""

import argparse
from collections import Counter
from dataclasses import replace
import json

import finch_financial_loss_experiment as billing
import native_cache_interleaving as native
import native_dependency_joint_release as release


STUDY = native.study
WIRE = STUDY.receipts.r
KEY = STUDY.receipts.KEY
RESULT = STUDY.receipts.REPORT.with_name("native_cache_atomic_gate.json")
MODES = ("epoch", "slot_versions", "action_equivalence")
SCENARIOS = (*native.SCENARIOS, "empty_then_write")


class Order:
    """Prepare a signed action, then compare and commit under the cache lock."""

    def __init__(self, offer, mode):
        if mode not in MODES:
            raise ValueError("Unknown cache commit guard")
        self.offer, self.mode = offer, mode
        self.scope = WIRE.commitment(offer.body)
        self.paid = None

    def prepare(self, state):
        action = release.actions(self.offer, state["eligibility"])[0]
        body = ("cache-action-proposal/v1", self.scope, self.mode, state["versions"], action)
        return body, WIRE.sign(KEY, body)

    def commit(self, capsule, current):
        if self.paid is not None:
            raise ValueError("The order already settled")
        body, signature = capsule
        previous, proposed = WIRE.verify(KEY, (tuple(body), signature), "cache-action-proposal/v1", self.scope, self.mode)
        previous = tuple(tuple(version) for version in previous)
        now = current["versions"]
        options = release.actions(self.offer, current["eligibility"])
        if self.mode == "epoch":
            accepted = tuple(v[0] for v in previous) == tuple(v[0] for v in now)
        elif self.mode == "slot_versions":
            accepted = previous == now
        else:
            accepted = proposed in options
        action = proposed if accepted else options[0]
        self.paid = action
        return dict(initial=proposed, accepted_original=accepted, committed=action, repriced=not accepted,
                    chosen_after_retry=action if not accepted else None, wrong=action not in options,
                    same_slot_versions=previous == now, original_still_optimal=proposed in options,
                    proposal=capsule)


def evaluate():
    config, _, rows, _ = billing.inputs()
    archival = [pair for batch in rows.values() for pair in batch if pair[1]["saving"] > 0]
    offers = billing.offers(archival, [native.STAGES], config["invoice_ticks_per_unit"])
    sources = {name: levels for name, levels in STUDY.corpus().items() if name not in STUDY.DEV}
    score = {mode: Counter() for mode in MODES}
    by_scenario = {}
    examples = {}
    n = 0
    for version in native.NATIVE.VERSIONS:
        with native.NATIVE.upstream(version) as package:
            for source, levels in sources.items():
                returns = tuple(native.NATIVE.returns(levels))
                targets = native.target_keys(package, returns)
                for scenario in SCENARIOS:
                    expected_pair = None
                    for mode in MODES:
                        scope = WIRE.commitment((version, source, scenario, mode))
                        offer = replace(offers[n % len(offers)], name=scope)
                        order = Order(offer, mode)
                        trace = native.run_case(package, returns, targets, scope, scenario, transaction=order)
                        row = trace["settlement"]
                        actual = trace["current_pair"]
                        if expected_pair is not None and expected_pair != actual:
                            raise ValueError("Commit modes did not execute the same pinned interleaving")
                        expected_pair = actual
                        actual_options = release.actions(offer, actual)
                        wrong = row["committed"] not in actual_options
                        if wrong != row["wrong"] or order.paid != row["committed"]:
                            raise ValueError("The atomic ledger did not match the native after-state")
                        costs = {"skip": offer.skip, "claim": offer.supported if all(actual) else offer.skip + offer.fee}
                        update = dict(attempts=1, wrong=wrong, retries=row["repriced"],
                                      unnecessary_retries=row["repriced"] and row["original_still_optimal"],
                                      regret_ticks=costs[row["committed"]] - min(costs.values()))
                        score[mode].update(update)
                        by_scenario.setdefault(f"{version}/{scenario}/{mode}", Counter()).update(update)
                        if (wrong or row["repriced"]) and f"{scenario}/{mode}" not in examples:
                            examples[f"{scenario}/{mode}"] = dict(source=source, version=version,
                                                                  costs=costs, actual=actual, **row)
                    n += 1
    if score["slot_versions"]["wrong"] or score["action_equivalence"]["wrong"]:
        raise AssertionError("A guarded financial commit selected an incorrect action")
    return STUDY.canonical(dict(baskets=n, control=by_scenario, scores=score, examples=examples,
                                accounting="Local simulated compare-and-commit; guarded retry uses current attested schema."))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    arguments = parser.parse_args()
    analysis = evaluate()
    if arguments.record:
        STUDY.receipts.save(RESULT, analysis)
    elif analysis != STUDY.receipts.load(RESULT):
        raise ValueError("Concurrent financial settlement record differs from native execution")
    print(json.dumps({key: analysis[key] for key in ("baskets", "scores")}))
