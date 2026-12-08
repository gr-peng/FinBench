"""Buy only decision-relevant verification after concurrent cache mutations."""

import argparse
from collections import Counter
from dataclasses import replace
from itertools import product
import json

import finch_financial_loss_experiment as billing
import native_cache_interleaving as native
import native_dependency_joint_release as release


STUDY = native.study
WIRE = STUDY.receipts.r
SIGNING = STUDY.receipts.KEY
OUTPUT = STUDY.receipts.REPORT.with_name("native_cache_decision_commit.json")
TAPE = STUDY.receipts.REPORT.with_name("native_cache_concurrent_traces.json")
ALL = tuple(product((False, True), repeat=2))
MODES = ("fresh", "epoch_only", "global_recheck", "key_recheck", "joint_occupied", "schema_attestation")


def attestation(scope, table_version, *, global_unchanged, overlap, slot, granularity):
    if granularity == "occupancy":
        disclosed = slot != "empty"
    elif granularity == "typed":
        disclosed = slot
    else:
        raise ValueError("Unknown cache evidence granularity")
    body = ("cache-decision-at-commit/v1", scope, granularity, table_version, global_unchanged, overlap, disclosed)
    return body, WIRE.sign(SIGNING, body)


def verified_capsule(scope, stamp, granularity):
    raw, sig = stamp
    version, unchanged, overlap, shape = WIRE.verify(
        SIGNING, (tuple(raw), sig), "cache-decision-at-commit/v1", scope, granularity)
    return tuple(version), unchanged, overlap, shape


def worlds(vector, overlap, *, table_current=None, occupied=None, observed_owner=None):
    unknown = tuple(s for s in ALL if s[0] is vector)
    if table_current is not None:
        unknown = tuple(s for s in unknown if s[1] is table_current)
    if occupied is False:
        unknown = tuple(s for s in unknown if s[1] and (not overlap or s[0]))
    if overlap and occupied is True:
        unknown = tuple(s for s in unknown if not all(s))
    if observed_owner is not None:
        if observed_owner not in ("empty", "table", "vector", "other_table"):
            raise ValueError("Unregistered owner type")
        table_ok = observed_owner in ("empty", "table")
        vector_ok = observed_owner in ("empty", "vector")
        unknown = tuple(s for s in unknown if s[1] is table_ok and (not overlap or s[0] is vector_ok))
    if not unknown:
        raise ValueError("Signed cache evidence has no registered interpretation")
    return unknown


def recommend(mode, offer, scope, row):
    capsule_mode = "typed" if mode == "schema_attestation" else "occupancy"
    token = attestation(scope, row["latest_commit"][1], global_unchanged=not row["stamp_changed"],
                        overlap=row["keys_overlap"], slot=row["latest_owners"][1], granularity=capsule_mode)
    current_version, unchanged, overlap, evidence = verified_capsule(scope, token, capsule_mode)
    previous, before = native.checked(scope, "table", row["earlier_table"])
    _, vector = native.checked(scope, "vector", row["recent_vector"])

    def read(index):
        if index != 1:
            raise ValueError("A current vector audit is already attached")
        version, passed = native.checked(scope, "table", row["final_table"])
        if version != current_version:
            raise ValueError("An audit receipt cannot be consumed after its revision")
        return passed

    if mode == "fresh":
        _, table = native.checked(scope, "table", row["final_table"])
        return release.actions(offer, (vector, table))[0], 1, token
    if mode == "epoch_only":
        if previous[0] != current_version[0]:
            return release.actions(offer, (vector, read(1)))[0], 1, token
        return release.actions(offer, (vector, before))[0], 0, token
    valid = unchanged if mode == "global_recheck" else previous == current_version
    table = before if valid else None
    visible_occupancy = evidence if mode == "joint_occupied" else None
    typed = evidence if mode == "schema_attestation" else None
    possible = worlds(vector, overlap, table_current=table, occupied=visible_occupancy, observed_owner=typed)
    action, queries, _ = release.plan_action(offer, possible, read)
    return action, queries, token


def tape():
    private_rows = [dict(version=version, source=source, scope=scope, **row)
                    for version, source, scope, row in native.trials()]
    return STUDY.canonical(private_rows)


def measure(rows):
    config, _, sources, _ = billing.inputs()
    archive = [pair for all_rows in sources.values() for pair in all_rows]
    positives = [item for item in archive if item[1]["saving"] > 0]
    totals = {}
    by_scenario = {}
    examples = {}
    for workload, ledger in (("all_prices", archive), ("positive_prices", positives)):
        ledger = sorted(ledger, key=lambda item: WIRE.commitment(("concurrent-cache-quote", item[0])))
        pool = billing.offers(ledger, [native.STAGES], config["invoice_ticks_per_unit"])
        for index, row in enumerate(rows):
            offer = replace(pool[index % len(pool)], name=row["scope"])
            actual = tuple(row["current_pair"])
            eligible = release.actions(offer, actual)
            true_cost = {"skip": offer.skip, "claim": offer.supported if all(actual) else offer.skip + offer.fee}
            for method in MODES:
                choice, extra_queries, proof = recommend(method, offer, row["scope"], row)
                loss = true_cost[choice] - min(true_cost.values())
                update = dict(tasks=1, wrong=int(choice not in eligible), extra_target_queries=extra_queries,
                              regret_ticks=loss, claims=int(choice == "claim"))
                totals.setdefault(f"{workload}/{method}", Counter()).update(update)
                by_scenario.setdefault(f'{workload}/{row["version"]}/{row["scenario"]}/{int(row["fenced"])}/{method}',
                                       Counter()).update(update)
                if loss and workload == "positive_prices":
                    examples.setdefault(method, dict(scope=row["scope"], scenario=row["scenario"],
                                                      prior=row["naive_pair"], actual=actual, chosen=choice,
                                                      expected=eligible, regret_ticks=loss, attestation=proof))
    for key, totals_one in totals.items():
        if not key.endswith("/epoch_only") and totals_one["wrong"]:
            raise ValueError("A concurrent decision guard disagreed with the native financial receipt")
    return STUDY.canonical(dict(costs=totals, matched_cases=len(rows), by_scenario=by_scenario,
                                first_failed_release=examples, native_trace_digest=WIRE.commitment(rows)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--native", action="store_true", help="Re-execute the pinned packages before checking the tape")
    args = parser.parse_args()
    if args.record:
        rows = tape()
        STUDY.receipts.save(TAPE, rows)
    else:
        rows = STUDY.receipts.load(TAPE)
        if args.native and tape() != rows:
            raise ValueError("A frozen concurrent trial changed")
    result = measure(rows)
    if args.record:
        STUDY.receipts.save(OUTPUT, result)
    elif STUDY.receipts.load(OUTPUT) != result:
        raise ValueError("Concurrent financial actions changed")
    print(json.dumps(result["costs"]))
