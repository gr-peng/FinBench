"""Plan minimum-worst-cost release checks under partial cache attestations."""

import argparse
from collections import Counter
from dataclasses import replace
from functools import cache
from itertools import product
import json

import finch_financial_loss_experiment as billing
import native_cache_decision_commit as commit
import native_dependency_joint_release as release


OUTPUT = commit.OUTPUT.with_name("native_cache_partial_visibility.json")
FIELDS = ("vector", "table", "occupied", "table_stamp_matches")
STAGE_QUARTERS = 4
VISIBILITY = {
    "both_metadata": ("occupied", "table_stamp_matches"),
    "only_occupancy": ("occupied",),
    "only_revision": ("table_stamp_matches",),
    "hidden": (),
    "fresh_vector_only": ("vector",),
}


def physical_domain(overlap, old_table, records):
    ready = []
    given = {FIELDS.index(field): value for field, value in records.items()}
    for state in product((False, True), repeat=len(FIELDS)):
        v, t, occupied, current = state
        if not occupied and (not t or (overlap and not v)):
            continue
        if occupied and overlap and v and t:
            continue
        if current and t != old_table:
            continue
        if all(state[k] == value for k, value in given.items()):
            ready.append(state)
    return tuple(ready)


def route(offer, states, prices, reveal):
    if not states:
        raise ValueError("Cannot authorize an action from inconsistent receipts")

    @cache
    def solve(candidates):
        fits = [action for action in billing.engine.ACTIONS
                if all(action in release.actions(offer, row[:2]) for row in candidates)]
        if fits:
            return 0, None, fits[0]
        scored = []
        for name, fee in prices.items():
            column = FIELDS.index(name)
            a = tuple(row for row in candidates if row[column])
            b = tuple(row for row in candidates if not row[column])
            if a and b:
                scored.append((fee + max(solve(a)[0], solve(b)[0]), name))
        price, field = min(scored)
        return price, field, None

    queries = []
    bound, query, action = solve(states)
    while query is not None:
        value = reveal(query)
        queries.append(query)
        position = FIELDS.index(query)
        states = tuple(row for row in states if row[position] is value)
        if not states:
            raise ValueError("A signed observation is impossible in the advertised visibility contract")
        _, query, action = solve(states)
    spend = sum(prices[name] for name in queries)
    if spend > bound:
        raise AssertionError("Adaptive verification exceeded its minimax cost")
    return action, queries, spend, bound


def disclose(scope, field, value):
    body = ("cache-visibility-field/v1", scope, field, value)
    return body, commit.WIRE.sign(commit.SIGNING, body)


def read(scope, field, receipt):
    row, tag = receipt
    value, = commit.WIRE.verify(commit.SIGNING, (tuple(row), tag), "cache-visibility-field/v1", scope, field)
    return value


def measure():
    setup, _, inputs, _ = billing.inputs()
    rows = commit.STUDY.receipts.load(commit.TAPE)
    archive = [item for group in inputs.values() for item in group if item[1]["saving"] > 0]
    posted = billing.offers(archive, [commit.native.STAGES], setup["invoice_ticks_per_unit"])
    totals = {}
    for visible, fields in VISIBILITY.items():
        for unit in (0, 1, 2, 4, 8):
            memory = Counter()
            for i, row in enumerate(rows):
                scope = row["scope"]
                posted_one = replace(posted[i % len(posted)], name=scope)
                previous, passed = commit.native.checked(scope, "table", row["earlier_table"])
                current, vector = commit.native.checked(scope, "vector", row["recent_vector"])
                if current != tuple(row["latest_commit"][0]):
                    raise ValueError("The vector receipt is outside the expected slot")
                values = {
                    "vector": vector,
                    "table": commit.native.checked(scope, "table", row["final_table"])[1],
                    "occupied": row["latest_owners"][1] != "empty",
                    "table_stamp_matches": previous == tuple(row["latest_commit"][1]),
                }
                evidence = {field: disclose(scope, field, point) for field, point in values.items()}

                def retrieve(field):
                    return read(scope, field, evidence[field])

                known = {name: retrieve(name) for name in fields}
                states = physical_domain(row["keys_overlap"], passed, known)
                key = tuple(values[field] for field in FIELDS)
                if key not in states:
                    raise AssertionError("Actual native checkpoint is outside the computed belief")
                menu = {"vector": STAGE_QUARTERS, "table": STAGE_QUARTERS}
                if unit:
                    menu.update(occupied=unit, table_stamp_matches=unit)
                name, path, paid, worst = route(posted_one, states, menu, retrieve)
                if name not in release.actions(posted_one, key[:2]):
                    raise AssertionError("The minimax controller chose the wrong financial action")
                memory.update(tasks=1, paid_quarters=paid, certified_worst_quarters=worst,
                              native_checks=sum(field in ("vector", "table") for field in path),
                              metadata_reads=sum(field in ("occupied", "table_stamp_matches") for field in path),
                              fully_determined=not path)
            totals[f"{visible}/{unit}"] = memory
    return commit.STUDY.canonical(dict(modes=VISIBILITY, totals=totals, paired_native_trials=len(rows),
                                       prices="Native target read=4 units. Metadata bid is synthetic; 0 disables it."))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    options = parser.parse_args()
    result = measure()
    if options.record:
        commit.STUDY.receipts.save(OUTPUT, result)
    elif result != commit.STUDY.receipts.load(OUTPUT):
        raise ValueError("The partial visibility performance changed")
    print(json.dumps(result["totals"]))
