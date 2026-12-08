"""Replay one decision interpreter across the two previously instrumented tools."""

import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path
import sys

import financial_tool_contract as proto
import finch_financial_loss_experiment as billing
import native_cache_decision_commit as cache
import native_talib_concurrent_receipts as intervals
import talib_state_replay as talib


OUT = billing.REPORT.with_name("financial_contract_replay.json")
KEY = b"cross-tool-financial-contract-local-fixture"


def live_offer(roles, name, ticks=(10, 4, 2)):
    return billing.engine.Offer(name, roles, *ticks)


def finish(contract, known, observe):
    for role, value in known.items():
        contract.observe(contract.receipt("carried/" + role, role, value))
    calls = 0
    while not contract.admissible():
        _, channel = contract.plan()
        if channel is None:
            return None, calls
        reply = contract.receipt(f"audit/{calls}", channel, observe(channel))
        calls += contract.observe(reply)
    ticket = contract.authorize(contract.admissible()[0])
    return proto.Settlement(KEY, contract.scope.request, lambda: contract.scope).settle(ticket), calls


def quantstats():
    rows = billing.load(cache.TAPE)
    roles = cache.native.STAGES
    prices = dict.fromkeys(roles, 1)
    totals = {m: Counter() for m in ("reacquire", "scoped_receipts", "scoped_occupancy")}
    for row in rows:
        previous, old_table = cache.native.checked(row["scope"], "table", row["earlier_table"])
        vector_version, vector = cache.native.checked(row["scope"], "vector", row["recent_vector"])
        table_version, table = cache.native.checked(row["scope"], "table", row["final_table"])
        if (vector_version, table_version) != tuple(tuple(v) for v in row["latest_commit"]):
            raise ValueError("The two oracle snapshots do not share the final commit")
        outcome = dict(zip(roles, (vector, table), strict=True))
        overlap = row["keys_overlap"]
        occupied = row["latest_owners"][1] != "empty"
        offer = live_offer(roles, row["scope"])
        scope = proto.Scope("quantstats", proto.commitment(row["latest_commit"]), row["scope"], proto.commitment(offer.body))
        for mode, score in totals.items():
            if mode == "reacquire":
                action, calls = ("claim" if all(outcome.values()) else "skip"), len(roles)
            else:
                occupies_shared_slot = mode == "scoped_occupancy" and overlap and occupied
                available = prices | ({"all_current": 0} if occupies_shared_slot else {})
                contract = proto.Contract(KEY, scope, offer, proto.standard_channels(roles, available))
                known = {"vector": vector}
                if previous == table_version:
                    known["table"] = old_table
                if mode == "scoped_occupancy":
                    if overlap and occupied:
                        contract.observe(contract.receipt("shared-occupied-slot", "all_current", False))
                    elif not occupied:
                        known["table"] = True
                action, calls = finish(contract, known, outcome.__getitem__)
            truth = "claim" if vector and table else "skip"
            score.update(tasks=1, extra_target_queries=calls, wrong=action not in (truth, None), deferred=action is None)
    return totals


def talib_worker(package):
    core = talib.Core(package)
    training, *equities = list(talib.equities())
    footprint = talib.calibrate(core, training[1])["scope"]
    roles = ("safe_output",)
    channels = proto.standard_channels(roles, {"safe_output": 1})
    totals = {m: Counter() for m in ("reacquire", "global_covered", "scoped_covered", "scoped_no_coverage")}
    held = (*equities, *talib.holdouts())
    for (source, series), indicator in product(held, intervals.TABLE):
        dependencies = tuple(footprint[indicator])
        irrelevant = next(k for k in talib.TASK_SETTINGS if k not in dependencies)
        situations = {"unrelated": irrelevant}
        if dependencies:
            situations.update(relevant=dependencies[0], declared_gap=dependencies[0])
        for scenario, changed in situations.items():
            key = proto.commitment((package.__version__, source, indicator, scenario))
            _, timeline = intervals.deliver(core, series, indicator, key, changed, dependencies, scenario)
            _, global_before, local_before = proto.verify(
                intervals.study.receipts.KEY, timeline["before"], "talib-check-interval/v1", key, "before")
            _, global_after, local_after = proto.verify(
                intervals.study.receipts.KEY, timeline["after"], "talib-check-interval/v1", key, "after")
            certificate, _ = timeline["coverage"]
            complete, = proto.verify(intervals.study.receipts.KEY, timeline["coverage"], *certificate[:-1])
            truth = timeline["native_checks_unchanged"]
            offer = live_offer(roles, key)
            scope = proto.Scope("talib/" + package.__version__, proto.commitment(timeline["after"]), key,
                                proto.commitment(offer.body))
            for mode, score in totals.items():
                if mode == "reacquire":
                    action, charged = ("claim" if truth else "skip"), 1
                else:
                    complete_bound = complete or mode == "scoped_no_coverage"
                    interval = global_after == global_before if mode == "global_covered" else local_after == local_before
                    known = {"safe_output": True} if complete_bound and interval else {}
                    contract = proto.Contract(KEY, scope, offer, channels)
                    action, charged = finish(contract, known, lambda _: truth)
                score.update(tasks=1, extra_target_queries=charged, wrong=action not in (
                    "claim" if truth else "skip", None), deferred=action is None)
    return totals


def evaluate():
    q = quantstats()
    t = {entry["version"]: talib.run_wheel(entry, __file__) for entry in talib.manifest("sources")}
    if any(q[m]["wrong"] for m in q) or any(v[m]["wrong"] for v in t.values() for m in ("global_covered", "scoped_covered")):
        raise ValueError("The shared contract did not carry the certified native semantics")
    sqlite = billing.load(billing.REPORT.with_name("sqlite_financial_contract_transfer.json"))
    return json.loads(billing.engine.r.encoding(dict(heldout="SQLite WAL", quantstats=q, talib=t,
                                                     sqlite=sqlite["totals"], sqlite_sources=sqlite["selected"])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--worker", type=Path)
    parser.add_argument("--version")
    args = parser.parse_args()
    if args.worker is not None:
        sys.path.insert(0, str(args.worker))
        import talib as installed

        if installed.__version__ != args.version or not installed.__file__.startswith(str(args.worker)):
            raise ValueError("Unexpected native wheel import")
        print(json.dumps(talib_worker(installed)))
    else:
        result = evaluate()
        if args.record:
            billing.save(OUT, result)
        elif result != billing.load(OUT):
            raise ValueError("The cross-tool executable contract replay changed")
        print(json.dumps({k: result[k] for k in ("heldout", "quantstats", "talib")}))
