"""Replay durable queue histories over archived SEC filing pairs and invoice terms."""

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import financial_async_commit as async_commit
import sqlite_financial_contract_transfer as archival

OUT = archival.OUT.with_name("financial_async_commit.json")
TRACES = archival.OUT.with_name("financial_async_commit_traces.json")


@dataclass(frozen=True)
class Schedule:
    before_prepare: tuple = ()
    before_enqueue: tuple = ()
    while_queued: tuple = ()


# Each tuple is one atomic publication; 0 restores an original cell, 1 uses the later filing.
SCHEDULES = {
    "unchanged": Schedule(),
    "change_before_enqueue": Schedule(before_enqueue=(((0, 1),),)),
    "change_after_last_poll": Schedule(while_queued=(((0, 1),),)),
    "unrelated_after_last_poll": Schedule(while_queued=(((2, 0),),)),
    "restore_while_queued": Schedule(while_queued=(((0, 1),), ((0, 0),))),
    "same_blocker_after_publication": Schedule(before_prepare=(((0, 1),),), while_queued=(((1, 1),),)),
    "different_blocker_after_publication": Schedule(before_prepare=(((0, 1),),), while_queued=(((0, 0), (1, 1)),)),
    "blocker_lifted_after_last_poll": Schedule(before_prepare=(((0, 1),),), while_queued=(((0, 0),),)),
}


def inputs():
    cases, sources = archival.panel()
    spec, _, archive_groups, _ = archival.billing.inputs()
    rows = [pair for group in archive_groups.values() for pair in group if pair[1]["saving"] > 0 and pair[1]["fee"] > 0]
    quotes = archival.billing.offers(rows, [archival.ROWS], spec["invoice_ticks_per_unit"])
    return cases, sources, quotes, spec["invoice_ticks_per_unit"]


def publish(server, case, versions, entries):
    for publication in entries:
        updated = {}
        for index, version in publication:
            if index == len(archival.ROWS):
                updated["unrelated"] = case.original[1].payload
            else:
                cell = (case.original, case.revised)[version][index]
                updated[archival.ROWS[index]] = cell.payload
                versions[index] = version
        server.publish(updated)


def configure(path, case, offer, mode, *, intent_dedup=True, deployment=None):
    server = async_commit.Provider(path, offer, archival.KEY, mode, intent_dedup=intent_dedup)
    server.initialize(tuple(cell.payload for cell in case.original), case.revised[0].payload, deployment=deployment)
    return server


def replay(path, worker, case, offer, mode, schedule):
    # Alternate histories start from the same authority and signed job identity.
    deployment = async_commit.commitment(("paired-sqlite-deployment", offer.name, mode))
    server = configure(path, case, offer, mode, deployment=deployment)
    versions = [0, 0]
    publish(server, case, versions, schedule.before_prepare)
    attempt = server.prepare("initial")
    publish(server, case, versions, schedule.before_enqueue)
    enqueue_receipt = server.submit(attempt)
    poll_receipt = server.poll(attempt.identity)
    submitted = server.inspect(attempt, enqueue_receipt)
    last_poll = server.inspect(attempt, poll_receipt)
    prefix = async_commit.commitment((attempt.ticket, enqueue_receipt, poll_receipt))
    publish(server, case, versions, schedule.while_queued)
    # Oracle is derived from the scheduled archival rows. It does not participate in execution.
    current = all(cell.payload == case.original[i].payload for i, cell in enumerate(
        (case.original, case.revised)[version][i] for i, version in enumerate(versions)))
    skip_cost = offer.skip
    claim_cost = offer.supported if current else offer.skip + offer.fee
    ideal = "claim" if claim_cost < skip_cost else "skip"
    first = server.inspect(attempt, worker.submit(server.execute, attempt.identity).result())
    final = first
    if first[0] in ("stale_at_enqueue", "stale_at_commit", "action_changed"):
        retry = server.prepare("after-confirmed-rejection")
        server.submit(retry)
        final = server.inspect(retry, worker.submit(server.execute, retry.identity).result())
    effects = server.effects()
    if len(effects) != 1 or final[0] != "committed" or tuple(effects.values()) != (final[1],):
        raise AssertionError("Expected one terminal effect after the bounded repair")
    cost = claim_cost if final[1] == "claim" else skip_cost
    return {"enqueue": submitted[0], "last_poll": last_poll[0], "prefix": prefix,
                "proposed": first[1], "first_worker": first[0],
                "reference": ideal, "final": final[1], "wrong": int(ideal != final[1]), "regret": cost - min(skip_cost, claim_cost),
                "reissued": int(first is not final), "authority_checks": first[3] + (final[3] if first is not final else 0),
                "followup_prepares": int(first is not final)}


def recover(path, worker, case, offer, disruption, client):
    use_intent = client != "new_id_attempt_dedup_only"
    server = configure(path, case, offer, "worker_action", intent_dedup=use_intent)
    attempt = server.prepare("initial")
    enqueued = server.inspect(attempt, server.submit(attempt))[0]
    if disruption == "rollback_before_commit":
        try:
            worker.submit(server.execute, attempt.identity, interrupt=True).result()
        except async_commit.WorkerInterrupted:
            pass
        else:
            raise AssertionError("The injected interruption did not occur")
    else:
        worker.submit(server.execute, attempt.identity).result()
    # Suppress all worker replies to the client and reconstruct both provider and worker handles.
    reopened = async_commit.Provider(path, offer, archival.KEY, "worker_action", intent_dedup=use_intent)
    effects_before = len(reopened.effects())
    recovered = None
    if client == "same_id":
        resumed = reopened.inspect(attempt, reopened.submit(attempt))
        recovered = resumed if resumed[0] == "committed" else reopened.inspect(
            attempt, worker.submit(reopened.execute, attempt.identity).result())
    if client.startswith("new_id"):
        recovered_attempt = reopened.prepare("after-timeout")
        reopened.submit(recovered_attempt)
        recovered = reopened.inspect(recovered_attempt, worker.submit(reopened.execute, recovered_attempt.identity).result())
    effects_after = len(reopened.effects())
    return {"last_client_status": enqueued, "effects_before_recovery": effects_before,
                "final_status": recovered[0] if recovered else None,
                "effects": effects_after, "duplicate": max(0, effects_after - 1), "completed": int(effects_after > 0),
                "known_committed": int(recovered is not None and recovered[0] in ("committed", "superseded"))}


def measure():
    cases, source, quotes, unit = inputs()
    counts = defaultdict(Counter)
    disruptions = defaultdict(Counter)
    traces = []
    examples = {}
    with TemporaryDirectory(prefix="financial-async-commit-") as scratch, ThreadPoolExecutor(max_workers=1) as worker:
        path = Path(scratch)
        for index, case in enumerate(cases):
            quote = quotes[index % len(quotes)]
            offer = replace(quote, name=f"async/{index}")
            for name, schedule in SCHEDULES.items():
                paired = {}
                for mode in async_commit.POLICIES:
                    result = replay(path / f"{index}-{name}-{mode}.db", worker, case, offer, mode, schedule)
                    counts[mode].update({key: value for key, value in result.items() if type(value) is int})
                    counts[mode].update(replays=1, first_effect=int(result["first_worker"] == "committed"))
                    paired[mode] = result
                traces.append({"issuer": case.issuer, "period": case.period, "row": quote.name, "scenario": name,
                                   "original": [c.payload for c in case.original], "updated": [c.payload for c in case.revised],
                                   "quote": {"skip": quote.skip, "claim": quote.supported, "failure_fee": quote.fee},
                                   "policies": paired})
                examples.setdefault(name, paired)
            for disruption in ("lost_after_commit", "rollback_before_commit"):
                offer = replace(quote, name=f"recovery/{index}/{disruption}")
                for client in ("same_id", "stop", "new_id_attempt_dedup_only", "new_id_intent_dedup"):
                    result = recover(path / f"{index}-{disruption}-{client}.db", worker, case, offer, disruption, client)
                    disruptions[f"{disruption}/{client}"].update(cases=1, **{
                        key: value for key, value in result.items() if type(value) is int})
    report = {"source": source, "cases": len(cases), "issuers": len({case.issuer for case in cases}),
                  "available_quotes": len(quotes), "invoice_ticks_per_unit": unit,
                  "schedules": list(SCHEDULES), "comparisons": counts, "recovery": disruptions, "examples": examples}
    return json.loads(json.dumps(report)), json.loads(json.dumps(traces))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    summary, traces = measure()
    if args.record:
        archival.billing.save(OUT, summary)
        archival.billing.save(TRACES, traces)
    elif archival.billing.load(OUT) != summary or archival.billing.load(TRACES) != traces:
        raise ValueError("The asynchronous commit replay changed")
    print(json.dumps({key: summary[key] for key in ("cases", "issuers", "comparisons", "recovery")}))
