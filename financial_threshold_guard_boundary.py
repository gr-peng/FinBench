"""Rescope the worker's evidence lease after enqueue and compare signed histories."""

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

from financial_async_commit import commitment
from financial_threshold_guard import UNKNOWN, GuardProvider
from financial_threshold_guard_experiment import OUT as MAIN
from financial_threshold_guard_experiment import (
    coverage,
    oracle,
    prepare_panel,
    publish,
    states,
)
from sqlite_financial_contract_transfer import KEY, billing

OUT = MAIN.with_name("financial_threshold_guard_boundary.json")


def current_coverage(worker, receipt):
    with closing(worker.connect()) as db, worker.write(db):
        try:
            return worker.check_coverage(db, receipt)
        except ValueError:
            return None


def replay(path, executor, item, rates, *, retract, revise):
    q = item.quote
    provider = GuardProvider(path, q, KEY, item.rates, strategy="runtime_proof")
    provider.initialize(item.original, item.revised[0], deployment=commitment(("rebind", q.name)))
    attestation = provider.advertise()
    job = provider.prepare("pending")
    enqueue = provider.submit(job)
    poll = provider.poll(job.identity)
    if retract:
        provider.reconfigure(rates)
    before = (1,) * len(q.required)
    revoked_role = q.vetoes[-1]
    observed = tuple(int(not revise or role != revoked_role) for role in q.required)
    publish(provider, item, before, observed)
    reopened = GuardProvider(path, item.quote, KEY, {}, strategy="runtime_proof")
    latest = reopened.advertise()
    report = reopened.inspect(job, executor.submit(reopened.execute, job.identity).result())
    return {
        "prefix": commitment((attestation, job.ticket, enqueue, poll)),
        "live_roles": current_coverage(reopened, latest), "old_receipt_accepted": current_coverage(reopened, attestation)
        is not None,
        "result": report[0], "action": report[1], "performed": reopened.effects().get(job.identity),
        "expected": oracle(q, observed)[0], "checks": report[3], "read_roles": reopened.last_reads,
    }


def certificate_floor(item, rates, world, action):
    """Offline cost lower bound of a clairvoyant single certified permit."""
    role_index = [item.quote.required.index(role) for role in rates]
    best = None
    for k in range(len(role_index) + 1):
        for subset in combinations(role_index, k):
            price = sum(rates[item.quote.required[index]] for index in subset)
            if best is not None and price >= best:
                continue
            partial = tuple(world[i] if i in subset else UNKNOWN for i in range(len(world)))
            if item.quote.permission(partial, action) is True:
                best = price
    return best


def proof_ceiling(heldout):
    from financial_threshold_guard_experiment import PROFILES

    rows = defaultdict(Counter)
    for item in heldout:
        for profile in PROFILES:
            rates = coverage(item, profile)
            for _, after in states(item).values():
                best, _ = oracle(item.quote, after)
                necessary_cost = certificate_floor(item, rates, after, best)
                rows[profile].update(tests=1, decidable=int(necessary_cost is not None),
                                     min_certificate_cost=necessary_cost or 0)
    return dict(rows)


def run():
    heldout = [item for item in prepare_panel() if item.group == "heldout"]
    totals = defaultdict(Counter)
    examples = {}
    schedules = ("retained", "quorum_survives", "missing_veto_current", "missing_veto_revised", "full_veto_revised")
    with TemporaryDirectory(prefix="filing-authority-rebind-") as tmp, ThreadPoolExecutor(max_workers=2) as executor:
        for item in heldout:
            if not item.quote.vetoes:
                continue
            veto = item.quote.vetoes[-1]
            partial = {role: price for role, price in item.rates.items() if role != veto}
            quorum = coverage(item, "quorum_covered")
            variants = ((item.rates, False, False), (quorum, True, False), (partial, True, False),
                        (partial, True, True), (item.rates, False, True))
            pair = {}
            for schedule, (rates, retract, revise) in zip(schedules, variants, strict=True):
                path = Path(tmp) / f"{item.quote.name.rsplit('/', 1)[1]}-{schedule}.db"
                outcome = replay(path, executor, item, rates, retract=retract, revise=revise)
                pair[schedule] = outcome
                totals[schedule].update(cases=1, accepted_old=int(outcome["old_receipt_accepted"]),
                                        committed=int(outcome["result"] == "committed"),
                                        refused=int(outcome["result"] == "action_changed"),
                                        unresolved=int(outcome["result"] == "evidence_incomplete"))
            assert len({row["prefix"] for row in pair.values()}) == 1
            current, revised = (pair[name] for name in ("missing_veto_current", "missing_veto_revised"))
            assert current["expected"] != revised["expected"] and current["read_roles"] == revised["read_roles"]
            examples.setdefault(item.quote.name, pair)
    return json.loads(json.dumps({"totals": totals, "proof_ceiling": proof_ceiling(heldout), "examples": examples}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    report = run()
    if args.record:
        billing.save(OUT, report)
    elif billing.load(OUT) != report:
        raise ValueError("The threshold rebind experiment changed")
    print(json.dumps({key: value for key, value in report.items() if key != "examples"}))
