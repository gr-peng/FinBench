"""Collect matched, executable claim-vs-skip outcomes at the same public prefix."""

import argparse
from collections import Counter
from copy import copy
import json

import vintage_queue_interactive_experiment as benchmark

REPORT = benchmark.SUMMARY.with_name(f"{benchmark.NAME}_claim_pairs.json")


def fork(session, label):
    branch = copy(session)
    branch._session_key = (session._session_key, label)
    branch._proofs = dict(session._proofs)
    branch._offers = list(session._offers)
    branch._events = list(session._events)
    branch._available = {}
    branch._source = copy(session._source)
    branch._source.pending = dict(session._source.pending)
    return branch


def find(actions, target):
    candidates = [action for action in actions
                  if all(action.get(field) == target[field] for field in ("arm", "job", "policy"))]
    return next((a for a in candidates if a["kind"] == "reconstruct"),
                next((a for a in candidates if a["kind"] == "full"), None))


def run_paired(session, current, offered):
    keep = fork(session, "skip")
    buy = fork(session, "claim")
    chosen = find(keep.observe()["actions"], current)
    claim = next(a for a in buy.observe()["actions"]
                 if a["kind"] == "claim" and a["turn_issued"] == offered["turn_issued"])
    purchase = buy.step(claim["id"])
    matched = find(purchase["observation"]["actions"], current)
    pre_cost = session.state.paid
    if matched is None or chosen is None:
        return dict(matched=False)
    without = keep.step(chosen["id"])
    with_claim = buy.step(matched["id"])
    left, right = (step["receipt"][-1] for step in (without, with_claim))
    if tuple(left[k] for k in ("settled", "export", "likelihood")) != tuple(right[k] for k in (
            "settled", "export", "likelihood")):
        raise ValueError("Matched claim paths produced inconsistent financial signatures")
    paid_without = keep.state.paid - pre_cost
    paid_with = buy.state.paid - pre_cost
    return dict(matched=True, paid_with=paid_with, paid_without=paid_without, saving=paid_without - paid_with,
                executor_with=matched["kind"], executor_without=chosen["kind"])


def measure():
    if benchmark.hashes() != benchmark.files.load(benchmark.SEAL):
        raise ValueError("The interactive benchmark changed")
    contracts = benchmark.files.load(benchmark.PROTOCOL)["conditions"]
    dataset, stats = [], {}
    for fixture in benchmark.fixtures():
        for label in ("train", "price", "joint"):
            counter = stats.setdefault(label, Counter())
            for tariff in fixture.fees:
                session = fixture.session(contracts[label], tariff, (fixture.index, label, tariff))
                while not session.done:
                    observation = session.observe()
                    actions = observation["actions"]
                    default = benchmark.env.scripted(observation, "never")
                    target = next(a for a in actions if a["id"] == default)
                    if target["kind"] in ("reconstruct", "full"):
                        for offer in actions:
                            if offer["kind"] != "claim" or not offer["new_proof"] or offer["mean_after"] is None:
                                continue
                            outcome = run_paired(session, target, offer)
                            row = dict(job=fixture.index, archive=fixture.scope[0], date=fixture.scope[2],
                                       task=fixture.scope[3], tariff=tariff, contract=label, revision=observation["revision"],
                                       turn=observation["turn"], remaining=observation["remaining"],
                                       target=target["job"], arm=target["arm"], policy=target["policy"],
                                       fee=offer["fee"], age=observation["turn"] - offer["turn_issued"],
                                       fields=offer["fields"], focus_cost=offer["focus_cost"],
                                       predicted_after=offer["mean_after"], worst_after=offer["worst_after"],
                                       **outcome)
                            dataset.append(row)
                            counter.update(candidates=1, **{k: int(outcome.get("saving", 0.) * signal > 0.)
                                                            for k, signal in (("positive", 1), ("negative", -1))},
                                           comparable=int(outcome["matched"]), saving=outcome.get("saving", 0.))
                    session.step(benchmark.env.scripted(observation, "adaptive"))
    return dict(rows=dataset, counts=stats, source=benchmark.files.sha(benchmark.SEAL.read_bytes()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    result = measure()
    if args.record:
        benchmark.record(REPORT, result)
    elif result != benchmark.files.load(REPORT):
        raise ValueError("Matched claim paths did not reproduce")
    print(json.dumps(result["counts"], indent=2))
