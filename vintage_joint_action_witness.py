"""Compare all-receipt validity with a sufficient witness for a threshold decision."""

from collections import Counter
from decimal import Decimal

import vintage_joint_receipt_commit_experiment as study


sim = study.sim
SUMMARY = study.SUMMARY.with_name("vintage_joint_action_witness_diagnostic.json")


def witness(receipts, valid_indices, threshold):
    approvals = tuple(i for i in valid_indices if receipts[i].approval)
    rejections = tuple(i for i in valid_indices if not receipts[i].approval)
    negative = len(receipts) - threshold + 1
    if len(approvals) >= threshold:
        return True, approvals[:threshold]
    if len(rejections) >= negative:
        return False, rejections[:negative]
    return None


def acquire_one(receipts, ready, failed, threshold):
    positives = sum(receipts[i].approval for i in ready)
    to_approve = threshold - positives
    to_reject = len(receipts) - threshold + 1 - (len(ready) - positives)
    prefer = to_approve < to_reject
    return (min(failed, key=lambda i: (receipts[i].approval != prefer, i)),)


def execute(flight, threshold, policy, fees, attempts=3):
    ledger = sim.Ledger(flight, fees)
    receipts = list(flight.initial)
    issued = range(len(receipts))
    tick = len(receipts) + 1
    for attempt in range(attempts):
        truth = flight.at(tick)
        failed = sim.conflicts(receipts, truth, "full_vector")
        ready = [i for i in issued if i not in failed]
        proof = witness(receipts, ready, threshold)
        ledger.totals.update(submissions=1, fees=fees["submit"])
        if proof is not None and (policy != "full" or not failed):
            granted, included = proof
            if granted != (sum(s.approval for s in truth) >= threshold):
                raise ValueError("An accepted decision disagrees with the committed truth")
            # Repeating after an acknowledgement loss reads the immutable result for this same ID.
            ledger.totals.update(settled=1, approval=int(granted), evidence=len(included),
                                 ignored_stale=len(failed), fees=int(flight.lost_ack) * fees["submit"])
            tick += int(flight.lost_ack)
            break
        ledger.totals["rejected"] += 1
        if attempt + 1 == attempts:
            break
        refresh = acquire_one(receipts, ready, failed, threshold) if policy == "minimal_by_vote" else failed
        for source in refresh:
            tick += 1
            receipts[source] = ledger.checkout(source, receipts[source], tick)
        tick += 1
    ledger.totals.update(jobs=1, elapsed_ticks=tick, unsettled=1 - ledger.totals["settled"])
    return ledger.totals


def replay():
    cfg = study.files.load(study.PROTOCOL)
    detailed = study.files.load(study.SUMMARY)["detailed"]
    minimum = Decimal(cfg["minimum_revision_points"])
    metrics = {}
    for key, cases in detailed.items():
        width, profile, seed = key.split("/")
        width, seed = int(width), int(seed)
        for case in cases:
            before, after = [], []
            for row in case["receipts"]:
                older, newer = map(Decimal, row["growth"])
                floor = Decimal(row["trigger"])
                first = sim.Receipt((row["series"], row["quarter"]), 0, 0, older >= floor)
                updated = sim.Receipt(first.scope, 0, 1, newer >= floor) if abs(newer - older) > minimum else first
                before.append(first)
                after.append(updated)
            flight = study.scenarios(tuple(before), profile, tuple(after), (case["edition"] + seed) % width, width)
            for aggregate, threshold in (("unanimity", width), ("strict_majority", width // 2 + 1)):
                outcome = metrics.setdefault(f"{aggregate}/{key}", {})
                for policy in ("full", "retain_witness", "minimal_by_vote"):
                    arm = execute(flight, threshold, policy, cfg["fees"])
                    if aggregate == "unanimity" and policy == "full":
                        earlier = case["metrics"]["retain_valid_receipts"]
                        if any(arm[a] != earlier.get(b, 0) for a, b in (
                            ("fees", "fees"), ("elapsed_ticks", "elapsed_ticks"), ("settled", "acknowledged_valid")
                        )):
                            raise ValueError("The diagnostic reran a different baseline trajectory")
                    outcome.setdefault(policy, Counter()).update(arm)
    binding = {p.name: study.files.sha(p.read_bytes()) for p in (study.SEAL, study.SUMMARY, study.PROTOCOL)}
    study.record(SUMMARY, dict(binding=binding, grouped=metrics))
    print(f"Replayed {sum(outcome['full']['jobs'] for outcome in metrics.values())} decision-rule diagnostic cases", flush=True)


if __name__ == "__main__":
    replay()
