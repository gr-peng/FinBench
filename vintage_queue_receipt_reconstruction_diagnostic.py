"""Attribute reconstruction profits to equivalent transitions and extra primitive evidence."""

import argparse
from collections import Counter

import vintage_queue_receipt_reconstruction_experiment as study

OUT = study.SUMMARY.with_name(f"{study.NAME}_diagnostic.json")


def signature(step):
    return tuple(step[k] for k in ("arm", "job", "policy", "settled", "export", "likelihood"))


def settled(row):
    return [signature(x) for x in row["steps"] if x["kind"] in ("full", "deduced", "reconstructed")]


def verify_unit_prices(row, shadow_price):
    prices, paid = [], 0.
    for event in row["steps"]:
        if event["kind"] == "receipt":
            paid += event["charge"]
        elif event["kind"] == "reconstructed":
            if not 0 < paid < shadow_price - 1e-9:
                raise ValueError("A reconstructed transition did not honor its strict cost advantage")
            prices.append(paid)
            paid = 0.
        else:
            if paid:
                raise ValueError("Successful episode spent on an unreconstructed transition")
    if paid:
        raise ValueError("Successful episode ended with an unreconstructed transition")
    return prices


def diagnose():
    for k, v in study.files.load(study.SEAL).items():
        if study.files.sha((study.ROOT / k).read_bytes()) != v:
            raise ValueError(f"Receipt evaluation input changed: {k}")
    trace = study.files.load(study.TRACE)
    total, profiles = {}, {}
    for key, rows in trace.items():
        price = float(key.rsplit("price", 1)[1])
        summary = Counter()
        for direct, private, symbolic, stale in zip(rows["full"], rows["outcome_only"], rows["reconstruct"], rows["stale"],
                                                    strict=True):
            if len({(row["authority"], row["day"]) for row in (direct, private, symbolic, stale)}) != 1:
                raise ValueError("Receipt ablation is not aligned by scope")
            raw, rebuilt = settled(direct), settled(private)
            summary["shared_prefix_equal"] += all(a == b for a, b in zip(raw, rebuilt))
            summary["offered"] += direct["offered"]
            summary["extra_proofs_price_only"] += private["accept"] and not direct["accept"]
            summary["lost_proofs_price_only"] += direct["accept"] and not private["accept"]
            summary["extra_proofs_from_receipts"] += symbolic["accept"] and not private["accept"]
            summary["lost_proofs_from_receipts"] += private["accept"] and not symbolic["accept"]
            summary["new_gross_price_only"] += private["gross"] - direct["gross"]
            summary["new_gross_from_receipts"] += symbolic["gross"] - private["gross"]
            summary["same_approved_savings"] += (direct["paid"] - private["paid"]) if direct["accept"] and private["accept"] else 0.
            summary["stale_rejected"] += sum(bool(x.get("rejected")) for x in stale["steps"])
            summary["stale_bad_approvals"] += stale["accept"] and stale["gain"] < 0
            for label, trial in (("signature_only", private), ("all_receipts", symbolic)):
                rates = verify_unit_prices(trial, price)
                summary[label + "_reconstructed"] += len(rates)
                summary[label + "_paid_receipts"] += sum(rates)
                summary[label + "_structural_savings"] += price * len(rates) - sum(rates)
        profiles[key] = dict(summary)
        total.setdefault(str(price), Counter()).update(summary)
    return dict(prices={p: dict(counts) for p, counts in total.items()}, profiles=profiles,
                seal=study.files.sha(study.SEAL.read_bytes()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    summary = diagnose()
    if args.record:
        study.record(OUT, summary)
    elif summary != study.files.load(OUT):
        raise ValueError("Receipt reconstruction diagnosis did not reproduce")
    print(summary["prices"])
