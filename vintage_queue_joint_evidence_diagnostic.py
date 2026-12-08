"""Attribute priced abstention using matched fee regimes and fixed downstream traces."""

import argparse
from collections import Counter

import vintage_queue_joint_evidence_experiment as study

OUT = study.SUMMARY.with_name(f"{study.NAME}_diagnostic.json")


def price_ceiling(left, right):
    """Clairvoyant admission for the same post-quote continuation, keeping both quote costs."""
    takes = []
    for row in (left, right):
        if not row["offered"]:
            return 0.0
        quote = next((operation for operation in row["actions"] if operation["kind"] == "quote"), None)
        if quote is None:
            return 0.0
        charge = quote["cost"]
        takes.append((max(0, row["net"] + charge), charge))
    return max(0, sum(keep - quote for keep, quote in takes))


def verify():
    for key, digest in study.files.load(study.SEAL).items():
        if study.files.sha((study.ROOT / key).read_bytes()) != digest:
            raise ValueError(f"Joint-evidence score input changed: {key}")


def diagnostics():
    verify()
    cfg = study.files.load(study.PROTOCOL)
    board = study.files.load(study.TRACE)
    styles = cfg["tariffs"]
    by_price, groups = {}, {}
    for price in cfg["shadow_prices"]:
        stats = Counter()
        for left_key, left in board.items():
            if not left_key.endswith(f"/{styles[0]}/price{price}"):
                continue
            prefix = left_key.rsplit("/", 2)[0]
            right_key = f"{prefix}/{styles[1]}/price{price}"
            right = board[right_key]
            profile = Counter()
            for a, b in zip(left["quote_first"], right["quote_first"], strict=True):
                if (a["authority"], a["day"]) != (b["authority"], b["day"]):
                    raise ValueError("Fee styles do not share the same candidate workload")
                profile["matched_pairs"] += 1
                profile["offered_pairs"] += a["offered"] and b["offered"]
                ceiling = price_ceiling(a, b)
                profile["clairvoyant_positive_pairs"] += ceiling > 0
                profile["clairvoyant_net"] += ceiling
            for collection in (left, right):
                for trial, late, unpriced, q_first in zip(collection["joint_menu"], collection["late"],
                                                         collection["joint_completed"], collection["quote_first"],
                                                         strict=True):
                    if late["accept"] and not trial["accept"]:
                        profile["late_positive_missed"] += 1
                        profile["late_missing_gross"] += late["gross"]
                        profile["missed_at_entry"] += not trial["actions"]
                    profile["menu_only_approve"] += trial["accept"] and not unpriced["accept"]
                    profile["completed_only_approve"] += unpriced["accept"] and not trial["accept"]
                    profile["quote_first_positive"] += q_first["net"] > 0
                    profile["quote_first_positive_net"] += max(0, q_first["net"])
                    shadow = [[step["task"] for step in q_first["actions"]
                               if step["kind"] == "shadow" and step["arm"] == arm] for arm in range(2)]
                    shared_start = bool(shadow[0] and shadow[1] and shadow[0][0] == shadow[1][0])
                    profile["quote_first_positive_shared_start"] += shared_start and q_first["net"] > 0
                    profile["joint_opened"] += bool(trial["actions"])
                    profile["joint_approved"] += trial["accept"]
            groups[f"{prefix}/price{price}"] = dict(profile)
            stats.update(profile)
        by_price[str(price)] = dict(stats)
    return dict(prices=by_price, profiles=groups, source=study.files.sha(study.SEAL.read_bytes()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    report = diagnostics()
    if args.record:
        study.record(OUT, report)
    elif report != study.files.load(OUT):
        raise ValueError("The joint-evidence diagnosis did not reproduce")
    print(report["prices"])
