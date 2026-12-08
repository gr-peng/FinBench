"""Separate execution and tariff ambiguity with paid quotes on completed shadow orders."""

import argparse
from collections import Counter
from itertools import product

import vintage_queue_paired_stop_experiment as study

OUT = study.SUMMARY.with_name(f"{study.NAME}_quotes.json")
PRICE = (.25, .75)


def quote_plan(tariffs, orders, base, paid, fee):
    """Choose an already-executed exposure whose binding quote certifies additional value."""
    values = [base + tariff.fee(orders[0]) - tariff.fee(orders[1]) for tariff in tariffs]
    rejected = min(values) <= paid + 1e-9
    if not rejected or max(values) <= paid + fee + 1e-9:
        return None
    plans = []
    for arm, delay in enumerate(orders):
        partitions = {}
        for tariff, value in zip(tariffs, values, strict=True):
            partitions.setdefault(tariff.fee(delay), []).append(value)
        # The shadow charges are sunk. Approve only when the entire episode can still break even.
        effect = sum(len(group) * min(group) for group in partitions.values() if min(group) > paid + fee + 1e-9)
        plans.append((effect / len(values) - fee, arm, partitions))
    value, arm, partitions = max(plans, key=lambda choice: (choice[0], -choice[1]))
    return (arm, partitions, value) if value > 1e-9 else None


def settlement(steps, cohorts):
    positions, total = [{}, {}], [0, 0]
    for row in steps:
        arm = row["arm"]
        positions[arm][row["job"]] = len(positions[arm]) + 1
        total[arm] += row["task_cost"]
    return [study.stop.exposure(p, cohorts) for p in positions], total[0] - total[1]


def run():
    for path, digest in study.files.load(study.SEAL).items():
        if study.files.sha((study.ROOT / path).read_bytes()) != digest:
            raise ValueError(f"Paired scoring input changed: {path}")
    cfg, manifest = study.files.load(study.PROTOCOL), study.files.load(study.MANIFEST)
    traces = study.files.load(study.TRACE)
    formulas = [study.prior.previous.TRUTH[style] for style in cfg["tariffs"]]
    summary, cases = {}, {}
    for name, term, _, market, slots, cohorts, _ in study.prior.panel_data(cfg, manifest):
        for style, shadow_price in product(cfg["tariffs"], cfg["shadow_prices"]):
            exact_key = f"{name}/{term}/{style}/exact/price{shadow_price}"
            registry_key = f"{name}/{term}/{style}/registry/price{shadow_price}"
            expected, recorded = (traces[key]["full"] for key in (exact_key, registry_key))
            for fee in PRICE:
                key = f"{registry_key}/quote{fee}"
                total, details = Counter(), []
                truth = study.prior.previous.TRUTH[style]
                for row, exact, slate in zip(recorded, expected, slots, strict=True):
                    total["registry_full_net"] += row["net"]
                    total["known_tariff_full_net"] += exact["net"]
                    if not row["offered"] or row["program_count"] == 1:
                        total["quote_full_net"] += row["net"]
                        continue
                    if row["sizes"] != [len(slate), len(slate)] or row["sizes"] != exact["sizes"]:
                        raise ValueError("Binding production quote requires a completed registered shadow path")
                    orders, base = settlement(row["steps"], cohorts)
                    if base + truth.fee(orders[0]) - truth.fee(orders[1]) != exact["gain"]:
                        raise ValueError("Quote verifier did not match the archived full production result")
                    total["unknown_offered"] += 1
                    choice = quote_plan(formulas, orders, base, row["paid"], fee)
                    if choice is None:
                        total["quote_full_net"] += row["net"]
                        continue
                    arm, branches, value = choice
                    invoice = truth.fee(orders[arm])
                    approve = min(branches[invoice]) > row["paid"] + fee + 1e-9
                    if approve and exact["gain"] <= row["paid"] + fee + 1e-9:
                        raise ValueError("Binding quote rejected a real feasible fee program")
                    total["quote_full_net"] += (exact["gain"] if approve else 0) - row["paid"] - fee
                    total["quotes"] += 1
                    total["new_approvals"] += approve
                    details.append(dict(authority=row["authority"], exposure=list(orders[arm]), quote=invoice,
                                        approve=approve, fee=fee, expected_increment=value, realized_gain=exact["gain"]))
                summary[key], cases[key] = dict(total), details
    return dict(profile=summary, selected=cases, source=study.files.sha(study.SEAL.read_bytes()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    result = run()
    if args.record:
        study.record(OUT, result)
    elif result != study.files.load(OUT):
        raise ValueError("Binding quote diagnostic did not reproduce")
    print(f"Verified {sum(len(entries) for entries in result['selected'].values())} production-binding quotes")
