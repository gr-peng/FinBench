"""Check whether two settlement tariffs reverse decisions on identical archived executions."""

import argparse
from collections import Counter

import vintage_queue_growth_window as growth
import vintage_queue_receipt_revalidation_experiment as study

OUT = study.SUMMARY.with_name("vintage_queue_contract_shift_feasibility.json")
TARIFFS = (1, 4, 8)


def bill_delay(row, cohort):
    positions = {t["index"]: t["time"] for t in row["tasks"]}
    return sum(max(0, positions[index] - target) for target, index in enumerate(cohort, 1))


def screen(receiver, cohorts):
    counts = {rate: Counter() for rate in TARIFFS}
    for i in range(len(receiver.batches)):
        fifo, reorder = [receiver.run(i, mode) for mode in ("fifo", "reorder")]
        gain = fifo["objective"] - reorder["objective"]
        _, projections = receiver.hypothetical(i)
        law = study.prior.laws(projections)["direct"]
        reply = study.prior.stamp_bit(receiver.buy(i, law.site))
        exposure = [bill_delay(fifo, group) - bill_delay(reorder, group) for group in cohorts]
        for rate, stats in counts.items():
            intake, exports = (gain + rate * d for d in exposure)
            stats["batches"] += 1
            stats["strict_reversals"] += intake * exports < 0
            stats["any_tie"] += not intake or not exports
            stats[f"sample_{reply}"] += 1
            for contract, value in (("intake", intake), ("exports", exports)):
                stats[f"advantages_{contract}_{reply}"] += value
                stats[f"reorder_preferred_{contract}"] += value > 0
    for stats in counts.values():
        for contract in ("intake", "exports"):
            a, b = (stats[f"advantages_{contract}_{z}"] for z in (0, 1))
            merit = max(0, a) + max(0, b) - max(0, a + b)
            stats[f"in_sample_conditional_advantage_{contract}"] = merit
    return counts


def audit():
    for path, digest in study.files.load(study.SEAL).items():
        if study.files.sha((study.ROOT / path).read_bytes()) != digest:
            raise ValueError(f"Feasibility input changed: {path}")
    cfg = study.files.load(study.PROTOCOL)
    pconf, cconf, qconf, _, base = study.prior.prior.configs()
    qconf |= {"seed": cfg["seed"]}
    releases = study.files.load(study.queue.prior.PARENT.parent.prior.prior.PROTOCOL)["receiver_vintages"]
    assets = study.files.load(study.MANIFEST)["assets"]
    books = {code: tuple(growth.editions(study.archive.philly.archive, code, row, releases))
             for code, row in assets.items()}
    data = {kind: tuple(study.queue.archived_batches(qconf, base, books, releases, kind))
            for kind in qconf["macro_profiles"]}
    data["edgar"] = tuple(sorted(study.queue.sec_batches(qconf, base), key=lambda b: b.authority.split("/")[1]))
    by_panel = {}
    for term, layout in (("early", pconf["early_layout"]), ("late", qconf["layouts"]["elastic"])):
        for kind, cases in data.items():
            receiver = study.prior.prior.Receiver(pconf, cconf, qconf, base, layout, cases, (kind,) * len(cases))
            cohorts = ((0, 1), tuple(layout["exports"]))
            by_panel[f"{kind}/{term}"] = screen(receiver, cohorts)
    return dict(source=study.files.sha(study.SEAL.read_bytes()), panels=by_panel)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    result = study.json.loads(study.json.dumps(audit(), sort_keys=True))
    if args.record:
        study.record(OUT, result)
    elif result != study.files.load(OUT):
        raise ValueError("Contract-shift feasibility check did not reproduce")
    print(f"Verified matched contract changes for {sum(p['1']['batches'] for p in result['panels'].values())} batches")
