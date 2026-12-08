"""Construct bill-identical contract pairs that require opposite dispatches."""

import argparse
from collections import Counter

import vintage_queue_growth_window as growth
import vintage_queue_tariff_synthesis_experiment as study
from vintage_queue_contract_shift_feasibility import bill_delay
from vintage_queue_tariff_synthesis import Tariff

OUT = study.SUMMARY.with_name("vintage_queue_tariff_synthesis_identifiability.json")
PAIR = Tariff(1, 0, 1), Tariff(1, 3, 1, "joint_delay", 2)


def compare(receiver, cohorts):
    counts = Counter()
    for i in range(len(receiver.batches)):
        rows = tuple(receiver.run(i, arm) for arm in ("fifo", "reorder"))
        exposures = [tuple(bill_delay(row, group) for group in cohorts) for row in rows]
        observed = tuple(f.fee(exposures[0]) for f in PAIR)
        unobserved = tuple(f.fee(exposures[1]) for f in PAIR)
        if exposures[0][0] != 0 or observed[0] != observed[1]:
            raise ValueError("The registered FIFO traces must have identical complete invoices")
        base = rows[0]["objective"] - rows[1]["objective"]
        g0, g1 = [base + old - new for old, new in zip(observed, unobserved, strict=True)]
        counts["batches"] += 1
        counts["same_fifo"] += 1
        counts["reorder_separates"] += unobserved[0] != unobserved[1]
        counts["reorder_separates_coarse"] += unobserved[0] // 4 != unobserved[1] // 4
        if g0 * g1 < 0:
            counts["opposite_optima"] += 1
            counts["reorder_separates_coarse_with_opposite_optima"] += unobserved[0] // 4 != unobserved[1] // 4
            g0, g1 = abs(g0), abs(g1)
            counts["deterministic_pointwise_bound"] += min(g0, g1)
            counts["randomized_pointwise_bound"] += g0 * g1 / (g0 + g1)
    return dict(counts)


def evaluate():
    for rel, checksum in study.files.load(study.SEAL).items():
        if study.files.sha((study.ROOT / rel).read_bytes()) != checksum:
            raise ValueError(f"Formula synthesis input changed: {rel}")
    cfg = study.files.load(study.PROTOCOL)
    pconf, cconf, qconf, _, base = study.prior.prior.prior.prior.configs()
    qconf |= {"seed": cfg["seed"]}
    releases = study.files.load(study.queue.prior.PARENT.parent.prior.prior.PROTOCOL)["receiver_vintages"]
    assets = study.files.load(study.MANIFEST)["assets"]
    books = {code: tuple(growth.editions(study.archive.philly.archive, code, row, releases))
             for code, row in assets.items()}
    workloads = {k: tuple(study.queue.archived_batches(qconf, base, books, releases, k))
                 for k in qconf["macro_profiles"]}
    workloads["edgar"] = tuple(sorted(study.queue.sec_batches(qconf, base), key=lambda b: b.authority.split("/")[1]))
    results = {}
    for term, layout in (("early", pconf["early_layout"]), ("late", qconf["layouts"]["elastic"])):
        for kind, cases in workloads.items():
            receiver = study.prior.prior.prior.prior.Receiver(pconf, cconf, qconf, base, layout, cases, (kind,) * len(cases))
            results[f"{kind}/{term}"] = compare(receiver, ((0, 1), tuple(layout["exports"])))
    return dict(source=study.files.sha(study.SEAL.read_bytes()),
                pair=[study.asdict(term) for term in PAIR], profiles=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    results = evaluate()
    if args.record:
        study.record(OUT, results)
    elif results != study.files.load(OUT):
        raise ValueError("Indistinguishable invoice comparison did not reproduce")
    print(f"Verified matched FIFO invoices in {sum(x['batches'] for x in results['profiles'].values())} archive batches")
