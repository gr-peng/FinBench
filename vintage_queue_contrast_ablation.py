"""Compare receipt choices under the same factual FIFO schedule and budget cap."""

import argparse
from collections import Counter
from itertools import product
import json

import vintage_queue_contrast_experiment as study

OUT = study.SUMMARY.with_name("vintage_queue_contrast_matched_reads.json")


def recheck():
    files = study.files
    for filename, checksum in files.load(study.SEAL).items():
        if files.sha((study.ROOT / filename).read_bytes()) != checksum:
            raise ValueError(f"A frozen decision artifact changed: {filename}")
    cfg = files.load(study.PROTOCOL)
    queue_cfg = files.load(study.parent.PROTOCOL) | {"seed": cfg["seed"]}
    base = files.load(study.parent.prior.PARENT.PROTOCOL)
    assets = files.load(study.MANIFEST)["assets"]
    vintages = files.load(study.parent.prior.PARENT.parent.prior.prior.PROTOCOL)["receiver_vintages"]
    books = study.archive.editions(assets, vintages)
    samples = {name: tuple(study.parent.archived_batches(queue_cfg, base, books, vintages, name))
               for name in queue_cfg["macro_profiles"]}
    samples["edgar"] = tuple(sorted(study.parent.sec_batches(queue_cfg, base), key=lambda c: c.authority.split("/")[1]))
    matrix = {}
    for (name, batches), layout in product(samples.items(), cfg["clock_layouts"]):
        receiver = study.Receiver(cfg, queue_cfg, base, queue_cfg["layouts"][layout], batches)
        details = {}
        totals = {k: Counter() for k in ("receipt_only", "bills", "targeted", "random")}
        for i, case in enumerate(batches):
            paid = {"targeted": receiver.audit(i, "fifo", cfg["audit_cap"], "targeted"),
                    "random": receiver.audit(i, "fifo", cfg["audit_cap"], "random")}
            records = paid | {"receipt_only": receiver.audit(i, "fifo", 0, "targeted", use_bills=False),
                              "bills": receiver.audit(i, "fifo", 0, "targeted")}
            true = receiver.run(i, "fifo")["objective"] - receiver.run(i, "reorder")["objective"]
            for method, audit in records.items():
                lo, hi = audit["bounds"]
                if not lo <= true <= hi:
                    raise ValueError("A matched audit did not contain realized alternate cost")
                totals[method].update(dict(jobs=1, resolved=int(study.sim.resolved((lo, hi))),
                                           exact=int(lo == hi), width=hi - lo, fee=audit["fee"],
                                           buys=len(audit["reads"]), certain_gain=int(lo > 0),
                                           certain_loss=int(hi < 0)))
            details[case.authority] = dict(true=true, arms=records)
        matrix[f"{name}/{layout}"] = dict(totals={k: dict(t) for k, t in totals.items()}, rows=details)
    seal = str(study.SEAL.relative_to(study.ROOT))
    return dict(source={seal: files.sha(study.SEAL.read_bytes())}, contrasts=matrix)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    result = recheck()
    payload = json.loads(json.dumps(result))
    if args.record:
        study.record(OUT, payload)
    elif payload != study.files.load(OUT):
        raise ValueError("The matched selective audits did not replay")
    count = sum(len(panel["rows"]) for panel in payload["contrasts"].values())
    print(f"Verified {count} matched receipt-audit comparisons")
