"""Price receipts for fixed pre-deployment gates and measure actual decision changes."""

import argparse
from collections import Counter
from math import isfinite

import vintage_queue_decision_gate_experiment as study

OUT = study.SUMMARY.with_name("vintage_queue_decision_gate_same_cutoffs.json")


def diagnose():
    for path, sha in study.files.load(study.SEAL).items():
        if study.files.sha((study.ROOT / path).read_bytes()) != sha:
            raise ValueError(f"Recorded gate input changed: {path}")
    cfg = study.files.load(study.PROTOCOL)
    pconf = study.files.load(study.parent.PROTOCOL)
    qconf = study.files.load(study.parent.queue_study.PROTOCOL) | {"seed": cfg["seed"]}
    base = study.files.load(study.parent.queue_study.prior.PARENT.PROTOCOL)
    events = base["common_events"]
    prior = pconf.get("stationary_stress", 0.42)
    fees = base["fees"]
    manifest = study.files.load(study.MANIFEST)["assets"]
    vintages = study.files.load(study.parent.queue_study.prior.PARENT.parent.prior.prior.PROTOCOL)["receiver_vintages"]
    books = study.archive.editions(manifest, vintages)
    data = {name: tuple(study.parent.queue_study.archived_batches(qconf, base, books, vintages, name))
            for name in qconf["macro_profiles"]}
    data["edgar"] = tuple(sorted(study.parent.queue_study.sec_batches(qconf, base),
                                 key=lambda x: x.authority.split("/")[1]))
    execution = study.files.load(study.TRACE)
    output = {}
    for tag, arms in execution.items():
        cases = data[tag.split("/")[0]]
        prices = {"value": 1.0, "entropy": 1.0, "stamp": 1.0,
                  "value_half_price": 0.5, "value_quarter_price": 0.25}
        totals = {k: Counter() for k in prices}
        headroom = Counter()
        rows = []
        for b, r in zip(cases, arms["decision"], strict=True):
            if b.authority != r["authority"]:
                raise ValueError("Matched probe trial does not use the registered held batch")
            conditional = r["conditional"]
            cutoff = r["cutoff"]
            actual = r["true_gain"]
            headroom["cases"] += 1
            headroom["clairvoyant_savings"] += max(0, actual) if r["action"] == "fifo" else max(0, -actual)
            eligible = isinstance(cutoff, (int, float)) and isfinite(cutoff)
            headroom["finite_cutoffs"] += eligible
            if not eligible:
                continue
            information = ((0, 1.0, 0.0), (1, 0.0, 1.0))
            oracle, _ = study.gate.probe_value(conditional, cutoff, prior, information)
            headroom["price_impossible_even_if_mode_known"] += oracle <= fees["stamp"] + 1e-9
            options = study.estimated_receipt_options(events, *b.probe[:2], fees, conditional, cutoff, prior)
            row = dict(authority=b.authority, actual_gain=actual, original_action=r["action"],
                       perfect_mode_value=oracle, arms={})
            for method, fraction in prices.items():
                offers = options if fraction == 1 else {
                    tool: dict(v, fee=v["fee"] * fraction, net=v["value"] - v["fee"] * fraction)
                    for tool, v in options.items()
                }
                root = "value" if method.startswith("value") else method
                chosen = study.choose_receipt(root, offers, cfg)
                count = totals[method]
                count["eligible"] += 1
                if chosen is None:
                    continue
                revealed = study.parent.contrast.sim.observation(b.probe[2], chosen)
                offer = offers[chosen]
                _, quiet, stressed = next(v for v in offer["law"] if v[0] == revealed)
                updated = study.gate.base.posterior(prior, quiet, stressed)
                action = study.gate.action(study.gate.gain(conditional, updated), cutoff)
                incremental = actual * (int(action == "reorder") - int(r["action"] == "reorder"))
                net = incremental - offer["fee"]
                count.update(dict(purchases=1, changed=int(action != r["action"]), paid=offer["fee"],
                                  gross=incremental, net=net, profitable=int(net > 0)))
                row["arms"][method] = dict(tool=chosen, revealed=revealed, updated=action, fee=offer["fee"],
                                            predicted_net=offer["net"], actual_net=net)
            rows.append(row)
        output[tag] = dict(headroom=dict(headroom), methods={k: dict(c) for k, c in totals.items()}, rows=rows)
    path = str(study.SEAL.relative_to(study.ROOT))
    return dict(source={path: study.files.sha(study.SEAL.read_bytes())}, profiles=output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    result = diagnose()
    if args.record:
        study.record(OUT, result)
    elif result != study.files.load(OUT):
        raise ValueError("The matched deployment-probe comparison did not reproduce")
    print(f"Verified {sum(p['headroom']['cases'] for p in result['profiles'].values())} fixed-cutoff comparisons")
