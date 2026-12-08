"""Replay paid and delayed byproduct attachment interfaces on matched shadows."""

import argparse
from collections import Counter
import json

import vintage_queue_anchor_evidence_experiment as parent
import vintage_queue_byproduct_evidence as run

ROOT, files, record = parent.ROOT, parent.files, parent.record
NAME = "vintage_queue_byproduct_evidence"
PROTOCOL = parent.PROTOCOL.with_name(f"{NAME}_protocol.json")
SUMMARY = parent.SUMMARY.with_name(f"{NAME}_summary.json")
TRACE = parent.TRACE.with_name(f"{NAME}_traces.json.gz")
SEAL = parent.SEAL.with_name(f"{NAME}_sha256.json")


def panel_replay(panel, cfg):
    name, layout, receiver, market, slots, groups, _ = panel
    prior = parent.parent.parent.old.prior.prior
    fees = prior.methods.tariffs_for(cfg)
    tariffs = tuple(fees.values())
    traces, stats = {}, {}
    for i, case in enumerate(market):
        if not prior.methods.prior.forecast(case, tariffs)[0]:
            continue
        pair = prior.new_pair(receiver, slots[i], groups)
        batch = receiver.batches[i]
        exact = prior.methods.prior.make_reader(batch)
        scope = (name, layout, case.day, case.authority)
        phase = int(files.sha(repr(scope).encode())[-1], 16)
        stable = {}
        compiler = parent.anchor.Compiler(pair, cfg["receipt_ticks"], cfg["verification_ticks"],
                                          {"parity": cfg["relation_ticks"]}, ("parity",))
        planner = run.joint.Planner(pair, cfg["shadow_ticks"] / cfg["clock"], cfg["binding_price"],
                                    cfg["budget"], "menu", 1, cfg["seed"] + i)
        gains = parent.parent.parent.old.run_costs(pair, exact, tariffs)
        try:
            for condition in cfg["conditions"]:
                tools = parent.tools_for(batch, scope, parent.placement(pair.slots, condition, phase))
                for policy in cfg["policies"]:
                    visibility = {"none": "none", "exported": "exported"}.get(policy, "internal")
                    price = {"pay_all": 1, "pay_if_useful": 1, "pay_high": 3}.get(policy, 0)
                    for j, (tariff_name, tariff) in enumerate(fees.items()):
                        provider = run.Source(scope, tools, visibility, 2 if policy == "delayed" else 0)
                        outcome = run.execute(planner, compiler, planner.new(tariffs), exact,
                                              lambda q: tariff.fee(q.delay), provider, cfg["budget"],
                                              cfg["shadow_ticks"], cfg["clock"], price,
                                              selective=policy in ("pay_if_useful", "pay_high"),
                                              promote=policy == "promote")
                        row = parent.summarize(pair, exact, outcome, gains[j], stable)
                        if any(row[k] for k in ("wrong_signature", "bad_interval", "rejected")):
                            raise ValueError(f"Byproduct authorization failed at {scope}/{condition}/{policy}: {row}")
                        steps = outcome["steps"]
                        claimed = [x for x in steps if x["kind"] == "byproduct"]
                        row.update(offers=sum(x["kind"] == "offer" for x in steps), claim=len(claimed),
                                   extra_paid=sum(x["charge"] for x in claimed),
                                   anchors=sum(x["added"] for x in claimed),
                                   promoted=sum(x.get("promoted", False) for x in steps))
                        key = f"{name}/{layout}/{condition}/{tariff_name}"
                        stats.setdefault(key, {}).setdefault(policy, Counter()).update(rows=1, **row)
                        row.update(day=case.day, case=case.authority, steps=steps)
                        traces.setdefault(key, {}).setdefault(policy, []).append(row)
        finally:
            compiler.close()
            pair.close()
    return stats, traces


def replay(cfg):
    if parent.hashes() != files.load(parent.SEAL):
        raise ValueError("Previous anchor evidence changed")
    data = parent.parent.parent.old.prior
    assets = files.load(data.MANIFEST)
    profiles, traces, conditions = {}, {}, {}
    for panel in data.prior.methods.prior.prior.panel_data(cfg, assets):
        rows, trail = panel_replay(panel, cfg)
        profiles.update(rows)
        traces.update(trail)
        print(f"replay {panel[0]}/{panel[1]}", flush=True)
    for key, methods in profiles.items():
        condition = key.split("/")[2]
        for method, row in methods.items():
            conditions.setdefault(condition, {}).setdefault(method, Counter()).update(row)
    return dict(profiles=profiles, conditions=conditions), traces


def hashes():
    paths = (PROTOCOL, parent.SEAL, ROOT / f"{NAME}.py", ROOT / f"{NAME}_experiment.py", SUMMARY, TRACE)
    return {str(path.relative_to(ROOT)): files.sha(path.read_bytes()) for path in paths}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    if not args.record and hashes() != files.load(SEAL):
        raise ValueError("Registered byproduct evidence changed")
    summary, trace = json.loads(json.dumps(replay(files.load(PROTOCOL))))
    if args.record:
        record(SUMMARY, summary)
        record(TRACE, trace)
        record(SEAL, hashes())
    elif (summary, trace) != (files.load(SUMMARY), files.load(TRACE)):
        raise ValueError("Byproduct evidence replay differs from registration")
    print(f"Verified {sum(row['internal']['rows'] for row in summary['conditions'].values())} matched byproduct conditions")
