"""Matched tool transport, fixed financial ground truth, priced authentication."""

import argparse
from collections import Counter
from dataclasses import replace
import json

import vintage_queue_codec_learning as codec
import vintage_queue_drift_probe_experiment as parent
import vintage_queue_route_evidence as route

ROOT, files, record = parent.ROOT, parent.files, parent.record
NAME = "vintage_queue_route_evidence"
PROTOCOL = parent.PROTOCOL.with_name(f"{NAME}_protocol.json")
SUMMARY = parent.SUMMARY.with_name(f"{NAME}_summary.json")
TRACE = parent.TRACE.with_name(f"{NAME}_traces.json.gz")
SEAL = parent.SEAL.with_name(f"{NAME}_sha256.json")
BACKENDS = (0, 1)


def locations(slots, condition, phase):
    return tuple(tuple((phase + (job if condition != "single" else 0)
                        + (field if condition == "striped" else 0)) % 2
                       for field in range(len(slot.task.cached)))
                 for job, slot in enumerate(slots))


def tools_for(batch, scope, locations, pooled=False):
    def raw(job, query):
        value = batch.worlds[job][query.field]
        if locations[job][query.field]:
            value = codec.flip(value)
        return route.recon.Reply(scope, job, query, route.recon.observation(value, query.tool))

    def identity(reply):
        site = codec.Site(reply.job, reply.query.field)
        return route.Tag(scope, site, reply.value, locations[site.job][site.field])

    def audit(reply, backend):
        site = codec.Site(reply.job, reply.query.field)
        if backend is not None and not pooled:
            backend = locations[site.job][site.field]
        return route.Audit(codec.Audit(scope, site, reply.value, batch.worlds[site.job][site.field]), backend)

    return route.BoundTools(scope, raw, identity, audit)


def tool_policy(pair, cfg, policy, layout):
    mode = {"pooled": "early", "late_free": "late", "always_tag": "late",
            "manifest": "early"}.get(policy, policy)
    early = layout
    if policy == "pooled":
        early = tuple(tuple(0 for _ in fields) for fields in layout)
    return route.Compiler(pair, cfg["receipt_ticks"], cfg["verification_ticks"],
                          int(policy in ("priced", "always_tag")), BACKENDS, mode, early)


def score(pair, native, outcome, gain, exposed):
    row = parent.old.grade(pair, native, outcome, gain, exposed)
    rows = outcome["steps"]
    for name in ("receipt", "verify", "route", "manifest", "reconstructed", "full"):
        row[name] = sum(r["kind"] == name for r in rows)
    row["route_paid"] = sum(r["charge"] for r in rows if r["kind"] in ("route", "manifest"))
    row["verify_paid"] = sum(r["charge"] for r in rows if r["kind"] == "verify")
    row["rejected"] = sum("rejected" in r for r in rows)
    row["accepted"] = int(outcome["accept"])
    if abs(sum(r["charge"] for r in rows) - outcome["paid"]) > 1e-9:
        raise ValueError("Route evidence invoice disagrees with paid observations")
    return row


def panel_replay(panel, cfg):
    name, layout, receiver, market, slots, groups, _ = panel
    prior = parent.old.prior.prior
    tariffs = prior.methods.tariffs_for(cfg)
    fees = tuple(tariffs.values())
    total, traces = {}, {}
    for index, case in enumerate(market):
        if not prior.methods.prior.forecast(case, fees)[0]:
            continue
        pair = prior.new_pair(receiver, slots[index], groups)
        batch = receiver.batches[index]
        native = prior.methods.prior.make_reader(batch)
        scope = (name, layout, case.day, case.authority)
        phase = int(files.sha(repr(scope).encode())[-1], 16) % 2
        known = {}
        try:
            plan = route.joint.Planner(pair, cfg["shadow_ticks"] / cfg["clock"], cfg["binding_price"],
                                       cfg["budget"], "menu", 1, cfg["seed"] + index)
            gains = parent.old.run_costs(pair, native, fees)
            base = route.recon.Compiler(pair, cfg["receipt_ticks"])
            try:
                full = [parent.old.run_trial(plan, base, plan.new(fees), native,
                                             route.recon.canonical_reader(batch, scope), tariff, scope, cfg,
                                             "full", cfg["seed"] + index) for tariff in fees]
            finally:
                base.close()
            for condition in cfg["conditions"]:
                placement = locations(pair.slots, condition, phase)
                for policy in cfg["policies"]:
                    tools = tools_for(batch, scope, placement, policy == "pooled")
                    compiler = tool_policy(pair, cfg, policy, placement) if policy != "full" else None
                    try:
                        for i, (tariff_name, tariff) in enumerate(tariffs.items()):
                            if compiler is None:
                                outcome = full[i]
                            else:
                                state = plan.new(fees)
                                prepaid = cfg["manifest_ticks"] / cfg["clock"] if policy == "manifest" else 0.
                                state = replace(state, paid=prepaid)
                                outcome = route.execute(plan, compiler, state, native, lambda q: tariff.fee(q.delay),
                                                        tools, cfg["budget"], cfg["shadow_ticks"], cfg["clock"])
                                if prepaid:
                                    outcome["steps"].insert(0, dict(kind="manifest", charge=prepaid))
                            row = score(pair, native, outcome, gains[i], known)
                            if policy != "pooled" and any(row[k] for k in ("wrong_signature", "bad_interval", "rejected")):
                                raise ValueError(f"Verified policy failed at {scope}/{policy}/{condition}: {row}")
                            key = f"{name}/{layout}/{condition}/{tariff_name}"
                            total.setdefault(key, {}).setdefault(policy, Counter()).update(rows=1, **row)
                            row.update(day=case.day, case=case.authority, steps=outcome["steps"])
                            traces.setdefault(key, {}).setdefault(policy, []).append(row)
                    finally:
                        if compiler is not None:
                            compiler.close()
        finally:
            pair.close()
    return {key: {method: dict(vals) for method, vals in rows.items()} for key, rows in total.items()}, traces


def replay(cfg):
    parent_seal = files.load(parent.SEAL)
    if parent_seal != parent.frozen_hashes():
        raise ValueError("The sealed silent-drift study changed")
    assets = files.load(parent.old.prior.MANIFEST)
    profiles, traces = {}, {}
    for panel in parent.old.prior.prior.methods.prior.prior.panel_data(cfg, assets):
        result, log = panel_replay(panel, cfg)
        profiles.update(result)
        traces.update(log)
        print(f"replay {panel[0]}/{panel[1]}", flush=True)
    total = {}
    for key, policies in profiles.items():
        condition = key.split("/")[2]
        for policy, row in policies.items():
            total.setdefault(condition, {}).setdefault(policy, Counter()).update(row)
    return dict(profiles=profiles, conditions={k: {m: dict(v) for m, v in x.items()}
                                              for k, x in total.items()}), traces


def hashes():
    paths = (PROTOCOL, parent.SEAL, ROOT / f"{NAME}.py", ROOT / f"{NAME}_experiment.py", SUMMARY, TRACE)
    return {str(path.relative_to(ROOT)): files.sha(path.read_bytes()) for path in paths}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    if not args.record and hashes() != files.load(SEAL):
        raise ValueError("Registered route evidence changed")
    result, log = json.loads(json.dumps(replay(files.load(PROTOCOL))))
    if args.record:
        record(SUMMARY, result)
        record(TRACE, log)
        record(SEAL, hashes())
    elif (result, log) != (files.load(SUMMARY), files.load(TRACE)):
        raise ValueError("Route evidence results did not reproduce")
    print(f"Verified {sum(row['early']['rows'] for row in result['conditions'].values())} matched route conditions")
