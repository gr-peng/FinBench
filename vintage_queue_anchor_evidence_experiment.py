"""Evaluate receipt-bound predicates on matched financial shadow tasks."""

import argparse
from collections import Counter
import json

import vintage_queue_anchor_evidence as anchor
import vintage_queue_route_evidence_experiment as parent

ROOT, files, record = parent.ROOT, parent.files, parent.record
NAME = "vintage_queue_anchor_evidence"
PROTOCOL = parent.PROTOCOL.with_name(f"{NAME}_protocol.json")
SUMMARY = parent.SUMMARY.with_name(f"{NAME}_summary.json")
TRACE = parent.TRACE.with_name(f"{NAME}_traces.json.gz")
SEAL = parent.SEAL.with_name(f"{NAME}_sha256.json")


def placement(slots, condition, phase):
    count = int(condition[-1])
    return tuple(tuple((job + phase + (field if condition.startswith("striped") else 0)) % count
                       for field in range(len(slot.task.cached))) for job, slot in enumerate(slots))


def tools_for(batch, scope, locations):
    def backend(raw):
        return locations[raw.job][raw.query.field]

    def raw(job, query):
        value = batch.worlds[job][query.field]
        if locations[job][query.field] % 2:
            value = anchor.codec.flip(value)
        return anchor.recon.Reply(scope, job, query, anchor.recon.observation(value, query.tool))

    def identity(reply):
        return anchor.routes.Tag(scope, anchor.codec.Site(reply.job, reply.query.field), reply.value, backend(reply))

    def audit(reply, expected):
        site = anchor.codec.Site(reply.job, reply.query.field)
        canonical = batch.worlds[site.job][site.field]
        return anchor.routes.Audit(anchor.codec.Audit(scope, site, reply.value, canonical),
                                   backend(reply) if expected is not None else None)

    def compare(current, previous, predicate):
        a, b = backend(current), backend(previous)
        test = a == b if predicate == "origin" else a % 2 == b % 2
        return anchor.Relation(current, previous, predicate, test)

    return anchor.Tools(anchor.routes.BoundTools(scope, raw, identity, audit), compare)


def compiler_for(pair, cfg, policy):
    method = policy.split("_")[0]
    methods = (method,) if method in ("origin", "parity") else ()
    parity = {"parity_at_label": cfg["label_ticks"],
              "parity_at_dual": cfg["verification_ticks"]}.get(policy, cfg["relation_ticks"])
    prices = {"origin": cfg["relation_ticks"], "parity": parity}
    return anchor.Compiler(pair, cfg["receipt_ticks"], cfg["verification_ticks"], prices, methods,
                           "worst" if policy.endswith("worst") else "mean")


def summarize(pair, canonical, outcome, gains, checked):
    result = parent.score(pair, canonical, outcome, gains, checked)
    events = outcome["steps"]
    for method in ("origin", "parity"):
        result[method] = sum(row["kind"] == method for row in events)
        result[f"{method}_yes"] = sum(row["kind"] == method and row.get("holds", False) for row in events)
    result["relation_paid"] = sum(row["charge"] for row in events if row["kind"] in ("origin", "parity"))
    return result


def panel_run(panel, cfg):
    name, layout, receiver, market, slots, groups, _ = panel
    chain = parent.parent.old.prior.prior
    tariff_by_name = chain.methods.tariffs_for(cfg)
    tariffs = tuple(tariff_by_name.values())
    table, trace = {}, {}
    for i, case in enumerate(market):
        if not chain.methods.prior.forecast(case, tariffs)[0]:
            continue
        pair = chain.new_pair(receiver, slots[i], groups)
        batch = receiver.batches[i]
        exact = chain.methods.prior.make_reader(batch)
        scope = (name, layout, case.day, case.authority)
        phase = int(files.sha(repr(scope).encode())[-1], 16)
        checked = {}
        planner = anchor.joint.Planner(pair, cfg["shadow_ticks"] / cfg["clock"], cfg["binding_price"],
                                       cfg["budget"], "menu", 1, cfg["seed"] + i)
        gains = parent.parent.old.run_costs(pair, exact, tariffs)
        compilers = {policy: compiler_for(pair, cfg, policy) for policy in cfg["policies"] if policy != "full_label"}
        try:
            for condition in cfg["conditions"]:
                locations = placement(pair.slots, condition, phase)
                tools = tools_for(batch, scope, locations)
                labels = anchor.routes.Compiler(pair, cfg["receipt_ticks"], cfg["verification_ticks"],
                                                 cfg["label_ticks"], range(int(condition[-1])), "late")
                try:
                    for policy in cfg["policies"]:
                        for j, (tariff_name, tariff) in enumerate(tariff_by_name.items()):
                            args = (planner, labels if policy == "full_label" else compilers[policy],
                                    planner.new(tariffs), exact, lambda q: tariff.fee(q.delay),
                                    tools.bound if policy == "full_label" else tools,
                                    cfg["budget"], cfg["shadow_ticks"], cfg["clock"])
                            outcome = (anchor.routes.execute(*args) if policy == "full_label" else
                                       anchor.execute(*args, lookahead=policy == "parity_future"))
                            result = summarize(pair, exact, outcome, gains[j], checked)
                            if any(result[k] for k in ("wrong_signature", "bad_interval", "rejected")):
                                raise ValueError(f"Invalid shadow signature at {scope}/{condition}/{policy}: {result}")
                            key = f"{name}/{layout}/{condition}/{tariff_name}"
                            table.setdefault(key, {}).setdefault(policy, Counter()).update(rows=1, **result)
                            result.update(day=case.day, case=case.authority, steps=outcome["steps"])
                            trace.setdefault(key, {}).setdefault(policy, []).append(result)
                finally:
                    labels.close()
        finally:
            for compiler in compilers.values():
                compiler.close()
            pair.close()
    return {panel: {policy: dict(row) for policy, row in rows.items()} for panel, rows in table.items()}, trace


def replay(cfg):
    if parent.hashes() != files.load(parent.SEAL):
        raise ValueError("Route study differs from the reference manifest")
    assets = files.load(parent.parent.old.prior.MANIFEST)
    profiles, traces, conditions = {}, {}, {}
    for panel in parent.parent.old.prior.prior.methods.prior.prior.panel_data(cfg, assets):
        rows, log = panel_run(panel, cfg)
        profiles.update(rows)
        traces.update(log)
        print(f"replay {panel[0]}/{panel[1]}", flush=True)
    for panel, methods in profiles.items():
        condition = panel.split("/")[2]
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
        raise ValueError("Registered anchor evidence changed")
    report, log = json.loads(json.dumps(replay(files.load(PROTOCOL))))
    if args.record:
        record(SUMMARY, report)
        record(TRACE, log)
        record(SEAL, hashes())
    elif (report, log) != (files.load(SUMMARY), files.load(TRACE)):
        raise ValueError("Anchor evidence results did not reproduce")
    print(f"Verified {sum(row['parity']['rows'] for row in report['conditions'].values())} matched anchor conditions")
