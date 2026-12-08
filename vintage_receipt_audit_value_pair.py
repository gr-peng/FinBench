"""Paired continuation after one audit, with and without incidental evidence."""

import argparse
from collections import Counter

import vintage_receipt_audit_value as sim
import vintage_receipt_audit_value_experiment as experiment


OUT = experiment.SUMMARY.with_name("vintage_receipt_audit_value_pairs.json")
ARMS = ("decision_value", "long_horizon", "deepseek_repaired", "free_decision_value")


def settle(controller, task, world, probability, *, learn):
    _, policy = controller.choose(task, probability)
    planner = controller.planners(task)[0][policy]
    result = sim.evidence.execute(planner, world, task.cap, planner.exact)
    if learn:
        state = [sim.evidence.UNKNOWN] * len(task.cached)
        for seen in result["history"]:
            state[seen["i"]] = seen["observed"]
        likelihood = [sim.state_likelihood(sim.evidence.likelihoods(task.cached, task.risk, event), state)
                      for event in controller.events]
        probability = sim.posterior(probability, *likelihood)
    return result, policy, probability


def continuation(controller, tasks, before, after, retention, learn):
    total = Counter()
    gaps = []
    for task, world in tasks:
        before = sim.forecast(before, controller.stationary, retention, 1)
        after = sim.forecast(after, controller.stationary, retention, 1)
        gaps.append(abs(after - before))
        a, control, before = settle(controller, task, world, before, learn=learn)
        b, updated, after = settle(controller, task, world, after, learn=learn)
        total["policy_changes"] += control != updated
        total["gross_saved"] += a["objective"] - b["objective"]
        total["extra_verified"] += b["verified"] - a["verified"]
    return dict(total, prior_gaps=gaps)


def replay():
    files = experiment.files
    root = experiment.ROOT
    seal = files.load(experiment.SEAL)
    for name, checksum in seal.items():
        if files.sha((root / name).read_bytes()) != checksum:
            raise ValueError(f"Cannot fork an unverified audit experiment artifact {name}")
    cfg = files.load(experiment.PROTOCOL)
    fit = files.load(experiment.FIT)
    base = files.load(experiment.previous.parent.PROTOCOL)
    assets = files.load(experiment.MANIFEST)["assets"]
    vintages = files.load(experiment.previous.parent.parent.prior.prior.PROTOCOL)["receiver_vintages"]
    books = experiment.archive.editions(assets, vintages)
    traces = files.load(experiment.TRACE)
    controller = sim.Controller(base["fees"], base["common_events"], tuple(cfg["palette"]), cfg["stationary_stress"])
    rules = experiment.references(cfg)
    rules.update({name: experiment.parse(p, cfg) for name, p in fit["programs"].items()})
    matrices = {}
    for profile in cfg["profiles"]:
        tasks = tuple(x for b in experiment.archive_jobs(cfg, base, books, len(vintages), profile) for x in b)
        matrices[profile] = {}
        for arm in ARMS:
            rule = rules[arm]
            rows = tuple(r for block in traces[profile][arm] for r in block)
            records = []
            for i, ((task, _), row) in enumerate(zip(tasks, rows, strict=True)):
                if tuple(row["task"]["cached"]) != task.cached or row["task"]["cap"] != task.cap:
                    raise ValueError("The fork is attached to the wrong task")
                offer = row["purchase"]
                next_tasks = tasks[i + 1:i + 1 + rule.horizon]
                if offer is None or len(next_tasks) != rule.horizon:
                    continue
                args = controller, next_tasks, row["after_task"], row["after_audit"], rule.retention
                updates = continuation(*args, learn=True)
                frozen = continuation(*args, learn=False)
                records.append(dict(position=i, tool=offer["action"][1], audit_fee=row["result"]["audit_fees"],
                                    predicted_gross=offer["value"], incidental_updates=updates, no_updates=frozen))
            totals = {}
            for name in ("incidental_updates", "no_updates"):
                fee = sum(r["audit_fee"] for r in records)
                saved = sum(r[name]["gross_saved"] for r in records)
                totals[name] = dict(gross_saved=saved, fees=fee, net_saved=saved - fee,
                                    policy_changes=sum(r[name]["policy_changes"] for r in records),
                                    extra_verified=sum(r[name]["extra_verified"] for r in records),
                                    more_than_price=sum(r[name]["gross_saved"] > r["audit_fee"] for r in records))
            matrices[profile][arm] = dict(cases=len(records), horizon=rule.horizon, totals=totals, rows=records)
    rel = str(experiment.SEAL.relative_to(root))
    return dict(source={rel: files.sha(experiment.SEAL.read_bytes())}, profiles=matrices)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    flags = parser.parse_args()
    result = replay()
    if flags.record:
        experiment.record(OUT, result)
    elif result != experiment.files.load(OUT):
        raise ValueError("The audit fork did not reproduce")
    count = sum(row["cases"] for table in result["profiles"].values() for row in table.values())
    print(f"Verified {count} paired audit continuations")
