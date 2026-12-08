"""Calibrate the scope of witness-verified notice programs against the existing policy."""

import argparse
from collections import Counter
from itertools import product
import json

import vintage_fork_notice_enforcement as proof

first, policy, files = proof.first, proof.policy, proof.files
OUT = proof.OUT.with_name("vintage_fork_notice_routing.json.gz")
SUMMARY = proof.SUMMARY.with_name("vintage_fork_notice_routing_summary.json")
SEAL = proof.SEAL.with_name("vintage_fork_notice_routing_sha256.json")


def incremental(case, fallback, notice, fee):
    return policy.paid_cost(notice, case, fee) - policy.paid_cost(fallback, case, fee)


def fit_router(teacher, base, called, fee, depth):
    rows = [first.study.learner.Row(source, case["fields"], incremental(case, base, called, fee))
            for source, case in teacher]
    return first.study.learner.fit(rows, list(first.prior.DEFINITIONS), depth, False)


def projected(route, base, queried):
    """Replace terminal routing actions with the corresponding reusable acquisition program."""
    if isinstance(route, int):
        return queried if route else base
    return {**route, "le": projected(route["le"], base, queried), "gt": projected(route["gt"], base, queried)}


def exact_bounds(rows, fallback, queried, fee):
    by_prefix = {}
    for row in rows:
        state = tuple(row.public[k] for k in first.prior.DEFINITIONS)
        case = {"fields": row.public, "tape": row.key.split("/", 1)[0], "delta": row.exact}
        by_prefix.setdefault(state, []).append(incremental(case, fallback, queried, fee))
    limits = {}
    for tolerance in (0, fee, 2 * fee, 4 * fee, 8 * fee, 16 * fee):
        accepted = [d for d in by_prefix.values() if max(d) <= tolerance and sum(d) < 0]
        limits[str(tolerance)] = {"gain": -sum(map(sum, accepted)), "queried_cases": sum(map(len, accepted))}
    return {"perfect_route_gain": -sum(min(0, sum(d)) for d in by_prefix.values()),
            "perfect_harm_free_gain": limits["0"]["gain"], "route_limit_by_allowed_loss": limits}


def evaluate():
    cfg = files.load(first.PROTOCOL)
    frozen = files.load(proof.FIT)
    verified = {f"{tag}/{kind}": frozen["groups"][f"{tag}/witnessed"]["trees"][kind]
                for tag, status in frozen["tests"].items() for kind, valid in status["passed"].items()
                if kind != "direct" and valid}
    base = files.load(first.study.pilot.FIT)["models"]["late"]["tree"]
    tapes, review_fee = first.prior.teaching_cases()
    fee = cfg["receipt_fee"]
    held = files.load(first.OUT)["cases"]
    pools = {
        contract: [first.scopes.Tape(key, row["live"], (), row["delta"]) for key, row in items.items()]
        for contract, items in held.items()
    }
    results, routes = {}, {}
    for name, candidate in verified.items():
        seed = int(name.split("/", 1)[0])
        sampled = first.sample(tapes, cfg["examples_per_source"], seed)
        data, _, bills = first.make_packet(tapes, sampled, fee, base)
        teacher = [(first.source_key(tapes[i]), case) for i, case in zip((i for block in sampled for i in block), data, strict=True)]
        for structure, pricing, depth in (("metered_stump", fee, 1), ("free_training_stump", 0, 1), ("metered_depth2", fee, 2)):
            routes[f"{name}/{structure}"] = fit_router(teacher, base, candidate, pricing, depth)
        training = sum(bills.values()) * review_fee
        for contract, cohort in pools.items():
            zero, base_traces = first.run_policy(base, cohort, fee)
            comparison = {}
            for label in ("original", "metered_stump", "free_training_stump", "metered_depth2"):
                implemented = candidate if label == "original" else projected(routes[f"{name}/{label}"], base, candidate)
                stats, traces = first.run_policy(implemented, cohort, fee)
                worse = sum(traces[k]["net_cost"] > base_traces[k]["net_cost"] for k in traces)
                better = sum(traces[k]["net_cost"] < base_traces[k]["net_cost"] for k in traces)
                savings = stats["savings"] - zero["savings"]
                comparison[label] = {**stats, "increment_over_old": savings, "helped_vs_old": better,
                                     "harmed_vs_old": worse, "new_net_if_one_deployment_pays": savings / len(policy.TAPES) - training}
            results[f"{name}/{contract}"] = {"baseline_savings": zero["savings"], "training_fee": training,
                                             "oracle": exact_bounds(cohort, base, candidate, fee), "deployments": comparison}
    total = Counter()
    for group, label in product(results, ("original", "metered_stump", "free_training_stump", "metered_depth2")):
        result = results[group]["deployments"][label]
        total[f"{label}/query_count"] += result["query_count"]
        total[f"{label}/increment_over_old"] += result["increment_over_old"]
    return dict(groups=results, routes=routes, descriptive_totals=dict(total))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    result = evaluate()
    files.save(OUT, result)
    files.save(SUMMARY, result)
    root = first.prior.ROOT
    paths = (OUT, SUMMARY, proof.SEAL, root / "vintage_fork_notice_routing.py")
    checks = {str(p.relative_to(root)): files.sha(p.read_bytes()) for p in paths}
    if args.record:
        first.study.valuation.interventions.scope.recorded(SEAL, checks)
    elif checks != files.load(SEAL):
        raise ValueError("Notice routing did not reproduce")
    print(json.dumps(result["descriptive_totals"], sort_keys=True), flush=True)
