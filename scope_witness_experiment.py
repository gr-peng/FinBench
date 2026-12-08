"""Test direct witness selection across the three receipt adapters."""

import json
from collections import Counter
from itertools import product

import gdp_vintage as gdp
import scope_transfer_experiment as experiment
import scope_transfer_tape as tape
from benchmark import stable
from gdp_scope_experiment import FIELDS as GDP_FIELDS
from native_route_bench import OUT as RESULTS

OUT = RESULTS / "scope_witness.json"
POLICIES = ("direct", "isolated_audit", "audit_then_direct")
BASELINES = ("local", "deployment_weighted", "audit_transfer")
BUDGETS = (0, 1, 2, 3, 4, 5, 6, 8)


def pick(gate, prior, candidates, pending, demand, action):
    best, score = None, None
    for change in pending:
        accept, reject = gate.branches(candidates, change)
        if not accept or not reject:
            continue
        source_accepts = sum(gate.accepts(rule, change) for rule in prior)
        if action == "isolate":
            if not source_accepts:
                continue
            rank = (-change.bit_count(), demand[change], len(reject))
        else:
            rank = (
                source_accepts if action == "transfer" else 0,
                demand[change],
                len(accept),
            )
        if score is None or rank > score:
            best, score = change, rank
    return best


def run_trial(lane, policy, budget, rotation, *, demand=None):
    gate, prior, queue, menus = lane
    if demand is None:
        demand = Counter(change for change, _ in queue)
    pending = sorted(menus, key=lambda change: stable(str(rotation), str(change)))
    rules = gate.rules
    observations = []
    probes = []
    for turn in range(budget):
        selected = None
        if turn == 0 and policy != "direct":
            selected = pick(gate, prior, rules, pending, demand, "isolate")
        if selected is None and policy != "isolated_audit":
            action = "transfer" if policy == "audit_then_direct" else "direct"
            selected = pick(gate, prior, rules, pending, demand, action)
        if selected is None:
            selected = gate.next_query(rules, pending, demand)
        if selected is None:
            break
        pending.remove(selected)
        rows = menus[selected]
        observed = rows[rotation % len(rows)]["valid"]
        observations.append((selected, observed))
        rules = gate.fit(observations)
        probes.append(
            {
                "changed": gate.names(selected),
                "valid": observed,
                "selection_weight": demand[selected],
            }
        )
    return {
        "policy": policy,
        "budget": budget,
        "rotation": rotation,
        "validation_reads": len(observations),
        "probes": probes,
        "compiled": experiment.quality(
            queue, gate, gate.compile_observations(observations)
        ),
    }


def stress(lane):
    gate, prior, queue, menus = lane
    multiplexed = {
        mask: cases
        for mask, cases in menus.items()
        if mask.bit_count() != 1 or not any(gate.accepts(rule, mask) for rule in prior)
    }
    settings = (
        (
            "calibration_frequency",
            lane,
            Counter({mask: len(cases) for mask, cases in menus.items()}),
        ),
        ("uniform_frequency", lane, Counter({mask: 1 for mask in menus})),
        ("no_isolated_source_accepted_probe", (gate, prior, queue, multiplexed), None),
    )
    return {
        name: [
            run_trial(test_lane, "audit_then_direct", budget, rotation, demand=demand)
            for budget, rotation in product(BUDGETS, range(4))
        ]
        for name, test_lane, demand in settings
    }


def run():
    old = json.loads(tape.OUT.read_text())["rows"]
    new = json.loads(gdp.OUT.read_text())["rows"]
    tracks, controls, baselines = {}, {}, {}
    for tool in ("market", "filing", gdp.TOOL):
        if tool == gdp.TOOL:
            lane = experiment.build_lanes(
                [*old, *new], tool, "typed", fields=GDP_FIELDS
            )
        else:
            lane = experiment.build_lanes(old, tool, "typed")
        tracks[tool] = [
            run_trial(lane, policy, budget, rotation)
            for policy, budget, rotation in product(POLICIES, BUDGETS, range(4))
        ]
        controls[tool] = stress(lane)
        baselines[tool] = [
            experiment.run_trial(*lane, policy, budget, rotation)
            for policy, budget, rotation in product(BASELINES, BUDGETS, range(4))
        ]
    result = {"tracks": tracks, "stress": controls, "baselines": baselines}
    OUT.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print("Direct-witness ablations across", len(tracks), "adapters", flush=True)
    return result


if __name__ == "__main__":
    run()
