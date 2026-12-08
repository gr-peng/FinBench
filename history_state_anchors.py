"""Recover absolute binary history states from change decisions and one independent observation."""

from collections import defaultdict, deque

import notice_compiler_repair as repair
import notice_history_readback as direct
import notice_scope_evolution as evo
import notice_scope_memory as mem

OUT = mem.RESULTS / "history_state_anchors.json"


def reconstruct(nodes, edges, anchors):
    graph = {n: [] for n in nodes}
    for a, b, changed in edges:
        if changed is not None:
            graph[a].append((b, changed))
            graph[b].append((a, changed))
    states, components = {}, []
    for root in graph:
        if root in states:
            continue
        parity, stack, conflict = {root: False}, deque([root]), False
        while stack:
            here = stack.popleft()
            for other, changed in graph[here]:
                expect = parity[here] ^ changed
                if other not in parity:
                    parity[other] = expect
                    stack.append(other)
                elif parity[other] != expect:
                    conflict = True
        roots = {anchors[n] ^ p for n, p in parity.items() if anchors.get(n) is not None}
        resolved = not conflict and len(roots) == 1
        origin = next(iter(roots)) if resolved else False
        states.update({n: origin ^ p if resolved else None for n, p in parity.items()})
        components.append({"nodes": sorted(parity), "cycle_conflict": conflict,
                           "anchored": bool(roots), "resolved": resolved})
    return states, components


def history_studies():
    dataset = evo.read(mem.ROOT / "history.json")["chains"]
    original = evo.read(mem.LEDGER)
    direct_arms = evo.read(direct.OUT)["arms"]
    references, initial = {}, {}
    for chain, v in dataset.items():
        for t, labels in v["targets"].items():
            key = (chain, t)
            references[key] = [b == "1" for b in labels]
            initial[key] = mem.membership(False, original[v["events"][0]], t, "event_updates")
    profiles = {}
    for name, arm in direct_arms.items():
        profiles[name] = [((r["chain"], r["target"]), r["earlier_version"], 2, r) for r in arm["cases"]]
    expense = [original[a] for a in sorted({v["events"][0] for v in dataset.values()})]
    return references, initial, profiles, expense


def repair_studies():
    dataset = {a: r for a, r in evo.read(repair.ROOT / "audit.json").items() if r["targets"]}
    results = evo.read(repair.OUT)
    original = results["edits"]["original"]
    references, initial = {}, {}
    for a, r in dataset.items():
        for t, labels in r["targets"].items():
            references[a, t] = [b == "1" for b in labels]
            initial[a, t] = mem.membership(False, original[r["parent"]], t, "event_updates")
    profiles = {name: [((r["amendment"], r["target"]), 0, 1, r) for r in arm["cases"]]
                for name, arm in results["arms"].items()}
    expense = [original[a] for a in sorted({r["parent"] for r in dataset.values()})]
    return references, initial, profiles, expense


def evaluate(truth, anchors, rows):
    grouped = defaultdict(list)
    for key, start, end, r in rows:
        grouped[key].append((start, end, r))
    if set(grouped) != set(truth):
        raise ValueError("Mismatched graph population")
    summary = {"edges": len(rows), "groups": len(truth), "raw_both_correct": 0, "raw_action_correct": 0,
               "groups_all_actions_correct": 0, "globally_flipped_groups": 0}
    for name in ("stored", "gold"):
        summary[name + "_both_correct"] = summary[name + "_defer"] = 0
    for key, group in grouped.items():
        target = truth[key]
        edges = [(u, v, {"keep": False, "refresh": True, "defer": None}[r["action"]]) for u, v, r in group]
        correct = [flip is not None and flip == (target[u] ^ target[v]) for u, v, flip in edges]
        joint = [r["old"] == target[u] and r["current"] == target[v] for u, v, r in group]
        summary["raw_action_correct"] += sum(correct)
        summary["raw_both_correct"] += sum(joint)
        summary["groups_all_actions_correct"] += all(correct)
        if all(correct) and all((r["old"], r["current"]) == (not target[u], not target[v]) for u, v, r in group):
            summary["globally_flipped_groups"] += 1
        for name, initial in (("stored", anchors[key]), ("gold", target[0])):
            predicted, _ = reconstruct(range(len(target)), edges, {0: initial})
            summary[name + "_both_correct"] += sum(predicted[u] == target[u] and predicted[v] == target[v]
                                                   for u, v, r in group)
            summary[name + "_defer"] += sum(None in (predicted[u], predicted[v]) for u, v, r in group)
    return summary


def run():
    result = {}
    for name, source in (("three_notices", history_studies), ("prospective_pairs_reanalysis", repair_studies)):
        truth, anchors, profiles, cost = source()
        result[name] = {"source_anchors_correct": sum(v == truth[k][0] for k, v in anchors.items()),
                        "source_anchors": len(anchors), "earlier_notice_calls": len(cost),
                        "earlier_notice_tokens": sum(r["prompt_tokens"] + r["completion_tokens"] for r in cost),
                        "arms": {p: evaluate(truth, anchors, rows) for p, rows in profiles.items()}}
    evo.save(OUT, result)
    print({k: (v["source_anchors_correct"], v["source_anchors"]) for k, v in result.items()})
    return result


if __name__ == "__main__":
    run()
