"""Persist adapter configs across controlled change and recovery episodes."""

import argparse
import collections
import concurrent.futures
import json
import random
from dataclasses import replace

from benchmark import stable
from scope_bench import ADAPTERS, OUT, ScopeCase, build, candidate_menu, save_jsonl
from scope_experiment import FLASH_MODES, FlashBank, evaluate, suggest, viable
from scope_state import State, apply, propose


STREAM_METHODS = (
    "frozen",
    "incident_only",
    "global",
    "single_only",
    "information_gain",
    "certified_memory",
    "revalidated_memory",
    "periodic_memory",
    "confirm_one_memory",
    "flash_blind",
    "flash_active",
    "flash_compact",
    "flash_guarded",
    "oracle",
)
REGIMES = (
    "local",
    "shared",
    "mixed",
    "stable_scope",
    "scope_moves",
    "scope_moves_random",
    "scope_grows",
)


def inputs():
    by_source = collections.defaultdict(list)
    for family in build("shift", 8):
        by_source[family.dataset].append(family)
    for source, families in sorted(by_source.items()):
        ordered = sorted(families, key=lambda f: f.incident["entries"][1]["at"])
        yield source, ordered


def drift_schedule(seed, length, regime):
    rng = random.Random(seed)
    anchor, sibling, other = rng.sample(tuple(range(3)), 3) if regime in REGIMES[3:] else (0, 0, 0)
    change_round = rng.choice((2, 4, 6)) if regime == "scope_moves_random" else 4
    output = []
    for i in range(length):
        order = rng.sample(tuple(range(3)), 3)
        if regime in REGIMES[3:]:
            peer = other if regime.startswith("scope_moves") and i >= change_round else sibling
            group = (
                (anchor, sibling, other)
                if regime == "scope_grows" and i >= change_round
                else (anchor, peer)
            )
            output.append((group if i in (0, 2, 4, 6) else (), anchor))
            continue
        amount = {
            "local": (1, 0, 1, 0, 1, 0, 1, 0),
            "shared": (2, 0, 3, 0, 2, 0, 3, 0),
            "mixed": (1, 2, 0, 3, 1, 0, 2, 0),
        }[regime][i]
        output.append((tuple(order[:amount]), order[0]))
    return output


def realized(family, names, installed, truth, monitor, salt):
    order = (monitor, *(index for index in range(3) if index != monitor))
    labels = {a: names[j] for a, j in zip(ADAPTERS, order, strict=True)}
    rel_installed = {a: installed[j] for a, j in zip(ADAPTERS, order, strict=True)}
    observed = frozenset(
        a for a, j in zip(ADAPTERS, order, strict=True) if installed[j] != truth[j]
    )
    context = replace(
        family,
        id=stable(family.id, salt)[:20],
        labels=labels,
        installed_slots=rel_installed,
        candidates=candidate_menu(labels, family.probe_order, salt),
    )
    return ScopeCase(context, observed), observed


def recall(case, memory, budget, revalidate, accept_single_confirmation=False):
    public = case.family.public()
    anchor = public["alert"]["adapter"]
    evidence, intervention = [], []
    prior = memory.get(anchor)
    if prior is not None and not (revalidate and budget):
        return sorted({anchor, *prior}), evidence, intervention
    if prior is not None:
        sibling_probes = [
            c
            for c in public["candidates"]
            if len(c["adapters"]) == 1
            and len(set(c["clock_eligible_release_counts"])) == 2
            and c["adapters"][0] in prior
        ]
        if sibling_probes:
            observed = case.replay(sibling_probes[0]["id"])
            evidence.append(observed)
            budget -= 1
            if observed["mismatches"] == 1 and (accept_single_confirmation or budget == 0):
                return sorted({anchor, *prior}), evidence, intervention
            if not observed["mismatches"]:
                intervention.append({"invalidated_memory": sorted(prior)})
                memory.pop(anchor)
    for remaining in range(budget, -1, -1):
        action = suggest(public, evidence, "information_gain", remaining, "stream-memory")
        if "repair" in action:
            states = viable(public, evidence)
            if len(states) == 1:
                memory[anchor] = states[0]
            return action["repair"], evidence, intervention
        evidence.append(case.replay(action["probe"]))


def execute_stream(families, regime, seed, method, budget, bank):
    installed = [0, 1, 0]
    truth = installed.copy()
    names = [f"stream-{stable(str(seed),str(j),regime)[:4]}" for j in range(3)]
    state = State(dict(zip(names, installed, strict=True)))
    schedule = drift_schedule(seed, len(families), regime)
    remaining = budget
    log, memory, certified_at = [], {}, {}
    for i, (family, (changes, monitor)) in enumerate(zip(families, schedule, strict=True)):
        for j in changes:
            truth[j] ^= 1
        before = installed.copy()
        salt = stable(regime, str(seed), str(i), family.id)
        case, observed = realized(family, names, installed, truth, monitor, salt)
        alert = "A" in observed
        replay_log, interventions, updates = [], [], []
        patch_data = None
        if alert and method != "frozen":
            # The global stream budget is shared by all alert-triggered decisions.
            if method in {
                "certified_memory",
                "revalidated_memory",
                "periodic_memory",
                "confirm_one_memory",
            }:
                anchor = case.family.labels["A"]
                recheck = method in {"revalidated_memory", "confirm_one_memory"} or (
                    method == "periodic_memory" and i - certified_at.get(anchor, i) >= 4
                )
                updates, replay_log, interventions = recall(
                    case, memory, min(2, remaining), recheck, method == "confirm_one_memory"
                )
                if replay_log and len(viable(case.family.public(), replay_log)) == 1:
                    certified_at[anchor] = i
            else:
                patch = evaluate(case, method, min(2, remaining), bank)
                updates = patch["artifact"]["clock_repairs"]
                replay_log = patch["probes"]
                interventions = patch.get("verification_interventions", [])
            remaining -= len(replay_log)
            proposed = propose(state, updates, salt)
            state = apply(state, proposed)
            installed = [state.slots[name] for name in names]
            patch_data = {
                "transaction": proposed.transaction,
                "before_revision": proposed.revision,
                "assignments": proposed.assignments,
                "digest": proposed.digest,
            }
        stats = case.score({"clock_repairs": updates})
        assert stats["baseline_errors"] == 2 * sum(a != b for a, b in zip(before, truth))
        assert stats["queries"] - stats["correct"] == 2 * sum(
            a != b for a, b in zip(installed, truth)
        )
        log.append(
            {
                "source": family.dataset,
                "regime": regime,
                "seed": seed,
                "method": method,
                "budget": budget,
                "round": i,
                "incident_record": family.incident["id"],
                "monitor": names[monitor],
                "alert": alert,
                "drift_count": len(changes),
                "slots_before": dict(zip(names, before)),
                "slots_after": dict(zip(names, installed)),
                "expected_slots": dict(zip(names, truth)),
                "returned_replays": replay_log,
                "committed": updates,
                "patch": patch_data,
                "revision_after": state.revision,
                "verification_interventions": interventions,
                "remaining": remaining,
                **stats,
            }
        )
    return log


def run(methods, budgets, seeds, live, regimes=REGIMES, workers=1):
    if any(b < 0 for b in budgets) or seeds < 1:
        raise ValueError("Budget and seed count must be nonnegative, with at least one seed")
    bank = None
    if any(m in FLASH_MODES for m in methods):
        from campus_api import FLASH, Campus

        bank = FlashBank(Campus(FLASH) if live else None)
    result = {}
    panels = list(inputs())
    for method in methods:
        for budget in budgets:
            jobs = [
                (families, regime, seed, method, budget, bank)
                for regime in regimes
                for _, families in panels
                for seed in range(seeds)
            ]
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                groups = pool.map(lambda job: execute_stream(*job), jobs)
                rows = [record for group in groups for record in group]
            key = f"{method}-budget{budget}-seeds{seeds}"
            path = OUT / f"stream-{key}.jsonl"
            save_jsonl(path, rows)
            result[key] = {}
            for regime in regimes:
                sample = [r for r in rows if r["regime"] == regime]
                result[key][regime] = {
                    "rounds": len(sample),
                    "alerts": sum(r["alert"] for r in sample),
                    "quiet_errors": sum(
                        r["queries"] - r["correct"] for r in sample if not r["alert"]
                    ),
                    "end_exact": sum(r["exact"] for r in sample if r["round"] == 7),
                    "probes": sum(len(r["returned_replays"]) for r in sample),
                    **{
                        field: sum(r[field] for r in sample)
                        for field in ("queries", "correct", "exact", "repaired", "regressed")
                    },
                }
            print(key, result[key], flush=True)
    existing = OUT / "stream_summary.json"
    prior = json.loads(existing.read_text()) if existing.exists() else {}
    prior.update(result)
    existing.write_text(json.dumps(prior, sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--methods",
        nargs="+",
        choices=STREAM_METHODS,
        default=[
            "frozen",
            "incident_only",
            "global",
            "single_only",
            "information_gain",
            "certified_memory",
            "revalidated_memory",
            "periodic_memory",
            "confirm_one_memory",
            "oracle",
        ],
    )
    p.add_argument("--budgets", nargs="+", type=int, default=[0, 2, 4, 8])
    p.add_argument("--seeds", type=int, default=12)
    p.add_argument("--live", action="store_true")
    p.add_argument("--regimes", nargs="+", choices=REGIMES, default=REGIMES)
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    run(args.methods, args.budgets, args.seeds, args.live, args.regimes, args.workers)
