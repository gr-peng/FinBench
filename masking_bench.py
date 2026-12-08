"""Measure repair ambiguity when downstream defects mask an upstream clock defect."""

import argparse
import concurrent.futures
import gzip
import itertools
import json
import math
from collections import Counter

from benchmark import stable
from scope_bench import OUT, adapter_rows, build, official
from scope_experiment import FlashBank
from editors import parse

ADAPTERS = ("B", "C")
POINTS = ("before", "at_revision", "after")
STATES = tuple(itertools.product((0, 1), repeat=2))
WORLDS = tuple(itertools.product(STATES, repeat=len(ADAPTERS)))
ORDINARY = tuple(itertools.product(ADAPTERS, POINTS, ("installed",)))
INTERVENING = (*ORDINARY, *((a, "at_revision", "newest") for a in ADAPTERS))


def run_adapter(record, state, edit, point, force):
    clock_fault, order_fault = state
    clock_edit, order_edit = edit
    rows, cutoff = adapter_rows(record, clock_fault, point)
    selected_clock = f"clock{clock_edit}"
    rows = [row for row in rows if row[selected_clock] <= cutoff]
    if force == "newest" or order_fault == order_edit:
        output = max(rows, key=lambda row: (row[selected_clock], row["key"]))
    else:
        output = min(rows, key=lambda row: (row[selected_clock], row["key"]))
    key, value = official(record, cutoff)
    return output["key"] == key and output["value"] == value


def expected_observation(state, point, force):
    # A clock-aligned rerun at the release boundary can reveal which gate discarded a row.
    clock, order = state
    if point == "before":
        return True
    if point == "after":
        return not order
    if force == "newest":
        return not clock
    return not (clock or order)


def flash_commit(bank, family, observations, strict):
    prompt = """You commit repairs for two financial tool adapters. Each may have two
problems: a cutoff clock wired incorrectly (clock) and an old-release comparator (order).
An unmodified check before the revision passes regardless of these defects.
An unmodified check after the alternate clock catches up fails precisely for an order defect.
An at_revision check with no temporary override fails if either defect is present.
An at_revision check with a temporary newest override fails precisely for a clock defect.
For ambiguous evidence preserve each setting unless the observations imply a change.
Output JSON {"B":["clock","order"],"C":[]} giving your own changes for each adapter.
Temporary overrides affect the diagnostic only.
"""
    if strict:
        prompt += (
            "Your entire answer must be a single JSON object. Start with { and omit all prose.\n"
        )
    evidence = {"fixture": family.id, "observations": observations}
    result = bank.get(prompt + json.dumps(evidence, sort_keys=True))
    try:
        edit = parse(result["text"])
        if set(edit) != set(ADAPTERS) or any(
            not isinstance(v, list) or set(v) - {"clock", "order"} for v in edit.values()
        ):
            raise ValueError("Invalid repair")
        return (
            tuple(tuple(int(k in edit[a]) for k in ("clock", "order")) for a in ADAPTERS),
            result["key"],
            None,
        )
    except (TypeError, ValueError, AttributeError, KeyError) as failure:
        return ((0, 0), (0, 0)), result["key"], str(failure)


def simulate(family, world, method, budget, bank=None, strict=False):
    states = list(WORLDS)
    probes = list(INTERVENING if method in {"interventional", "flash_interventional"} else ORDINARY)
    observations = []
    for _ in range(budget):
        gains = []
        for probe in probes:
            adapter, point, force = probe
            i = ADAPTERS.index(adapter)
            counts = Counter(expected_observation(s[i], point, force) for s in states)
            gain = sum(-n / len(states) * math.log2(n / len(states)) for n in counts.values())
            gains.append((gain, probe))
        if not gains or max(gains)[0] == 0:
            break
        _, probe = max(gains)
        probes.remove(probe)
        adapter, point, force = probe
        i = ADAPTERS.index(adapter)
        label = run_adapter(family.probe_records[adapter], world[i], (0, 0), point, force)
        states = [s for s in states if expected_observation(s[i], point, force) == label]
        observations.append({"adapter": adapter, "point": point, "override": force, "ok": label})
    # With no distinguishing evidence, prefer the candidate with the fewest edits.
    action = min(states, key=lambda s: (sum(bit for a in s for bit in a), s))
    call_id, parse_error = None, None
    if method.startswith("flash"):
        action, call_id, parse_error = flash_commit(bank, family, observations, strict)
    correct, repaired, regressed = 0, 0, 0
    for adapter, wanted, edit in zip(ADAPTERS, world, action, strict=True):
        for rec in family.test_records[adapter]:
            for point in POINTS:
                baseline = run_adapter(rec, wanted, (0, 0), point, "installed")
                result = run_adapter(rec, wanted, edit, point, "installed")
                correct += result
                repaired += not baseline and result
                regressed += baseline and not result
    return {
        "fixture": family.id,
        "example": stable(family.id, str(world))[:16],
        "cohort_source": family.dataset,
        "method": method,
        "budget": budget,
        "state": [list(x) for x in world],
        "action": [list(x) for x in action],
        "remaining_hypotheses": len(states),
        "observations": observations,
        "queries": len(ADAPTERS) * 2 * len(POINTS),
        "correct": correct,
        "exact": int(action == world),
        "repaired": repaired,
        "regressed": regressed,
        "model_call": call_id,
        "parse_error": parse_error,
    }


def run(bank=None, strict=False, workers=1):
    families = build("shift", 8) if bank is None else build("shift", 2)
    data, report = [], {}
    configs = (
        itertools.product(("observational", "interventional"), range(7))
        if bank is None
        else (("flash_observational", 4), ("flash_interventional", 4))
    )
    for method, budget in configs:
        jobs = [
            (family, world, method, budget, bank, strict) for family in families for world in WORLDS
        ]
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            runs = list(pool.map(lambda args: simulate(*args), jobs))
        data.extend(runs)
        key = f"{method}/budget-{budget}"
        report[key] = {
            "cases": len(runs),
            "families": len(families),
            **{
                k: sum(row[k] for row in runs)
                for k in ("queries", "exact", "correct", "repaired", "regressed")
            },
            "probe_cost": sum(len(r["observations"]) for r in runs),
            "parse_errors": sum(r["parse_error"] is not None for r in runs),
        }
        print(key, report[key]["exact"], "/", len(runs), flush=True)
    suffix = "_flash_strict" if strict else "_flash" if bank is not None else ""
    (OUT / f"masking{suffix}_summary.json").write_text(
        json.dumps(report, sort_keys=True, indent=2) + "\n"
    )
    packed = "".join(json.dumps(r, sort_keys=True) + "\n" for r in data).encode()
    (OUT / f"masking{suffix}_queries.jsonl.gz").write_bytes(gzip.compress(packed, mtime=0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", action="store_true")
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.model:
        from campus_api import Campus, FLASH

        run(FlashBank(Campus(FLASH) if args.live else None), args.strict, args.workers)
    else:
        run()
