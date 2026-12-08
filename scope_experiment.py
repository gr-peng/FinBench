"""Compare budgeted replay policies and persist their complete decision traces."""

import argparse
import concurrent.futures
import itertools
import json
import math
import threading
from collections import Counter

from benchmark import stable
from campus_api import FLASH, Campus
from editors import parse
from scope_bench import ADAPTERS, OUT, adapter_rows, build, matched, save_jsonl

METHODS = (
    "incident_only",
    "global",
    "random",
    "single_only",
    "count_first",
    "information_gain",
    "optimal_exact",
    "flash_blind",
    "flash_fixed",
    "flash_active",
    "flash_information",
    "flash_compact",
    "flash_annotated",
    "flash_guarded",
    "flash_think",
    "flash_think_compact",
    "oracle",
    "raw_clock_heuristic",
    "raw_latest_heuristic",
)
FLASH_MODES = frozenset(m for m in METHODS if m.startswith("flash_"))
PROMPT = """You edit a persistent financial-data harness following a stale-value incident. Its
adapters map two opaque date columns to the official publication clock. The validated repair
switches the incident adapter to the other slot. Siblings might share that defect or might already
be correct. Applying the switch to a correct sibling creates a new error. Each replay has equal
cost. If its two eligible-release counts match, that replay cannot distinguish the two clock
slots. An informative singleton reports whether its sibling mismatches official data. An
informative two-sibling diagnostic reports only the number of mismatches. Choose probes or
commit the repaired adapters so unseen financial queries work across all streams.
Return exactly one JSON object, either {"probe":"id"} or {"repair":["stream-id"]}.
When forced to commit, use only the repair form. Include the incident adapter in the repair.
"""


def candidates(public):
    return {candidate["id"]: candidate for candidate in public["candidates"]}


def hypotheses(public):
    incident = public["alert"]["adapter"]
    siblings = [a for a in public["adapters"] if a != incident]
    return tuple(
        frozenset(c) for k in range(len(siblings) + 1) for c in itertools.combinations(siblings, k)
    )


def prediction(candidate, hypothesis):
    if len(set(candidate["clock_eligible_release_counts"])) == 1:
        return 0
    return len(hypothesis.intersection(candidate["adapters"]))


def viable(public, evidence):
    menu = candidates(public)
    return tuple(
        h
        for h in hypotheses(public)
        if all(prediction(menu[e["diagnostic"]], h) == e["mismatches"] for e in evidence)
    )


def entropy(menu, states):
    counts = Counter(prediction(menu, state) for state in states)
    return sum(-n / len(states) * math.log2(n / len(states)) for n in counts.values())


def exact_value(candidate, states, available, remaining):
    """Number of distinguishable leaf states under an optimal subsequent decision tree."""
    classes = {}
    for state in states:
        classes.setdefault(prediction(candidate, state), []).append(state)
    if remaining <= 1 or not available:
        return len(classes)
    return sum(
        max(
            exact_value(c, group, [p for p in available if p != c], remaining - 1)
            for c in available
        )
        for group in classes.values()
    )


def suggest(public, evidence, method, remaining, salt):
    menu = candidates(public)
    tested = {e["diagnostic"] for e in evidence}
    choices = [p for p in menu.values() if p["id"] not in tested]
    states = viable(public, evidence)
    if not states:
        raise ValueError("Diagnostic does not fit any scope")
    if remaining and len(states) > 1 and choices:
        if method == "random":
            return {"probe": min(choices, key=lambda c: stable(salt, c["id"]))["id"]}
        if method == "single_only":
            choices = [c for c in choices if len(c["adapters"]) == 1]
        if method == "count_first" and not evidence:
            choices = [c for c in choices if len(c["adapters"]) == 2]
        informative = [c for c in choices if entropy(c, states)]
        if informative:
            if method == "optimal_exact":
                c = max(
                    informative,
                    key=lambda p: (
                        exact_value(p, states, [q for q in choices if q != p], remaining),
                        entropy(p, states),
                    ),
                )
            else:
                c = max(informative, key=lambda p: entropy(p, states))
            return {"probe": c["id"]}
    incidental = public["alert"]["adapter"]
    # Equal-prior ties preserve any sibling that has not been implicated.
    best = min(states, key=lambda c: (len(c), sorted(c)))
    return {"repair": sorted({incidental, *best})}


def model_decide(bank, public, evidence, remaining, compact=False, thinking=False, annotated=False):
    if compact or annotated:
        menu = candidates(public)
        user = {
            "incident": public["alert"]["adapter"],
            "adapters": public["adapters"],
            "observations": [
                {"adapters": menu[e["diagnostic"]]["adapters"], "mismatches": e["mismatches"]}
                for e in evidence
            ],
        }
        prompt = """Return a JSON object {"repair":["adapter-id"]}. Always include the incident
adapter. Each observation says exactly how many adapters in that observation need the same
repair. If a selected group had one mismatch, a singleton observation within the group
can tell you which member. Include every adapter that the observations identify. Preserve
other adapters. Output only JSON.
""" + json.dumps(
            user, sort_keys=True
        )
        if annotated:
            user = {"incident": public, "observations": evidence, "remaining_replays": remaining}
            prompt = PROMPT + "\n" + json.dumps(user, sort_keys=True) + "\n" + prompt
    else:
        user = {"incident": public, "observations": evidence, "remaining_replays": remaining}
        prompt = PROMPT + "\n" + json.dumps(user, sort_keys=True)
    result = bank.get(prompt, thinking=thinking)
    try:
        decision = parse(result["text"])
        if not isinstance(decision, dict) or len(decision) != 1:
            raise ValueError("Expected exactly one action")
        if "probe" in decision:
            probe = decision["probe"]
            if (
                not remaining
                or probe not in candidates(public)
                or probe in {x["diagnostic"] for x in evidence}
            ):
                raise ValueError("Invalid or repeated diagnostic")
        else:
            patch = decision["repair"]
            if (
                not isinstance(patch, list)
                or len(patch) != len(set(patch))
                or set(patch) - set(public["adapters"])
                or public["alert"]["adapter"] not in patch
            ):
                raise ValueError("Invalid repair")
        return decision, result["key"], None
    except (TypeError, ValueError, KeyError, AttributeError) as failure:
        return {"repair": [public["alert"]["adapter"]]}, result["key"], str(failure)


def evaluate(case, method, budget, bank=None, salt="scope-seed-v1"):
    public = case.family.public()
    evidence, calls, errors, interventions = [], [], [], []
    inspected = []
    for remaining in range(budget, -1, -1):
        if method in {"raw_clock_heuristic", "raw_latest_heuristic"}:
            repair = [public["alert"]["adapter"]]
            for adapter in ADAPTERS[1:]:
                record = case.family.probe_records[adapter]
                rows, _ = adapter_rows(
                    record, case.slot(adapter), "after", case.family.clocks(adapter)
                )
                clocks = tuple(tuple(row[f"clock{i}"] for row in rows) for i in (0, 1))
                distinct = [i for i, column in enumerate(clocks) if len(set(column)) > 1]
                choose = min if method == "raw_clock_heuristic" else max
                preferred = choose(distinct, key=lambda i: clocks[i][-1])
                if preferred != case.family.installed(adapter):
                    repair.append(case.family.labels[adapter])
                inspected.append({"adapter": case.family.labels[adapter], "clock_columns": clocks})
            decision = {"repair": repair}
        elif method in {"incident_only", "global", "oracle"}:
            patch = {
                "incident_only": [public["alert"]["adapter"]],
                "global": public["adapters"],
                "oracle": [case.family.labels[a] for a in ADAPTERS if a in case.affected],
            }[method]
            decision = {"repair": patch}
        elif method in FLASH_MODES:
            if remaining and method in {
                "flash_fixed",
                "flash_information",
                "flash_compact",
                "flash_annotated",
                "flash_think_compact",
            }:
                policy = "single_only" if method == "flash_fixed" else "information_gain"
                decision = suggest(public, evidence, policy, remaining, salt)
                if "probe" in decision:
                    evidence.append(case.replay(decision["probe"]))
                    continue
            available = (
                remaining if method in {"flash_active", "flash_guarded", "flash_think"} else 0
            )
            decision, key, error = model_decide(
                bank,
                public,
                evidence,
                available,
                method.endswith("compact"),
                method in {"flash_think", "flash_think_compact"},
                method == "flash_annotated",
            )
            calls.append(key)
            if error:
                errors.append(error)
            if method == "flash_guarded":
                proposed = decision
                states = viable(public, evidence)
                useful = (
                    "probe" in proposed
                    and entropy(candidates(public)[proposed["probe"]], states) > 1e-10
                )
                verified = (
                    "repair" in proposed
                    and len(states) == 1
                    and set(proposed["repair"]) - {public["alert"]["adapter"]} in states
                )
                if not (useful or verified):
                    decision = suggest(public, evidence, "information_gain", remaining, salt)
                    interventions.append({"proposed": proposed, "used": decision})
        else:
            decision = suggest(public, evidence, method, remaining, salt)
        if "repair" in decision:
            break
        evidence.append(case.replay(decision["probe"]))
    artifact = {"clock_repairs": sorted(decision["repair"])}
    return {
        "case": case.id,
        "family": case.family.id,
        "source": case.family.dataset,
        "split": case.family.split,
        "method": method,
        "budget": budget,
        "affected": len(case.affected),
        "probes": evidence,
        "raw_inspections": inspected,
        "backend_replays": sum(
            len(candidates(public)[row["diagnostic"]]["adapters"]) for row in evidence
        ),
        "model_calls": calls,
        "reasoning_limit": (
            bank.reasoning_limit if method in {"flash_think", "flash_think_compact"} else None
        ),
        "parse_errors": errors,
        "verification_interventions": interventions,
        "artifact": artifact,
        **case.score(artifact),
    }


class FlashBank:
    def __init__(self, live, reasoning_limit=1400, cache_path=None, label="scope_research", ordinary_limit=180):
        primary = OUT / "flash_responses.jsonl"
        self.path = cache_path or primary
        self.entries = {}
        siblings = tuple(sorted(self.path.parent.glob("completions*.jsonl"))) if cache_path else ()
        for source in dict.fromkeys(
            (primary, *sorted(OUT.glob("flash_responses_*.jsonl")), *siblings, self.path)
        ):
            if source.exists():
                data = source.read_text()
                lines = data.splitlines()
                if data and not data.endswith("\n"):
                    if source == self.path:
                        raise ValueError(f"Incomplete response cache {source.name}")
                    lines = lines[:-1]
                for line in lines:
                    entry = json.loads(line)
                    self.entries[entry["key"]] = entry
        self.live = live
        self.label = label
        self.reasoning_limit = reasoning_limit
        self.ordinary_limit = ordinary_limit
        self.lock = threading.Lock()
        self.locks = {}

    def get(self, prompt, *, thinking=False):
        if thinking:
            tag = "thinking" if self.reasoning_limit == 1400 else f"thinking/{self.reasoning_limit}"
            key = stable(FLASH, tag, prompt)
        elif self.ordinary_limit != 180:
            key = stable(FLASH, f"ordinary/{self.ordinary_limit}", prompt)
        else:
            key = stable(FLASH, prompt)
        with self.lock:
            mutex = self.locks.setdefault(key, threading.Lock())
        with mutex:
            if key not in self.entries:
                if self.live is None:
                    raise RuntimeError(f"Missing archived response {key}")
                response = self.live.complete(
                    prompt,
                    self.label + "_reasoning" if thinking else self.label,
                    limit=self.reasoning_limit if thinking else self.ordinary_limit,
                    thinking=thinking,
                )
                row = {"key": key, "prompt": prompt, **response}
                with self.lock:
                    with self.path.open("a") as f:
                        f.write(json.dumps(row, sort_keys=True) + "\n")
                    self.entries[key] = row
            return self.entries[key]


def run(args, budget, bank):
    if not 0 <= budget <= 3:
        raise ValueError("Supported replay budgets are 0–3")
    families = build(args.split, args.per_source)
    cohort = [case for f in families for case in matched(f)]
    for method in args.methods:
        path = OUT / f"{args.split}-{args.per_source}-{method}-b{budget}.jsonl"
        jobs = [(case, method, budget, bank) for case in cohort]
        pool = concurrent.futures.ThreadPoolExecutor(max_workers=args.workers)
        try:
            results = list(pool.map(lambda job: evaluate(*job), jobs))
        finally:
            pool.shutdown(cancel_futures=True)
        save_jsonl(path, results)
        print(
            method,
            budget,
            len(results),
            sum(r["exact"] for r in results),
            sum(len(r["probes"]) for r in results),
            sum(len(r["parse_errors"]) for r in results),
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--split", choices=("dev", "holdout", "shift", "period_end", "crossed"), default="dev"
    )
    parser.add_argument("--per-source", type=int, default=3)
    parser.add_argument("--budget", type=int, default=2)
    parser.add_argument("--budgets", nargs="+", type=int)
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=METHODS,
        default=[
            "incident_only",
            "global",
            "random",
            "single_only",
            "information_gain",
            "optimal_exact",
            "oracle",
        ],
    )
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--reasoning-limit", type=int, default=1400)
    args = parser.parse_args()
    use_flash = any(m in FLASH_MODES for m in args.methods)
    bank = (
        FlashBank(Campus(FLASH) if args.live else None, args.reasoning_limit) if use_flash else None
    )
    for budget in args.budgets or [args.budget]:
        run(args, budget, bank)
