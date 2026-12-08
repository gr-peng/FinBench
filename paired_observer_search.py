"""Induce executable runtime observers from paired, native cache failures."""

import argparse
import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from random import Random

from conditional_invalidation import STYLES
from native_route_bench import OUT as RESULTS

OUT = RESULTS / "paired_observer_search.json"
ARCHIVE = RESULTS / "paired_observer_responses.jsonl"
BUDGETS = (0, 2, 4, 6, 11)

# Role identities are part of the versioned adapter interface. Physical names
# below are permuted independently to exercise deployment rebinding.
TA_ROLES = {
    "before_setting": ("integer", "input", "native C value for the requested function at the reused epoch"),
    "after_setting": ("integer", "boundary", "native C value for the requested function just before the next computation"),
    "during_setting": ("integer", "middle", "native C value for the requested function during the intervening write"),
    "before_bystander": ("integer", "input", "native value for a different function at the reused epoch"),
    "after_bystander": ("integer", "middle", "native value for a different function after the intervening write"),
    "wrapper_before": ("integer", "input", "public Python getter for the requested function at the reused epoch"),
    "wrapper_after": ("integer", "middle", "public Python getter for the requested function after the intervening write"),
    "amount": ("integer", "input", "argument supplied to the intervening write"),
    "hint": ("integer", "input", "the requester's starting warm-up hint"),
    "lookback": ("integer", "input", "the requested function's fixed lookback argument"),
    "bars": ("integer", "input", "number of input rows in this replay"),
}
QS_ROLES = {
    "request_shape": ("schema", "input", "container and output column contract for the requested statistic"),
    "resident_at_use": ("schema", "boundary", "schema stored at the effective cache key just before preparing target returns"),
    "resident_before": ("schema", "input", "schema stored at the target's effective key before the interleaving call"),
    "extra_input": ("schema", "middle", "container used by the intervening request"),
    "first_input": ("schema", "input", "container used by the first request"),
    "unrelated_cached": ("schema", "middle", "schema stored at a different cache key"),
    "target_key": ("key", "input", "effective native cache key requested by the target"),
    "extra_key": ("key", "middle", "effective native cache key used by the intervening call"),
    "first_key": ("key", "input", "effective native cache key used by the first call"),
    "rows": ("integer", "input", "number of visible input rows"),
    "slots": ("integer", "middle", "number of resident cache entries before preparing target returns"),
}
ROLES = {"TA-Lib": TA_ROLES, "QuantStats": QS_ROLES}
TRAIN_RELEASE = {"TA-Lib": "0.6.8", "QuantStats": "0.0.81"}
SCENARIOS = (
    "quiet", "move_both", "bystander_only", "target_only", "restore",
    "first_compatible", "flush", "same_schema", "prior_collision",
)
# All plans must fit disagreement and negative controls on a calibration window.
CONDITIONS = {
    "paired": ("quiet", "move_both"),
    "controls": SCENARIOS,
}
OPS = ("different", "both_present_different", "same")


@dataclass(frozen=True)
class Replay:
    tool: str
    version: str
    request: str
    window: str
    regime: str
    fields: dict
    changed: bool
    public_request_sha256: str = ""


def request_digest(tool, version, function, arguments, data):
    encoded = json.dumps([tool, version, function, arguments, data], sort_keys=True,
                         allow_nan=False, separators=(",", ":")).encode()
    return sha256(encoded).hexdigest()


@dataclass(frozen=True)
class Observer:
    lhs: str
    rhs: str
    op: str

    def document(self):
        return {"lhs": self.lhs, "rhs": self.rhs, "op": self.op}

    def infer(self, values):
        if self.lhs not in values or self.rhs not in values:
            return None
        a, b = values[self.lhs], values[self.rhs]
        if self.op == "different":
            return a != b
        if self.op == "same":
            return a == b
        return a is not None and b is not None and a != b


def talib_worker(directory, version):
    sys.path.insert(0, directory)
    import talib
    import talib_state_replay as native

    if talib.__version__ != version or not Path(talib.__file__).is_relative_to(directory):
        raise ValueError("Unexpected TA-Lib worker package")
    core = native.Core(talib)
    result = []
    markets = list(native.equities()) + list(native.holdouts())
    for request in STYLES:
        for index, (window, prices) in enumerate(markets):
            function, columns, args = native.CALLS[request]
            public_request = request_digest("TA-Lib", version, function, args,
                                            [prices[c].tolist() for c in columns])
            # The training pair makes the desired setting and its decoy move
            # together. Separate these effects with independently applied writes.
            prior = 0 if index == 0 else 2 + index % 3
            decay = prior + (3 if index == 0 else 2 + index % 4)
            decoy_prior = prior if index == 0 else prior + 1 + index % 2
            for regime in SCENARIOS:
                core.reset()
                core.write(request, prior)
                core.write("HT_DCPERIOD", decoy_prior)
                previous = native.signature(native.calculate(core, request, prices))
                bc = core.get(core.ids[request])
                bd = core.get(core.ids["HT_DCPERIOD"])
                bp = core.read_public(request)
                if regime in ("move_both", "target_only", "restore", "flush"):
                    core.write(request, decay)
                if regime in ("move_both", "bystander_only", "restore"):
                    core.write("HT_DCPERIOD", decay)
                mid = core.get(core.ids[request])
                if regime in ("restore", "flush"):
                    core.write(request, prior)
                if regime == "flush":
                    core.write("HT_DCPERIOD", decoy_prior)
                after = core.get(core.ids[request])
                shadow = core.get(core.ids["HT_DCPERIOD"])
                wrapper = core.read_public(request)
                delivered = native.signature(native.calculate(core, request, prices))
                result.append({
                    "tool": "TA-Lib", "version": version, "request": request, "window": window, "regime": regime,
                    "public_request_sha256": public_request, "fields": {
                        "before_setting": bc, "after_setting": after, "during_setting": mid,
                        "before_bystander": bd, "after_bystander": shadow, "wrapper_before": bp,
                        "wrapper_after": wrapper, "amount": decay if regime != "quiet" else prior,
                        "hint": prior if index % 3 else 0, "lookback": 5, "bars": len(prices["Close"]),
                    },
                    "changed": previous != delivered,
                })
    return result


def schema(value):
    if value is None:
        return None
    if value.ndim == 1:
        return ["vector"]
    return ["table", *map(str, value.columns)]


def schema_contract(change):
    if change["shape"] == "vector":
        return ["vector"]
    return ["table", change["column"]]


def native_cache_keys(package, requests, native, rows, flush):
    """Capture cache access before the target returns a statistic."""
    generator = package.utils._generate_cache_key
    cache = package.utils._PREPARE_RETURNS_CACHE
    cache.clear()
    captures = []

    def read_key(*args, **kwargs):
        key = generator(*args, **kwargs)
        captures.append((key, schema(cache.get(key)), len(cache)))
        return key

    package.utils._generate_cache_key = read_key
    try:
        native.native_call(package, "volatility", rows, requests[0])
        before_extra = {key: schema(value) for key, value in cache.items()}
        native.native_call(package, "volatility", rows, requests[1])
        if flush:
            cache.clear()
        delivered = native.native_call(package, "volatility", rows, requests[2])
    finally:
        package.utils._generate_cache_key = generator
    if len(captures) != 3:
        raise ValueError("Unexpected number of native preparation calls")
    first, extra, target = captures
    return delivered, {
        "resident_before": before_extra.get(target[0]),
        "resident_at_use": target[1],
        "target_key": target[0],
        "extra_key": extra[0],
        "first_key": first[0],
        "slots": target[2],
        "unrelated_cached": before_extra.get(first[0]) if first[0] != target[0] else None,
    }


def quantstats_rows():
    import quantstats_replay as native

    windows = [*list(native.calibrations())[:2], *list(native.deployment_windows())[::8]]
    for version in native.VERSIONS:
        with native.upstream(version) as pkg:
            for kind in ("table", "vector"):
                for index, (window, prices) in enumerate(windows):
                    rows = native.returns(prices)
                    scale = 1 if index < 2 else 2
                    target = native.DEFAULT | {"shape": kind, "scale": scale, "column": f"requested{index % 3}"}
                    public_request = request_digest("QuantStats", version, "volatility",
                                                    {"shape": kind, "name": target["column"], "annualize": False},
                                                    list(zip((date for date, _ in rows),
                                                             native.observations(rows, scale, target["omit"]), strict=True)))
                    other_shape = "table" if kind == "vector" else "vector"
                    # Include both wrong container and wrong same-container column.
                    incompatible = target | ({
                        "column": "earlier"
                    } if kind == "table" and index % 3 == 2 else {"shape": other_shape})
                    expected = native.reference("volatility", rows, {"target": target})
                    for regime in SCENARIOS:
                        safe_first = regime in ("first_compatible", "flush")
                        first = target if safe_first else target | {"scale": scale * 2}
                        use_conflict = regime in ("move_both", "target_only", "first_compatible", "restore", "flush")
                        extra = incompatible if use_conflict else target | {"scale": scale * 3}
                        if regime == "bystander_only":
                            extra = incompatible | {"scale": scale * 3}
                        elif regime == "same_schema":
                            extra = target
                        elif regime == "prior_collision":
                            first = incompatible
                        reported, fields = native_cache_keys(
                            pkg, (first, extra, target), native, rows, regime in ("restore", "flush")
                        )
                        fields.update(
                            request_shape=schema_contract(target), first_input=schema_contract(first),
                            extra_input=schema_contract(extra), rows=len(rows),
                        )
                        name = window if index < 2 else f"{window}/{index}"
                        yield Replay(
                            "QuantStats", version, kind, name, regime, fields, not native.equal(expected, reported),
                            public_request
                        )


def native_rows():
    import talib_state_replay as native

    for item in native.manifest("sources"):
        yield from map(lambda row: Replay(**row), native.run_wheel(item, __file__))
    yield from quantstats_rows()


def field_layout(tool, version):
    roles = list(ROLES[tool])
    order = roles.copy()
    Random(f"trace-layout/{tool}/{version}").shuffle(order)
    return {role: f"f{index:02}" for index, role in enumerate(order, 1)}


def catalog(tool, version, semantic):
    return {
        slot: ({"type": typ, "phase": phase, "meaning": meaning} if semantic else {"type": typ})
        for role, slot in field_layout(tool, version).items()
        for typ, phase, meaning in (ROLES[tool][role],)
    }


def parse_observer(payload, fields):
    if not isinstance(payload, dict) or set(payload) != {"lhs", "rhs", "op"}:
        return None
    lhs, rhs, op = (payload[name] for name in ("lhs", "rhs", "op"))
    if (
        not all(isinstance(item, str) for item in (lhs, rhs, op)) or lhs not in fields
        or rhs not in fields or lhs == rhs or op not in OPS
        or fields[lhs]["type"] != fields[rhs]["type"]
    ):
        return None
    if fields[lhs]["type"] == "integer" and op == "both_present_different":
        return None
    return Observer(lhs, rhs, op)


def all_plans(fields):
    for lhs, rhs in combinations(sorted(fields), 2):
        for op in OPS:
            observer = parse_observer({"lhs": lhs, "rhs": rhs, "op": op}, fields)
            if observer is not None:
                yield observer


def observed(row, layout):
    return {slot: row.fields[role] for role, slot in layout.items()}


def fits(plan, rows):
    return all(plan.infer(values) is label for values, label in rows)


class Discovery:
    def __init__(self, cases, budget, semantic):
        anchor = cases[0]
        self.layout = field_layout(anchor.tool, anchor.version)
        self.fields = catalog(anchor.tool, anchor.version, semantic)
        self.cases = [(observed(row, self.layout), row.changed) for row in cases]
        self.budget = budget
        self.acquired = []
        self.invalid = 0

    def probe(self, slots):
        if (
            not isinstance(slots, list) or not 1 <= len(slots) <= 2
            or any(not isinstance(slot, str) or slot not in self.fields for slot in slots)
            or len(set(slots)) != len(slots) or any(slot in self.acquired for slot in slots)
            or len(slots) > self.remaining
        ):
            self.invalid += 1
            return False
        self.acquired.extend(slots)
        return True

    @property
    def remaining(self):
        return self.budget - len(self.acquired)

    def known(self):
        return [
            ({slot: values[slot] for slot in self.acquired}, label)
            for values, label in self.cases
        ]

    def supported(self):
        return [
            plan for plan in all_plans({name: self.fields[name] for name in self.acquired})
            if fits(plan, self.known())
        ]


def rebind_observer(plan, training, receiving):
    roles = {slot: role for role, slot in training.items()}
    lhs, rhs = receiving.get(roles.get(plan.lhs)), receiving.get(roles.get(plan.rhs))
    if lhs is None or rhs is None:
        return None
    return Observer(lhs, rhs, plan.op)


def scorer(rows, plan, train_layout, rebind, alternatives=()):
    result = Counter(replays=0, changed=0, unsafe_reuses=0, redundant_refreshes=0, safe_reuses=0, reads=0)
    by_version = {}
    for row in rows:
        here = field_layout(row.tool, row.version)
        physical = observed(row, here)
        selected = alternatives or ((plan,) if plan is not None else ())
        if rebind:
            selected = tuple(rebind_observer(item, train_layout, here) for item in selected)
        if not selected or None in selected:
            refresh = True
            reads = 0
        else:
            refresh = any(item.infer(physical) is not False for item in selected)
            reads = len({slot for item in selected for slot in (item.lhs, item.rhs)})
        for group in (result, by_version.setdefault(row.version, Counter())):
            group.update(
                replays=1, changed=row.changed, unsafe_reuses=row.changed and not refresh,
                redundant_refreshes=refresh and not row.changed, safe_reuses=not refresh and not row.changed,
                reads=reads,
            )
    return dict(result) | {"by_version": {version: dict(group) for version, group in by_version.items()}}


def program_plan(trial, mode):
    planned = []
    if mode == "metadata":
        # Two named adapter roles predate the learner. This baseline is allowed
        # to use the same semantic descriptions that the model receives.
        role_order = sorted(trial.fields, key=lambda slot: (
            trial.fields[slot]["phase"] != "boundary",
            "requested function at the reused epoch" not in trial.fields[slot]["meaning"]
            and "contract for the requested statistic" not in trial.fields[slot]["meaning"],
            slot,
        ))
        planned = role_order[:trial.budget]
    elif mode in ("sequential", "exhaustive"):
        planned = sorted(trial.fields)[:trial.budget]
    for slot in planned:
        trial.probe([slot])
    choices = trial.supported()
    return choices[0] if choices else None


def select_controls(trial, controls, limit, greedy):
    """Buy expensive end-to-end labels only after observations can separate plans."""
    # These pre-result values are available before deciding which full
    # computation to run. The full native output label is spent upon selection.
    pool = [(row.window, row.regime, observed(row, trial.layout), row.changed) for row in controls]
    selections = []
    for _ in range(limit):
        candidates = trial.supported()
        if len(candidates) <= 1 or not pool:
            break

        def split(control):
            _, _, values, _ = control
            yes = sum(plan.infer(values) is True for plan in candidates)
            return min(yes, len(candidates) - yes)

        index = max(range(len(pool)), key=lambda idx: split(pool[idx])) if greedy else 0
        if greedy and split(pool[index]) == 0:
            break
        window, regime, values, changed = pool.pop(index)
        trial.cases.append((values, changed))
        selections.append((window, regime))
    return selections


def prompt(tool, request, trial):
    data = {
        "catalog": trial.fields, "remaining": trial.remaining,
        "calibration": [
            {"changed": label, "observed": values}
            for values, label in trial.known()
        ],
    }
    return (
        f"Learn a runtime observer that detects whether a cached financial-tool result can be reused ({tool}, {request}). "
        "The previous output must be recomputed exactly when the native replay evidence shows the current result changed. "
        "The calibration records show changes, including an opposite-outcome pair. You can inspect at most two named slots "
        "at once, revealing their pre-result values on those same records. Slots with the same type can be compared. "
        "Choose a reusable observer with two slots. Operations: different (true if the two values differ), "
        "both_present_different (true only if both are non-null and differ), or same. Native getters or cache data are available "
        "before the target returns; temporary intermediate state may get reverted. Do not infer that a null cache entry is invalid. "
        'Return one JSON object: {"probe":["f01","f02"]} or {"plan":{"lhs":"f01","rhs":"f02","op":"different"}}.\n'
        + json.dumps(data, sort_keys=True, separators=(",", ":"))
    )


def model_plan(tool, request, trial, bank, require_evidence=False):
    from scope_evidence_discovery import decode_payload

    trace = []
    for _ in range(trial.budget + 1):
        query = prompt(tool, request, trial)
        if require_evidence:
            if not trial.acquired:
                query += (
                    '\nFor this run the runtime requires evidence acquisition before a plan. '
                    'First request two fields with {"probe":["ID1","ID2"]}. Every field in '
                    'a submitted plan must have been acquired. If those fields are insufficient, '
                    'use the remaining budget to request different fields.'
                )
            else:
                query += (
                    "\nAcquisition has already run. Submit a plan that uses only the acquired "
                    "field IDs present in the observed records."
                )
                if trial.remaining:
                    query += " You may inspect new fields if the observed values are insufficient."
                else:
                    query += " The budget is exhausted. Submit a plan now."
        answer = bank.get(query)
        trace.append(answer["key"])
        payload = decode_payload(answer["text"])
        if set(payload) == {"plan"} and (plan := parse_observer(payload["plan"], trial.fields)) is not None:
            if not require_evidence or {plan.lhs, plan.rhs} <= set(trial.acquired):
                return plan, trace
        if set(payload) != {"probe"}:
            trial.invalid += 1
            break
        if not trial.probe(payload["probe"]):
            break
    return None, trace


def result(trial, plan, full_calibration, holdouts):
    validation = [(observed(row, trial.layout), row.changed) for row in full_calibration]
    tested = plan is not None and fits(plan, validation)
    compiled = None
    if plan is not None:
        same_slots = {name: trial.fields[name] for name in (plan.lhs, plan.rhs)}
        compiled = next((candidate for candidate in all_plans(same_slots) if fits(candidate, validation)), None)
    return {
        "plan": plan.document() if plan else None,
        "roles": sorted(role for role, slot in trial.layout.items() if plan and slot in (plan.lhs, plan.rhs)),
        "candidate_count": len(trial.supported()), "probes": trial.acquired, "invalid": trial.invalid,
        "full_calibration_pass": tested,
        "direct_rebound": scorer(holdouts, plan, trial.layout, True),
        "direct_frozen": scorer(holdouts, plan, trial.layout, False),
        "validated_rebound": scorer(holdouts, plan if tested else None, trial.layout, True),
        "selected_columns_compiled": scorer(holdouts, compiled, trial.layout, True),
        "compiled_plan": compiled.document() if compiled else None,
        "unanimous_reuse": scorer(holdouts, None, trial.layout, True, trial.supported()),
    }


def build_tasks(rows):
    for tool in ROLES:
        for request in sorted({row.request for row in rows if row.tool == tool}):
            population = [row for row in rows if row.tool == tool and row.request == request]
            official = [row for row in population if row.version == TRAIN_RELEASE[tool] and row.window == "AAPL"]
            controls = [
                row for row in population
                if row.version == TRAIN_RELEASE[tool] and row.window in ("AAPL", "MSFT")
                and (row.window == "MSFT" or row.regime not in CONDITIONS["paired"])
            ]
            holdouts = [row for row in population if row.window not in ("AAPL", "MSFT")]
            if len(official) != len(SCENARIOS):
                raise ValueError(f"Incomplete calibration for {tool}/{request}")
            yield tool, request, official, controls, holdouts


def replay_id(tool, request):
    return sha256(f"{tool}/{request}".encode()).hexdigest()[:16]


def communicate(tool, request, cases, official, holdouts, budget, semantic, send=print, receive=sys.stdin):
    trial = Discovery(cases, budget, semantic)

    def tell_status():
        send(json.dumps({
            "tool": tool, "request": request, "catalog": trial.fields,
            "remaining": trial.remaining, "calibration": trial.known(),
            "invalid": trial.invalid,
        }, sort_keys=True))

    tell_status()
    for line in receive:
        try:
            action = json.loads(line)
        except json.JSONDecodeError:
            action = None
        if isinstance(action, dict) and set(action) == {"probe"}:
            if trial.probe(action["probe"]):
                tell_status()
                continue
        elif isinstance(action, dict) and set(action) == {"plan"}:
            plan = parse_observer(action["plan"], trial.fields)
            if plan is not None:
                send(json.dumps(result(trial, plan, official, holdouts), sort_keys=True))
                return
            trial.invalid += 1
        else:
            trial.invalid += 1
        send(json.dumps({"error": "expected a valid probe or observer plan", "invalid": trial.invalid}))


def run(with_model=False, live=False):
    rows = list(native_rows())
    tasks, jobs = [], []
    for tool, request, official, controls, holdouts in build_tasks(rows):
        roles = ROLES[tool]
        record = {"tool": tool, "request": request, "heldout": len(holdouts), "policies": []}
        for condition, regimes in CONDITIONS.items():
            training = [row for row in official if row.regime in regimes]
            if not any(row.changed for row in training) or all(row.changed for row in training):
                raise ValueError(f"No outcome contrast for {tool}/{request}/{condition}")
            for mode in ("metadata", "sequential", "exhaustive"):
                for budget in BUDGETS if mode != "exhaustive" else (len(roles),):
                    trial = Discovery(training, budget, mode == "metadata")
                    policy = program_plan(trial, mode)
                    record["policies"].append(result(trial, policy, official, holdouts) | {
                        "mode": mode, "condition": condition, "budget": budget,
                    })
            if with_model:
                for semantic in (False, True):
                    for budget in (0, 2, 4):
                        jobs.append((record, condition, official, holdouts, training, semantic, budget, False))
                    jobs.append((record, condition, official, holdouts, training, semantic, 4, True))
        weak = [row for row in official if row.regime in CONDITIONS["paired"]]
        for greedy in (False, True):
            for control_budget in (0, 1, 2, 4, 8):
                trial = Discovery(weak, len(roles), False)
                program_plan(trial, "exhaustive")
                tested = select_controls(trial, controls, control_budget, greedy)
                candidate = next(iter(trial.supported()), None)
                record["policies"].append(result(trial, candidate, official, holdouts) | {
                    "mode": "active_control" if greedy else "ordered_control",
                    "condition": "paired", "budget": len(roles), "control_budget": control_budget,
                    "controls_executed": tested,
                })
        tasks.append(record)
    if with_model:
        from campus_api import Campus, FLASH
        from scope_experiment import FlashBank

        bank = FlashBank(Campus(FLASH) if live else None, cache_path=ARCHIVE, label="paired_observer_search")

        def model_row(job):
            record, condition, official, holdouts, training, semantic, budget, required = job
            trial = Discovery(training, budget, semantic)
            plan, trace = model_plan(record["tool"], record["request"], trial, bank, required)
            mode = "semantic_model" if semantic else "opaque_model"
            return result(trial, plan, official, holdouts) | {
                "mode": f"{mode}_acquired" if required else mode,
                "condition": condition, "budget": budget, "responses": trace,
            }

        with ThreadPoolExecutor(max_workers=3 if live else 1) as pool:
            for job, policy in zip(jobs, pool.map(model_row, jobs), strict=True):
                job[0]["policies"].append(policy)
    report = {"native_replays": len(rows), "tasks": tasks, "model_trials": len(jobs)}
    OUT.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(f"Native replays {len(rows)}. Observer transfer tasks {len(tasks)}. Model trials {len(jobs)}.")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker")
    parser.add_argument("--version")
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--no-model", action="store_true")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--case")
    parser.add_argument("--budget", type=int, default=4)
    parser.add_argument("--opaque", action="store_true")
    parser.add_argument("--condition", choices=CONDITIONS, default="paired")
    args = parser.parse_args()
    if args.budget < 0:
        parser.error("--budget must be nonnegative")
    if args.worker:
        print(json.dumps(talib_worker(args.worker, args.version)))
    elif args.list or args.case:
        tasks = {
            replay_id(tool, request): (tool, request, official, holdouts)
            for tool, request, official, _, holdouts in build_tasks(list(native_rows()))
        }
        if args.case:
            if args.case not in tasks:
                parser.error("unknown case")
            tool, request, official, holdouts = tasks[args.case]
            cases = [row for row in official if row.regime in CONDITIONS[args.condition]]
            communicate(
                tool, request, cases, official, holdouts, args.budget, not args.opaque,
                send=lambda line: print(line, flush=True),
            )
        else:
            print(json.dumps(sorted(tasks)))
    else:
        run(with_model=not args.no_model and (args.live or ARCHIVE.exists()), live=args.live)
