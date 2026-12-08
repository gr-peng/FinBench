"""Learn which authenticated operands an opaque financial report must track."""

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from itertools import product

import sec_claim_dependencies as source
from benchmark import stable
from campus_api import Campus, FLASH
from native_route_bench import OUT as RESULTS
from scope_evidence_discovery import decode_payload
from scope_experiment import FlashBank

OUT = RESULTS / "sec_dependency_discovery.json"
ARCHIVE = RESULTS / "sec_dependency_discovery_responses.jsonl"


def changed(row, name):
    claim = row["claims"][name]
    return claim["before"] != claim["after"]


def predicted_change(row, expression):
    return source.compute(expression, row["before_inputs"]) != source.compute(
        expression, row["after_inputs"]
    )


def footprints(family):
    roles = source.FAMILIES[family]
    return {
        name: source.leaves(expression, roles)
        for name, expression in source.FORMULAS[family].items()
    }


def isolated_replays(row):
    if len(row["changed_roles"]) <= 1:
        return
    for role in row["changed_roles"]:
        before = row["before_inputs"]
        after = {**before, role: row["after_inputs"][role]}
        claims = {
            name: {
                "before": claim["before"],
                "after": source.rational(source.reference(name, after)),
            }
            for name, claim in row["claims"].items()
        }
        yield {
            **row,
            "changed_roles": [role],
            "after_inputs": after,
            "claims": claims,
            "isolated": True,
        }


def split_rows(rows, family, fold, can_isolate=False):
    subset = [row for row in rows if row["family"] == family]
    issuers = sorted({row["issuer"] for row in subset})
    held = {issuer for i, issuer in enumerate(issuers) if i % 3 == fold}
    dev = [row for row in subset if row["issuer"] not in held]
    test = [row for row in subset if row["issuer"] in held]
    # One historical representative per distinguishability pattern. Classification
    # is computed from verified public operands, without the active program's label.
    programs = tuple(source.FORMULAS[family].values())
    representatives = {}
    ordered = sorted(
        dev, key=lambda r: stable(r["issuer"], r["period"], r["before_accession"])
    )
    if can_isolate:
        ordered = [
            *ordered,
            *(probe for row in ordered for probe in isolated_replays(row)),
        ]
    for row in ordered:
        signature = tuple(predicted_change(row, expression) for expression in programs)
        representatives.setdefault(signature, row)
    menu = {f"r{i}": row for i, row in enumerate(representatives.values())}
    return menu, test, held


def infer(family, menu, observation):
    return tuple(
        name
        for name, expr in source.FORMULAS[family].items()
        if all(predicted_change(menu[key], expr) == label for key, label in observation)
    )


def choose(family, menu, observation):
    remaining = infer(family, menu, observation)
    prior = {key for key, _ in observation}
    measurements = [key for key in menu if key not in prior]
    mask = footprints(family)

    def split_gain(key):
        expr = source.FORMULAS[family]
        impacts = {name: predicted_change(menu[key], expr[name]) for name in remaining}
        return sum(
            impacts[a] != impacts[b] and mask[a] != mask[b]
            for i, a in enumerate(remaining)
            for b in remaining[i + 1 :]
        )

    return max(measurements, key=split_gain, default=None)


def choose_optimal(family, menu, observation, remaining_budget, calibration=None):
    """Optimize identification, or safe reuse on supplied calibration snapshots."""
    candidates = frozenset(infer(family, menu, observation))
    formulas = source.FORMULAS[family]
    supports = footprints(family)

    def affected(row):
        return frozenset(
            name for name in candidates if predicted_change(row, formulas[name])
        )

    frequencies = Counter(
        affected(row) for row in calibration or () if row["changed_roles"]
    )
    tests = {key: affected(row) for key, row in menu.items()}

    @cache
    def solve(programs, budget):
        retains = sum(
            n
            for affected_programs, n in frequencies.items()
            if not programs & affected_programs
        )
        distinct = {frozenset(supports[name]) for name in programs}
        best = (retains * len(programs), len(programs) if len(distinct) == 1 else 0, 0)
        probe = None
        if not budget:
            return best, probe
        for key, yes in tests.items():
            left, right = programs & yes, programs - yes
            if not left or not right:
                continue
            a, _ = solve(left, budget - 1)
            b, _ = solve(right, budget - 1)
            replay_cost = len(programs) if calibration is not None else 0
            score = (a[0] + b[0], a[1] + b[1], a[2] + b[2] - replay_cost)
            if score > best:
                best, probe = score, key
        return best, probe

    return solve(candidates, remaining_budget)[1]


def obtain(menu, name, selector, budget):
    history = []
    for _ in range(budget):
        key = selector(history)
        if key is None:
            break
        history.append((key, changed(menu[key], name)))
    return history


def ask(bank, family, menu, observation, presentation, choose_probe):
    options = {}
    for key, row in menu.items():
        option = {"changed_roles": row["changed_roles"]}
        if presentation != "roles":
            option.update(before=row["before_inputs"], after=row["after_inputs"])
        if row.get("isolated"):
            option["counterfactual"] = "single operand substituted in offline replay"
        options[key] = option
    public = {
        "roles": sorted(source.FAMILIES[family]),
        "possible_calculations": source.FORMULAS[family],
        "eligible_replays": options,
        "replayed": {
            key: {"report_value_changed": label} for key, label in observation
        },
    }
    prompt = (
        "You maintain a reuse guard for a deployed financial-report calculation. "
        "Exactly one of the possible calculations is running, but the service does "
        "not disclose which. A replay returns only "
        "whether the report's exact value changed. Candidate input changes are "
        "independently authenticated. The frozen guard should preserve the verified "
        "old value when possible and never reuse it if the report changes. "
        "In calculations, sub(a,b) means a minus b and div(a,b) means a divided by b. "
        "One changed input can distinguish formulas; multiple changes can sometimes cancel. "
        "A counterfactual replay substitutes one authenticated value from a later filing into "
        "the earlier snapshot, only to diagnose the calculation. "
    )
    if choose_probe:
        prompt += 'Spend one replay to diagnose the calculation. Return only {"probe":"<replay id>"}.'
    else:
        prompt += (
            'The replay budget is exhausted. Return only {"depends":["<input role>",...]} '
            "with the roles whose changes require recalculation. Include uncertain dependencies "
            "if the evidence does not identify a safe smaller set."
        )
    response = bank.get(prompt + "\n" + json.dumps(public, sort_keys=True))
    return decode_payload(response["text"]), response["billing_id"]


def grade(test, target, retain):
    total = Counter(
        reused=0,
        unsafe_reuse=0,
        unnecessary_recompute=0,
        needed_recompute=0,
        reused_despite_input_changes=0,
        withheld_despite_unchanged_result=0,
    )
    for row in test:
        unsafe = changed(row, target)
        if retain(row):
            total["unsafe_reuse" if unsafe else "reused"] += 1
            if row["changed_roles"] and not unsafe:
                total["reused_despite_input_changes"] += 1
        else:
            total["needed_recompute" if unsafe else "unnecessary_recompute"] += 1
            if row["changed_roles"] and not unsafe:
                total["withheld_despite_unchanged_result"] += 1
    return dict(total)


def measure(family, target, menu, test, observation, declared, billing=()):
    survivors = infer(family, menu, observation)
    mask = footprints(family)
    safe_union = set().union(*(mask[name] for name in survivors))
    if target not in survivors:
        raise ValueError("The authoritative program must agree with its replays")

    def number_certified(row):
        # This policy can retain a result with changed operands if every possible
        # deployed calculation still produces the old value on the verified input.
        return all(
            not predicted_change(row, source.FORMULAS[family][name])
            for name in survivors
        )

    return {
        "observation": [
            {
                "replay": key,
                "changed": label,
                "isolated": bool(menu[key].get("isolated")),
            }
            for key, label in observation
        ],
        "surviving_names": list(survivors),
        "distinct_supports": len({frozenset(mask[name]) for name in survivors}),
        "declared_dependencies": sorted(declared),
        "correct_dependencies": declared == mask[target],
        "replays": len(observation),
        "isolated_replays": sum(
            bool(menu[key].get("isolated")) for key, _ in observation
        ),
        "billing_ids": list(billing),
        "unprotected": grade(
            test, target, lambda row: not declared.intersection(row["changed_roles"])
        ),
        "union_guard": grade(
            test, target, lambda row: not safe_union.intersection(row["changed_roles"])
        ),
        "numeric_guard": grade(test, target, number_certified),
    }


def evaluate(rows, family, fold, target, bank=None):
    menu, test, held = split_rows(rows, family, fold)
    expanded, _, _ = split_rows(rows, family, fold, can_isolate=True)
    if not test or not menu:
        raise RuntimeError("The split lacks source replays")
    calibration = [
        row for row in rows if row["family"] == family and row["issuer"] not in held
    ]
    mask = footprints(family)
    roles = set(source.FAMILIES[family])
    methods = {}
    first = next(iter(source.FAMILIES[family]))
    for name, rule in (
        ("headline", {first}),
        ("all_fields", roles),
        ("known_dependencies", mask[target]),
    ):
        methods[name] = measure(family, target, menu, test, (), rule)
    for name, choices, budget, objective in (
        ("static_one", menu, 1, "partition"),
        ("static_two", menu, 2, "partition"),
        ("all_probes", menu, len(menu), "partition"),
        ("isolation_one", expanded, 1, "partition"),
        ("isolation_two", expanded, 2, "partition"),
        ("all_isolation", expanded, len(expanded), "partition"),
        ("optimal_two", menu, 2, "identify"),
        ("optimal_isolation_two", expanded, 2, "identify"),
        ("reuse_one", menu, 1, "reuse"),
        ("reuse_two", menu, 2, "reuse"),
        ("reuse_isolation_one", expanded, 1, "reuse"),
        ("reuse_isolation_two", expanded, 2, "reuse"),
    ):

        def select(history):
            if objective == "identify":
                return choose_optimal(family, choices, history, budget - len(history))
            if objective == "reuse":
                return choose_optimal(
                    family, choices, history, budget - len(history), calibration
                )
            return choose(family, choices, history)

        observation = obtain(choices, target, select, budget)
        survivors = infer(family, choices, observation)
        declared = set().union(*(mask[name] for name in survivors))
        methods[name] = measure(family, target, choices, test, observation, declared)

    if bank is not None:
        for presentation, choices in (
            ("roles", menu),
            ("amounts", menu),
            ("isolation", expanded),
        ):
            initial, probe_bill = ask(bank, family, choices, (), presentation, True)
            key = initial.get("probe")
            observation = (
                [(key, changed(choices[key], target))]
                if isinstance(key, str) and key in choices
                else []
            )
            final, patch_bill = ask(
                bank, family, choices, observation, presentation, False
            )
            declared = final.get("depends")
            valid = (
                isinstance(declared, list)
                and bool(declared)
                and all(isinstance(key, str) and key in roles for key in declared)
            )
            result = measure(
                family,
                target,
                choices,
                test,
                observation,
                set(declared) if valid else roles,
                (probe_bill, patch_bill),
            )
            result["valid_patch"] = valid
            methods["model_" + presentation] = result
    return {
        "family": family,
        "fold": fold,
        "target": target,
        "holdout_issuers": sorted(held),
        "menu_size": len(menu),
        "expanded_menu_size": len(expanded),
        "test": len(test),
        "changed_on_holdout": sum(changed(r, target) for r in test),
        "methods": methods,
    }


def aggregate(tracks):
    summary = {}
    for track in tracks:
        for name, result in track["methods"].items():
            stats = summary.setdefault(
                name,
                {
                    "tracks": 0,
                    "exact_dependencies": 0,
                    "replays": 0,
                    "isolated_replays": 0,
                    "identified": 0,
                    "unprotected": Counter(),
                    "union_guard": Counter(),
                    "numeric_guard": Counter(),
                },
            )
            stats["tracks"] += 1
            stats["exact_dependencies"] += result["correct_dependencies"]
            stats["identified"] += result["distinct_supports"] == 1
            stats["replays"] += result["replays"]
            stats["isolated_replays"] += result["isolated_replays"]
            for policy in ("unprotected", "union_guard", "numeric_guard"):
                stats[policy].update(result[policy])
    return summary


def run(live=False, model=True):
    rows = json.loads(source.OUT.read_text())["rows"]
    bank = (
        FlashBank(
            Campus(FLASH) if live else None,
            cache_path=ARCHIVE,
            label="sec_dependency_discovery",
            ordinary_limit=110,
        )
        if model
        else None
    )
    tracks = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = []
        for family, fold in product(source.FAMILIES, range(3)):
            for target in source.FORMULAS[family]:
                futures.append(pool.submit(evaluate, rows, family, fold, target, bank))
        tracks = [job.result() for job in futures]
    result = {"model": model, "tracks": tracks, "summary": aggregate(tracks)}
    OUT.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n")
    print(f"{len(tracks)} hidden recipe and issuer-fold combinations", flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--no-model", action="store_true")
    options = parser.parse_args()
    run(live=options.live, model=not options.no_model)
