"""Deploy the same learned receipt-scope verifier on held-out connectors."""

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import reduce
from itertools import combinations, product
from operator import or_

from benchmark import stable
from campus_api import Campus, FLASH
from native_route_bench import OUT as RESULTS
from scope_experiment import FlashBank
from scope_gate import ScopeGate, contradictory
import scope_transfer_tape as tape

OUT = RESULTS / "scope_transfer.json"
ARCHIVE = RESULTS / "scope_transfer_responses.jsonl"
VIEWS = ("typed", "raw", "swapped")
METHODS = (
    "source_only",
    "hard_transfer",
    "local",
    "deployment_weighted",
    "audit_transfer",
)
BUDGETS = (0, 1, 2, 3, 5, 8)


def projection(row, gate, view):
    origin, target = row["origin"], row["target"]
    if view == "swapped":
        origin, target = [
            {
                **item,
                "authorized_scope": item["build"],
                "build": item["authorized_scope"],
            }
            for item in (origin, target)
        ]
    return gate.compare(origin, target)


def limits(counts):
    overlap = contradictory(counts)
    return {
        "observationally_conflicting_patterns": len(overlap),
        "cases_in_conflicting_patterns": sum(sum(pair) for pair in overlap.values()),
        "minimum_errors_if_forced_to_decide": sum(
            min(pair) for pair in overlap.values()
        ),
        "valid_cases_in_conflicting_patterns": sum(
            pair[1] for pair in overlap.values()
        ),
    }


def full_rules(gate, cal, view):
    return gate.fit({(projection(row, gate, view), row["valid"]) for row in cal})


def smallest(options):
    if not options:
        return ()
    size = min(option.bit_count() for option in options)
    return tuple(rule for rule in options if rule.bit_count() == size)


def build_lanes(data, target_tool, view, *, fields=tape.FIELDS):
    fields = fields if view != "raw" else fields[:-1]
    gate = ScopeGate(fields)
    source = [
        row for row in data if row["tool"] != target_tool and row["split"] == "edit"
    ]
    local = [
        row for row in data if row["tool"] == target_tool and row["split"] == "edit"
    ]
    deployed = [
        row for row in data if row["tool"] == target_tool and row["split"] == "deploy"
    ]
    prior = smallest(full_rules(gate, source, "typed"))
    queue = [(projection(row, gate, view), row) for row in deployed]
    menus = defaultdict(list)
    for row in local:
        menus[projection(row, gate, view)].append(row)
    return gate, prior, queue, menus


def quality(queue, gate, rule):
    out = Counter(
        correct_publish=0,
        wrong_publish=0,
        withheld_valid=0,
        withheld_invalid=0,
        equal_amount_wrong_receipt=0,
    )
    strata = defaultdict(Counter)
    for change, row in queue:
        publish = gate.accepts(rule, change)
        outcome = (
            ("correct_publish" if row["valid"] else "wrong_publish")
            if publish
            else ("withheld_valid" if row["valid"] else "withheld_invalid")
        )
        out[outcome] += 1
        strata[row["layout"]][outcome] += 1
        if publish and row["value_only"] and not row["valid"]:
            out["equal_amount_wrong_receipt"] += 1
    return {**out, "by_layout": {kind: dict(counts) for kind, counts in strata.items()}}


def challenge(gate, prior, broader, patterns, signals):
    best, score = None, (0, 0, 0)
    for pattern in patterns:
        prior_can_accept = any(gate.accepts(rule, pattern) for rule in prior)
        prior_can_reject = any(not gate.accepts(rule, pattern) for rule in prior)
        if prior_can_accept == prior_can_reject:
            continue
        contradictions = sum(
            gate.accepts(rule, pattern) != prior_can_accept for rule in broader
        )
        if not contradictions:
            continue
        rank = (int(prior_can_accept), signals[pattern], contradictions)
        if rank > score:
            best, score = pattern, rank
    return best


def draw(gate, prior, queue, menus, method, budget, rotation):
    signals = Counter(change for change, _ in queue)
    patterns = tuple(sorted(menus, key=lambda m: stable(str(rotation), str(m))))
    seen, queries = [], []
    initial = prior if method in ("source_only", "hard_transfer") else gate.rules
    current = initial
    if method == "source_only":
        return seen, queries, current
    for read in range(budget):
        tested = {change for change, _ in seen}
        pending = [pattern for pattern in patterns if pattern not in tested]
        if not current or not pending:
            break
        probe = None
        if method in ("audit_transfer", "coverage_audit") and read == 0:
            probe = challenge(gate, prior, current, pending, signals)
        if probe is None and method in ("coverage", "coverage_audit"):
            probe = gate.next_coverage_query(current, pending, signals)
        if probe is None:
            probe = gate.next_query(
                current,
                pending,
                None if method in ("local", "hard_transfer") else signals,
            )
        if probe is None:
            break
        options = menus[probe]
        case = options[rotation % len(options)]
        seen.append((probe, case["valid"]))
        queries.append(
            {
                "changed": gate.names(probe),
                "valid": case["valid"],
                "layout": case["layout"],
                "subject": case["target"]["subject"],
            }
        )
        current = gate.fit(seen, initial)
    return seen, queries, current


def run_trial(gate, prior, queue, menus, method, budget, rotation):
    seen, probes, options = draw(gate, prior, queue, menus, method, budget, rotation)
    compiled = gate.compile(options)
    point = smallest(options)
    return {
        "method": method,
        "budget": budget,
        "rotation": rotation,
        "validation_reads": len(seen),
        "probes": probes,
        "candidates": len(options),
        "compatible_source": len(set(prior) & set(options)),
        "compiled_rule": gate.names(compiled) if compiled is not None else None,
        "point": quality(queue, gate, point[0] if point else None),
        "verified": quality(queue, gate, compiled),
    }


def model_rule(bank, gate, seen, prior, opaque):
    fields = (
        ["f_" + stable("held-out-role", name)[:5] for name in gate.fields]
        if opaque
        else list(gate.fields)
    )
    name_of = dict(zip(gate.fields, fields, strict=True))
    visible = {
        "fields": fields,
        "candidate_from_other_connector": [
            name_of[name] for name in gate.names(prior[0])
        ]
        if prior
        else [],
        "replays": [
            {
                "different_fields": [name_of[n] for n in gate.names(change)],
                "valid": valid,
            }
            for change, valid in seen
        ],
    }
    reply = bank.get(
        "Edit an evidence gate to decide whether an existing certified receipt can be reused for another request. "
        "The gate is a conjunction: a receipt is approved only if every selected field agrees with the target. "
        "A valid replay shows none of those differences can be required. A rejected replay must have at least one required difference. "
        "The previous rule came from another connector and may omit a dependency. Prefer the smallest rule that explains the available replays. "
        "If the observations cannot be represented by any conjunction over the listed fields, withhold and ask for stronger evidence. "
        'Return one JSON object with key "required". Its value is an array of required field names, or null if the representation is insufficient.'
        + "\n"
        + json.dumps(visible, sort_keys=True, separators=(",", ":"))
    )
    txt = (reply["text"] or "").strip()
    fence = chr(96) * 3
    if txt.startswith(fence) and txt.endswith(fence):
        txt = txt.split("\n", 1)[-1].rsplit(fence, 1)[0].strip()
    try:
        parsed = json.loads(txt)
    except json.JSONDecodeError:
        parsed = None
    chosen = (
        parsed.get("required")
        if isinstance(parsed, dict) and set(parsed) == {"required"}
        else None
    )
    if not isinstance(chosen, list) or any(
        type(x) is not str or x not in fields for x in chosen
    ):
        return None, reply["billing_id"]
    invoked = {n for n in gate.fields if name_of[n] in chosen}
    return gate.mask(invoked), reply["billing_id"]


def visible_pair(row, fields):
    origin, target = row["origin"], row["target"]
    return (
        tuple(origin[name] for name in fields),
        tuple(target[name] for name in fields),
        origin["amount"],
    )


def refine_projection(
    rows, tool, budget, rotation, *, fields=tape.FIELDS, bundle=2,
    unchanged_only=False, coverage=False,
):
    """Challenge a raw projection before asking the adapter for the missing binding."""
    raw = ScopeGate(fields[:-1])
    typed = ScopeGate(fields)
    local = [r for r in rows if r["tool"] == tool and r["split"] == "edit"]
    deployed = [r for r in rows if r["tool"] == tool and r["split"] == "deploy"]
    matched = defaultdict(list)
    for row in local:
        if not unchanged_only or projection(row, raw, "raw") == 0:
            matched[visible_pair(row, raw.fields)].append(row)
    groups = [group for group in matched.values() if len(group) >= bundle]
    groups.sort(
        key=lambda cases: stable(
            str(rotation), json.dumps(visible_pair(cases[0], raw.fields))
        )
    )
    probes = groups[0][:bundle] if groups and budget >= bundle else []
    observations = [(projection(row, raw, "raw"), row["valid"]) for row in probes]
    conflict = bool(contradictory(observations))
    opened = conflict and budget > len(probes)
    gate, view = (typed, "typed") if opened else (raw, "raw")
    query = [(projection(row, gate, view), row["valid"]) for row in probes]
    rows_under_test = [(projection(row, gate, view), row) for row in deployed]
    menu = {}
    for row in local:
        menu.setdefault(projection(row, gate, view), row)
    remaining = budget - len(probes) - int(opened)
    rules = gate.fit(query)
    signals = Counter(change for change, _ in rows_under_test)
    for _ in range(remaining):
        pending = sorted(set(menu) - {changed for changed, _ in query})
        select = gate.next_coverage_query if coverage else gate.next_query
        choice = select(rules, pending, signals)
        if choice is None:
            break
        query.append((choice, menu[choice]["valid"]))
        rules = gate.fit(query)
    return {
        "budget": budget,
        "rotation": rotation,
        "validation_reads": len(query),
        "projection_changes": int(opened),
        "contradiction_found": conflict,
        "same_visible_pair": bool(probes),
        "probe_layout": [row["layout"] for row in probes],
        "compiled": quality(rows_under_test, gate, gate.compile(rules)),
    }


def run_model(lane, bank, opaque, rotation, method, budget):
    gate, prior, queue, menus = lane
    seen, probes, options = draw(gate, prior, queue, menus, method, budget, rotation)
    rule, bill = model_rule(bank, gate, seen, prior, opaque)
    return {
        "presentation": "opaque" if opaque else "named",
        "budget": budget,
        "rotation": rotation,
        "method": method,
        "probes": probes,
        "billing_id": bill,
        "proposed_rule": gate.names(rule) if rule is not None else None,
        "raw": quality(queue, gate, rule),
        "compiled": quality(queue, gate, gate.compile(options)),
        "accepted_by_evidence": rule in options,
    }


def minimum_certificate(gate, queue, menus, require_identification):
    """Find the smallest retrospective set of labels sufficient on the scored queue."""
    targets = {(change, row["valid"]) for change, row in queue}
    if not gate.fit(targets):
        return None
    competing = tuple(
        rule
        for rule in gate.rules
        if any(
            gate.accepts(rule, change) != valid
            for change, valid in targets
            if valid or require_identification
        )
    )
    universe = (1 << len(competing)) - 1
    options = {}
    for change, cases in menus.items():
        labels = {case["valid"] for case in cases}
        if len(labels) != 1:
            raise ValueError(
                "An identified projection has contradictory calibration labels"
            )
        valid = labels.pop()
        cover = sum(
            1 << index
            for index, rule in enumerate(competing)
            if gate.accepts(rule, change) != valid
        )
        if cover:
            options.setdefault(cover, (change, valid))
    # If a probe excludes a subset of another available probe's rivals, it cannot
    # lower the optimum when all validation reads cost the same.
    maximal = tuple(
        a for a in options if not any(a != b and a & b == a for b in options)
    )
    if reduce(or_, maximal, 0) != universe:
        return None
    for k in range(len(maximal) + 1):
        for picked in combinations(maximal, k):
            if reduce(or_, picked, 0) == universe:
                return [
                    {"changed": gate.names(options[m][0]), "valid": options[m][1]}
                    for m in picked
                ]
    return None


def run(live=False, model=True, workers=1):
    rows = json.loads(tape.OUT.read_text())["rows"]
    results, lanes = {}, {}
    for tool, view in product(("filing", "market"), VIEWS):
        lane = build_lanes(rows, tool, view)
        gate, prior, queue, menus = lane
        key = f"{tool}/{view}"
        lanes[key] = lane
        ideal = gate.fit({(change, row["valid"]) for change, row in queue})
        results[key] = {
            "fields": gate.fields,
            "deployment_count": len(queue),
            "source_rules": [gate.names(rule) for rule in prior],
            "deployment_compatible_rules": [gate.names(rule) for rule in ideal],
            "limits": limits(Counter((m, r["valid"]) for m, r in queue)),
            "minimum_full_coverage_certificate": minimum_certificate(
                gate, queue, menus, False
            ),
            "minimum_full_identification_certificate": minimum_certificate(
                gate, queue, menus, True
            ),
            "trials": [
                run_trial(*lane, method, budget, rotation)
                for method, budget, rotation in product(METHODS, BUDGETS, range(4))
            ],
        }
        if view == "raw":
            results[key]["refinement"] = [
                refine_projection(rows, tool, budget, rotation)
                for budget, rotation in product((2, 3, 5, 7, 9), range(4))
            ]
    if model:
        bank = FlashBank(
            Campus(FLASH) if live else None,
            cache_path=ARCHIVE,
            label="scope_transfer",
            ordinary_limit=140,
        )
        tasks = tuple(
            product(
                ("filing/typed", "market/typed", "filing/swapped", "filing/raw"),
                (False, True),
                range(3),
                ("local", "audit_transfer"),
                (1, 3),
            )
        )

        def execute(spec):
            key, opaque, rotation, method, budget = spec
            return key, run_model(lanes[key], bank, opaque, rotation, method, budget)

        with ThreadPoolExecutor(max_workers=workers) as pool:
            for key, row in pool.map(execute, tasks):
                results[key].setdefault("model", []).append(row)
    OUT.write_text(json.dumps(results, sort_keys=True, indent=2) + "\n")
    print(len(rows), "comparisons across", len(results), "projections", flush=True)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--protocol-only", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    run(args.live, not args.protocol_only, args.workers)
