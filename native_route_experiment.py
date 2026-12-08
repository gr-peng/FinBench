"""Budgeted policy discovery followed by a whole read-only SQL repair."""

import argparse
import concurrent.futures
import json
import math
import random
import statistics
from collections import Counter, defaultdict
from functools import lru_cache

from benchmark import stable
from campus_api import FLASH, Campus, cost
from editors import parse
from native_route_bench import (
    COLUMNS,
    FORM_RULE,
    OUT,
    SEED_SQL,
    Query,
    build,
    compile_connector,
    evaluate,
    valid_date,
    clock_value,
)
from scope_bench import save_jsonl
from scope_experiment import FlashBank

METHODS = (
    "seed",
    "incident_only",
    "global",
    "random",
    "active_compile",
    "upper_bound",
    "flash_blind",
    "flash_passive",
    "flash_active",
    "flash_same_evidence",
    "flash_checked",
    "flash_free",
    "flash_joined",
    "flash_factored",
    "flat_compile",
    "flash_certified",
    "flash_two_stage",
    "named_compile",
    "flash_two_stage_plain",
)

PROMPT = """Repair a deployed SEC query connector. The public SEC rows are authentic.
Three caller paths use the same SQL but can have different application contracts. For each route
the answer is whether one specific date is on or before cutoff: report_date, accepted_local_date,
or filing_date. The right field for a route can only be learned from authoritative receipts.
The incident already gives authoritative receipts for one route. Other routes may need distinct
fields. Preserve existing behavior where the evidence leaves uncertainty.
You can replace the full body of the connector with one read-only SQLite SELECT. The table is
filings(accession, report_date, accepted_local_date, filing_date, form). The runtime binds
:accession, :route and :cutoff. Return integer 0 or 1 for the requested accession, no row for
unknown accessions. ISO dates compare as text. A CASE expression may use :route.
If you have a replay call left, you can request one offered probe ID. A probe returns ONE
authoritative binary result for its listed route, accession and cutoff. Choose observations
that distinguish hypotheses given the visible dates.
Return ONLY a JSON object: {"probe":"the offered ID"} or {"sql":"SELECT ..."}.
If remaining_probes is zero return the SQL object.
"""


def spaces(fixture):
    hypotheses = fixture.hypotheses()
    predictions = {
        q.name: tuple(q.result(fixture.contract(h)) for h in hypotheses) for q in fixture.probes
    }
    return hypotheses, predictions


def distribution(mask, signature):
    return tuple(i for i in mask if signature[i] == 0), tuple(i for i in mask if signature[i] == 1)


def probe_steps(fixture, world, budget, method):
    hypotheses, predictions = spaces(fixture)
    remaining = tuple(range(len(hypotheses)))
    visited = []
    evidence = []
    for _ in range(budget):
        if len(remaining) == 1:
            break
        available = [q for q in fixture.probes if q.name not in visited]
        if method == "random":
            selected = min(available, key=lambda q: stable(fixture.id, "random", q.name))
        else:

            def entropy(q):
                s = distribution(remaining, predictions[q.name])
                return -sum(
                    (len(b) / len(remaining)) * math.log2(len(b) / len(remaining)) for b in s if b
                )

            selected = max(available, key=entropy)
        observed = world.receipt(selected)
        evidence.append(observed)
        visited.append(selected.name)
        remaining = tuple(
            i for i in remaining if predictions[selected.name][i] == observed["expected"]
        )
    return evidence, tuple(hypotheses[i] for i in remaining)


def optimal_curve(fixture, maximum=4):
    """Compute the exact finite-observation upper bound for this actual replay menu."""
    hypotheses, reference = spaces(fixture)
    signatures = tuple(sorted(set(reference.values())))

    @lru_cache
    def best(mask, budget):
        if not budget or len(mask) == 1:
            return 1
        # Repeating a previously revealed signature has zero gain in the posterior.
        splits = [distribution(mask, signature) for signature in signatures]
        return max([1, *(best(a, budget - 1) + best(b, budget - 1) for a, b in splits if a and b)])

    return [best(tuple(range(len(hypotheses))), i) for i in range(maximum + 1)]


def retain(fixture, candidates):
    """Largest posterior agreement, then prefer smaller edits on a tie."""
    votes = [Counter(v) for v in zip(*candidates, strict=True)]
    return tuple(
        max(fixture.options, key=lambda column: (counts[column], column == "filing_date"))
        for counts in votes
    )


def free_query(fixture, reply):
    if not isinstance(reply, dict) or set(reply) != {"route", "accession", "cutoff"}:
        raise ValueError("A replay needs route, accession and cutoff")
    rows = {r["accession"]: r for r in fixture.examples}
    if (
        reply["route"] not in fixture.routes
        or reply["accession"] not in rows
        or not valid_date(reply["cutoff"])
    ):
        raise ValueError("Replay is outside the accessible rows, routes, or ISO dates")
    name = stable("free-replay", reply["route"], reply["accession"], reply["cutoff"])[:16]
    return Query(name, reply["route"], rows[reply["accession"]], reply["cutoff"])


def query_from_receipt(fixture, evidence):
    options = {q.name: q for q in fixture.probes}
    name = evidence["probe"]
    if name in options:
        return options[name]
    q = free_query(fixture, {k: evidence[k] for k in ("route", "accession", "cutoff")})
    if q.name != name:
        raise ValueError("Receipt ID disagrees with its constructed query")
    return q


def joined_evidence(fixture, evidence):
    dates = {row["accession"]: row for row in fixture.examples}
    return [
        {
            "route": row["route"],
            "cutoff": row["cutoff"],
            "observed": row["expected"],
            "predicted": {
                column: int(clock_value(dates[row["accession"]], column) <= row["cutoff"])
                for column in fixture.options
            },
        }
        for row in (*fixture.public()["observed_incident"], *evidence)
    ]


def ask(bank, fixture, evidence, budget, rejected=None, free=False, joined=False, factored=False):
    context = {
        "remaining_probes": budget,
        "task": fixture.public(),
        "received_replays": evidence,
    }
    prompt = PROMPT
    if fixture.phase == "form_unannounced":
        prompt = prompt.replace(
            "The right field for a route can only be learned from authoritative receipts.",
            "Some routes select a different date depending on the form. Infer any needed branch from receipts.",
        )
    elif FORM_RULE in fixture.options:
        prompt = prompt.replace(
            "The right field for a route can only be learned from authoritative receipts.",
            "Some routes can instead use accepted_local_date for 8-K and 8-K/A and filing_date for other forms. "
            "Call this option accepted_for_current_else_filing. Learn the rule from authoritative receipts.",
        )
    if joined or factored:
        context["joined_receipts"] = joined_evidence(fixture, evidence)
        prompt += "\nFor every route, reconcile the observed bit with the predicted bits in joined_receipts before committing."
    if factored:
        prompt += """\nReturn a JSON object with exactly one key named columns, instead of writing the SQL.
Its value must be an object mapping every route ID to one of the three date columns.
For still-ambiguous routes prefer the deployed filing_date if it is consistent."""
        if fixture.phase == "form_unannounced":
            prompt += (
                " For a branch encode form:current_column:periodic_column "
                "with exact SQLite field names. 8-K and 8-K/A are current forms."
            )
        elif FORM_RULE in fixture.options:
            prompt = prompt.replace(
                "one of the three date columns", "one of the listed route rules"
            )
    if free:
        del context["task"]["available_diagnostics"]
        prompt = (
            prompt.split("If you have a replay call left")[0]
            + """Each replay may use any
accessible raw row in the task, a route from connector_paths, and any ISO date.
There is no predefined probe menu. Reply with exactly one JSON object:
{"replay":{"route":"...", "accession":"...", "cutoff":"YYYY-MM-DD"}}
or {"sql":"SELECT ..."} when ready. With zero remaining_probes return the SQL object.
"""
        )
    if rejected is not None:
        context["SQL_execution_feedback"] = rejected
    result = bank.get(prompt + "\n" + json.dumps(context, sort_keys=True))
    try:
        reply = parse(result["text"])
        if not isinstance(reply, dict) or len(reply) != 1:
            raise ValueError("Return exactly one key")
        key, value = next(iter(reply.items()))
        if key == "columns" and factored:
            if (
                not isinstance(value, dict)
                or set(value) != set(fixture.routes)
                or any(column not in fixture.options for column in value.values())
            ):
                raise ValueError("Return one valid date column for every route")
            sql = compile_connector(fixture, tuple(value[r] for r in fixture.routes))
            return {"sql": sql, "columns": value}, result["key"], None
        if factored:
            raise ValueError("Expected a route-to-column mapping")
        if key == "replay" and free:
            q = free_query(fixture, value)
            if not budget or q.name in {r["probe"] for r in evidence}:
                raise ValueError("Repeated or over-budget replay")
            return reply, result["key"], None
        if (
            not isinstance(value, str)
            or not value.strip()
            or key not in ({"sql"} if free else {"probe", "sql"})
        ):
            raise ValueError("Unrecognized model action")
        if key == "probe" and (
            not budget
            or value not in {q.name for q in fixture.probes}
            or value in {r["probe"] for r in evidence}
        ):
            raise ValueError("Unavailable, repeated, or over-budget diagnostic")
        return reply, result["key"], None
    except (TypeError, ValueError) as failure:
        return {"sql": SEED_SQL}, result["key"], str(failure)


def check_evidence(fixture, sql, evidence):
    from native_route_bench import Sandbox
    from contextlib import closing

    with closing(Sandbox(fixture.examples)) as runner:
        failures = []
        for row in (*fixture.public()["observed_incident"], *evidence):
            params = {k: row[k] for k in ("route", "accession", "cutoff")}
            actual, error = runner.query(sql, params)
            if actual != row["expected"] or error:
                failures.append(
                    {**params, "expected": row["expected"], "actual": actual, "error": error}
                )
        return failures


def implied_receipts(fixture, states, received):
    """Construct tests whose reference answers follow from every surviving contract."""
    already = {(r["route"], r["accession"], r["cutoff"]) for r in received}
    results = []
    for route in fixture.routes:
        for row in fixture.examples:
            for cutoff in sorted({row[column] for column in COLUMNS}):
                if (route, row["accession"], cutoff) in already:
                    continue
                q = free_query(
                    fixture, {"route": route, "accession": row["accession"], "cutoff": cutoff}
                )
                answers = {q.result(fixture.contract(h)) for h in states}
                if len(answers) == 1:
                    results.append({**q.public(), "expected": answers.pop()})
    return results


def render_sql(
    bank, mapping, plain=False, include_form_example=True, include_deployed_example=True,
    context_control=None,
):
    prompt = """Write one read-only SQLite SELECT implementing the supplied mapping exactly.
filings(accession, report_date, accepted_local_date, filing_date, form).
Bind :route, :accession and :cutoff. Return whether the mapped date is <= cutoff.
Use one integer eligibility cell for the selected accession and no row for a missing accession.
The rule accepted_for_current_else_filing uses accepted_local_date for 8-K and 8-K/A,
filing_date for other forms. Return ONLY JSON {"sql":"SELECT ..."}.
"""
    payload = {"inferred_route_mapping": mapping, "deployed_base_query": SEED_SQL}
    if plain:
        include_form_example = include_deployed_example = False
    if not include_form_example:
        if all(rule in COLUMNS for rule in mapping.values()):
            prompt = (
                prompt.split("The rule accepted_for_current_else_filing")[0]
                + 'Return ONLY JSON {"sql":"SELECT ..."}.\n'
            )
    if not include_deployed_example:
        payload = {"inferred_route_mapping": mapping}
    if context_control == "neutral":
        prompt += ("Use the exact opaque route identifiers supplied below. The input is a single "
                   "bound route per invocation. Use ordinary scalar expressions and either SQL "
                   "capitalization style.\n")
    elif context_control == "scoped":
        prompt += ("The form rule above only applies to a map value literally named "
                   "accepted_for_current_else_filing. A route mapped to a date column must compare "
                   "that column directly, independently of the form.\n")
    result = bank.get(prompt + "\n" + json.dumps(payload, sort_keys=True))
    try:
        parsed = parse(result["text"])
        if set(parsed) != {"sql"} or not isinstance(parsed["sql"], str):
            raise ValueError("Invalid SQL artifact")
        return parsed["sql"], result["key"], None
    except (TypeError, ValueError, KeyError):
        return SEED_SQL, result["key"], "Unable to render inferred mapping"


def solve(world, budget, method, bank=None):
    f = world.fixture
    evidence, calls, invalid = [], [], []
    verification = {"implicit_checks": 0, "invalidated": 0, "fallback": False}
    posterior = f.hypotheses()
    if method in {
        "random",
        "flash_passive",
        "active_compile",
        "flash_same_evidence",
        "flash_checked",
        "flash_joined",
        "flash_factored",
        "flash_certified",
        "flat_compile",
        "flash_two_stage",
        "flash_two_stage_plain",
        "named_compile",
    }:
        mode = "random" if method in {"random", "flash_passive"} else "entropy"
        evidence, posterior = probe_steps(f, world, budget, mode)
    if not method.startswith("flash_"):
        compiled = {
            "seed": ("filing_date",) * len(f.routes),
            "global": ("accepted_local_date",) * len(f.routes),
            "upper_bound": world.hypothesis,
        }.get(method, retain(f, posterior))
        if method in ("flat_compile", "named_compile"):
            observed = [*f.public()["observed_incident"], *evidence]
            date_rows = {row["accession"]: row for row in f.examples}
            allowed_rules = COLUMNS if method == "flat_compile" else (*COLUMNS, FORM_RULE)
            compiled = tuple(
                max(
                    allowed_rules,
                    key=lambda rule: (
                        sum(
                            int(clock_value(date_rows[r["accession"]], rule) <= r["cutoff"])
                            == r["expected"]
                            for r in observed
                            if r["route"] == route
                        ),
                        rule == "filing_date",
                    ),
                )
                for route in f.routes
            )
        sql = compile_connector(f, compiled) if method != "seed" else SEED_SQL
    else:
        free = method == "flash_free"
        allowed = budget if method in {"flash_active", "flash_free"} else 0
        while True:
            picked, call, error = ask(
                bank,
                f,
                evidence,
                allowed,
                free=free,
                joined=method in {"flash_joined", "flash_certified"},
                factored=method in {"flash_factored", "flash_two_stage", "flash_two_stage_plain"},
            )
            calls.append(call)
            if error:
                invalid.append(error)
            if "sql" in picked:
                sql = picked["sql"]
                break
            q = (
                free_query(f, picked["replay"])
                if free
                else next(q for q in f.probes if q.name == picked["probe"])
            )
            evidence.append(world.receipt(q))
            allowed -= 1
        if method == "flash_checked":
            failures = check_evidence(f, sql, evidence)
            if failures:
                result, call, error = ask(bank, f, evidence, 0, failures)
                calls.append(call)
                sql = result["sql"]
                if error:
                    invalid.append(error)
        if method in {"flash_two_stage", "flash_two_stage_plain"} and "columns" in picked:
            sql, call, error = render_sql(
                bank, picked["columns"], plain=method == "flash_two_stage_plain"
            )
            calls.append(call)
            if error:
                invalid.append(error)
        replays = [(query_from_receipt(f, r), r["expected"]) for r in evidence]
        posterior = tuple(
            h
            for h in f.hypotheses()
            if all(q.result(f.contract(h)) == expected for q, expected in replays)
        )
        if method == "flash_certified":
            implied = implied_receipts(f, posterior, evidence)
            verification["implicit_checks"] = len(implied)
            failures = check_evidence(f, sql, [*evidence, *implied])
            verification["invalidated"] += len(failures)
            if failures:
                result, call, error = ask(
                    bank,
                    f,
                    evidence,
                    0,
                    joined=True,
                    rejected={"candidate_under_review": sql, "violated_replays": failures[:6]},
                )
                calls.append(call)
                sql = result["sql"]
                if error:
                    invalid.append(error)
                if check_evidence(f, sql, [*evidence, *implied]):
                    sql = compile_connector(f, retain(f, posterior))
                    verification["fallback"] = True
    return {
        "fixture": f.id,
        "world": world.id,
        "method": method,
        "budget": budget,
        "receipts": evidence,
        "remaining_hypotheses": len(posterior),
        "model_calls": calls,
        "model_receipt_ids": [
            bank.entries[key]["billing_id"]
            for key in calls
            if hasattr(bank, "entries") and key in bank.entries
        ],
        "parse_errors": invalid,
        "sql": sql,
        "known_failures": check_evidence(f, sql, evidence),
        "verification": verification,
        **evaluate(world, sql),
    }


def run(phase, count, budgets, methods, bank, workers):
    OUT.mkdir(exist_ok=True)
    fixtures = build(phase, count)
    for budget in budgets:
        if not 0 <= budget <= (8 if phase == "form_unannounced" else 4):
            raise ValueError("Replay budget exceeds the supported depth")
        for method in methods:
            pending = [(w, budget, method, bank) for f in fixtures for w in f.worlds()]
            executor = concurrent.futures.ThreadPoolExecutor(max_workers=workers)
            try:
                trials = list(executor.map(lambda p: solve(*p), pending))
            finally:
                executor.shutdown(cancel_futures=True)
            save_jsonl(OUT / f"run.{phase}.{count}.{budget}.{method}.jsonl", trials)
            print(
                phase, budget, method, sum(r["exact"] for r in trials), "/", len(trials), flush=True
            )


def summarize():
    results = {}
    grouped = {}
    for path in sorted(OUT.glob("run.*.jsonl")):
        _, phase, size, budget, method, _ = path.name.split(".")
        truth = {w.id: w for f in build(phase, int(size)) for w in f.worlds()}
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        if {r["world"] for r in rows} != set(truth) or len(rows) != len(truth):
            raise ValueError(f"Incomplete or duplicate worlds in {path.name}")
        evidence_cost = sum(len(r["receipts"]) for r in rows)
        for r in rows:
            world = truth[r["world"]]
            if any(v != r[k] for k, v in evaluate(world, r["sql"]).items()):
                raise ValueError("Saved SQL disagrees with recorded answer")
            assert len({x["probe"] for x in r["receipts"]}) == len(r["receipts"]) <= int(budget)
            assert all(
                world.receipt(query_from_receipt(world.fixture, x)) == x for x in r["receipts"]
            )
        metrics = {
            k: sum(r[k] for r in rows)
            for k in (
                "exact",
                "total",
                "correct",
                "repaired",
                "regressed",
                "errors",
                "boundary_total",
                "boundary_correct",
                "routes_correct",
            )
        }
        result = {
            **metrics,
            "worlds": len(rows),
            "probes": evidence_cost,
            "parse_errors": sum(len(r["parse_errors"]) for r in rows),
            "model_calls": sum(len(r["model_calls"]) for r in rows),
            "proven_receipts_violated": sum(bool(r["known_failures"]) for r in rows),
            "identified_worlds": sum(r["remaining_hypotheses"] == 1 for r in rows),
            "identified_wrong_or_invalid": sum(
                r["remaining_hypotheses"] == 1 and not r["exact"] for r in rows
            ),
            "identified_visible_violation": sum(
                r["remaining_hypotheses"] == 1 and bool(r["known_failures"]) for r in rows
            ),
            "gate_fallbacks": sum(r.get("verification", {}).get("fallback", False) for r in rows),
        }
        key = f"{phase}/{size}/{budget}/{method}"
        results[key] = result
        grouped[key] = {r["world"]: (r["fixture"], r["exact"]) for r in rows}
    fixtures = build("holdout", 12)
    cohort = defaultdict(set)
    for phase in ("dev", "holdout"):
        for f in build(phase, 4 if phase == "dev" else 12):
            cohort[phase + "_probe"].update(row["accession"] for row in f.examples)
            cohort[phase + "_eval"].update(row["accession"] for row in f.targets)
    assert sum(map(len, cohort.values())) == len(set.union(*cohort.values()))
    dev_issuers = {r["firm"] for f in build("dev", 4) for r in f.targets}
    independent_issuers = {r["firm"] for f in build("issuer_holdout", 6) for r in f.targets}
    assert not dev_issuers.intersection(independent_issuers)
    report = {
        "runs": results,
        "holdout_bounds": {f.id: optimal_curve(f) for f in fixtures},
        "form_shift_bounds": {f.id: optimal_curve(f) for f in build("form_shift", 6)},
        "unannounced_form_bounds": {
            f.id: optimal_curve(f, 8) for f in build("form_unannounced", 4)
        },
        "cohort_accessions": {k: len(v) for k, v in cohort.items()},
        "independent_eval_issuers": sorted(independent_issuers),
        "paired_effects": paired_effects(grouped),
    }
    banks = sorted(OUT.glob("completions*.jsonl"))
    if banks:
        completions = {
            r["billing_id"]: r
            for bank_path in banks
            for r in map(json.loads, bank_path.read_text().splitlines())
        }
        grouped_requests = defaultdict(set)
        for row in completions.values():
            grouped_requests[row["key"]].add(row["text"])
        usage = [x["usage"] for x in completions.values()]
        inputs = sum(x["prompt_tokens"] for x in usage)
        outputs = sum(x["completion_tokens"] for x in usage)
        report["native_route_meter"] = {
            "archived_requests": len(completions),
            "prompt_tokens": inputs,
            "completion_tokens": outputs,
            "estimated_rmb": round(cost(inputs, outputs, FLASH), 6),
            "duplicate_prompt_responses": len(completions) - len(grouped_requests),
            "different_outputs_on_same_prompt": sum(len(v) > 1 for v in grouped_requests.values()),
        }
    (OUT / "summary.json").write_text(json.dumps(report, sort_keys=True, indent=2) + "\n")


def paired_effects(grouped):
    result = {}
    for phase, size in (("holdout", 12), ("form_shift", 6)):
        for budget in (2, 4):
            for control, treatment in (
                ("flash_passive", "flash_active"),
                ("flash_active", "flash_free"),
                ("flash_same_evidence", "flash_joined"),
                ("flash_joined", "flash_factored"),
                ("flash_factored", "flash_two_stage"),
                ("flash_two_stage", "flash_two_stage_plain"),
                ("flat_compile", "active_compile"),
            ):
                prefix = f"{phase}/{size}/{budget}/"
                if prefix + control not in grouped or prefix + treatment not in grouped:
                    continue
                left, right = grouped[prefix + control], grouped[prefix + treatment]
                groups = defaultdict(list)
                for key in sorted(left):
                    fixture, baseline = left[key]
                    other, actual = right[key]
                    assert fixture == other
                    groups[fixture].append(actual - baseline)
                effects = [statistics.mean(group) for group in groups.values()]
                rng = random.Random(58221)
                boot = sorted(
                    statistics.mean(rng.choices(effects, k=len(effects))) for _ in range(3000)
                )
                result[prefix + treatment + "_minus_" + control] = {
                    "delta": statistics.mean(effects),
                    "cluster_95": [boot[74], boot[2924]],
                    "fixtures": len(effects),
                }
    return result


def replay_all():
    banks = {}
    count = 0
    for path in sorted(OUT.glob("run.*.jsonl")):
        _, phase, size, budget, method, _ = path.name.split(".")
        stack = ("completions.jsonl",)
        if phase == "form_shift" or method in {
            "flash_certified",
            "flash_two_stage",
            "flash_two_stage_plain",
        }:
            stack += ("completions_followup.jsonl",)
        if method == "flash_two_stage_plain":
            stack += ("completions_render.jsonl",)
        if phase == "issuer_holdout":
            stack += ("completions_issuer.jsonl",)
        if method.startswith("flash_") and stack not in banks:
            response_bank = FlashBank(None, cache_path=OUT / stack[-1], label="native_route")
            response_bank.entries = {
                r["key"]: r
                for name in stack
                if (OUT / name).exists()
                for r in map(json.loads, (OUT / name).read_text().splitlines())
            }
            banks[stack] = response_bank
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        worlds = {w.id: w for f in build(phase, int(size)) for w in f.worlds()}
        for row in rows:
            actual = solve(worlds[row["world"]], int(budget), method, banks.get(stack))
            for field in ("sql", "receipts", "exact", "correct", "regressed", "repaired"):
                if actual[field] != row[field]:
                    raise ValueError(f"{path.name}, {row['world']}, replay mismatch in {field}")
            count += 1
    if not count:
        raise FileNotFoundError("Missing completed native-route artifacts")
    print(
        f"Replayed {count} native-route trials against their original response archives.",
        flush=True,
    )
    summarize()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--summary", action="store_true")
    parser.add_argument("--replay", action="store_true")
    parser.add_argument(
        "--phase",
        choices=("dev", "holdout", "form_shift", "form_unannounced", "issuer_holdout"),
        default="dev",
    )
    parser.add_argument("--count", type=int, default=4)
    parser.add_argument("--budgets", type=int, nargs="+", default=(0, 1, 2, 3, 4))
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS[:6])
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.summary:
        summarize()
    elif args.replay:
        replay_all()
    else:
        OUT.mkdir(exist_ok=True)
        bank = (
            FlashBank(
                Campus(FLASH) if args.live else None,
                cache_path=OUT / "completions.jsonl",
                label="native_route",
            )
            if any(m.startswith("flash_") for m in args.methods)
            else None
        )
        run(args.phase, args.count, args.budgets, args.methods, bank, args.workers)
