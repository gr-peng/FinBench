"""Let the model design and explain a native CAGR counterexample without a formula menu."""

import argparse
import asyncio
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal, DecimalException, localcontext
from itertools import product

import sec_growth_invariance as native
from benchmark import stable
from campus_api import Campus, FLASH
from native_route_bench import OUT as RESULTS
from scope_evidence_discovery import decode_payload
from scope_experiment import FlashBank

OUT = RESULTS / "sec_growth_invariant_agent.json"
ARCHIVE = RESULTS / "sec_growth_invariant_agent_responses.jsonl"
VARIABLES = {"old", "new", "start_year", "end_year", "rows"}
BINARY = {"add", "sub", "mul", "div", "pow"}


def lawful(tree, depth=0, variables=VARIABLES):
    if isinstance(tree, str):
        return tree in variables
    if type(tree) is int:
        return abs(tree) <= 1000
    return (
        depth < 8
        and isinstance(tree, list)
        and len(tree) == 3
        and isinstance(tree[0], str)
        and tree[0] in BINARY
        and lawful(tree[1], depth + 1, variables)
        and lawful(tree[2], depth + 1, variables)
    )


def execute(tree, variables):
    if isinstance(tree, str):
        return Decimal(variables[tree])
    if type(tree) is int:
        return Decimal(tree)
    op, left, right = tree
    a, b = execute(left, variables), execute(right, variables)
    if op == "add":
        return a + b
    if op == "sub":
        return a - b
    if op == "mul":
        return a * b
    if op == "div":
        return a / b
    if a <= 0 or abs(b) > 8:
        raise ArithmeticError("Power outside the supported numerical range")
    return (a.ln() * b).exp()


def output(tree, record):
    if not lawful(tree):
        return None
    variables = {
        "old": record["endpoints"][0]["value"],
        "new": record["endpoints"][1]["value"],
        "start_year": int(record["years"][0]),
        "end_year": int(record["years"][-1]),
        "rows": len(record["years"]),
    }
    try:
        with localcontext() as context:
            context.prec = 52
            context.Emax = 100
            context.Emin = -100
            value = execute(tree, variables)
            if value.is_finite() and abs(value) <= 1_000_000:
                return f"{value:.1f}%"
    except (ArithmeticError, DecimalException):
        pass
    return None


def context(rows, revision, fold):
    cohort = [row for row in rows if row["revision"] == revision]
    issuers = sorted({row["issuer"] for row in cohort})
    held = {issuer for i, issuer in enumerate(issuers) if i % 3 == fold}
    representatives = {}
    for row in sorted(cohort, key=lambda r: stable(r["issuer"], r["full"]["years"][0])):
        if row["issuer"] not in held:
            representatives.setdefault(row["issuer"], row)
    menu = {f"s{i}": row for i, row in enumerate(list(representatives.values())[:3])}
    test = [row for row in cohort if row["issuer"] in held]
    return menu, test


def public_series(menu):
    return {
        key: {
            "issuer": row["issuer"],
            "values": [
                [year, native.years_for(row["issuer"])[year]["val"]]
                for year in row["full"]["years"]
            ],
        }
        for key, row in menu.items()
    }


def public_result(key, record, include_trace):
    doc = {
        "series": key,
        "returned_years": record["years"],
        "cagr": record["cagr"],
        "ending_values": [r["value"] for r in record["endpoints"]],
    }
    if include_trace:
        doc["tool_reporting_span"] = record["reported_years"]
    return doc


def ask(bank, menu, observed, include_trace, mode, budget):
    state = {
        "archive": public_series(menu),
        "observations": [
            public_result(key, record, include_trace) for key, record in observed
        ],
        "remaining_native_replays": budget,
    }
    prompt = (
        "Maintain a black-box calculator reporting annual compound growth in percentage points "
        "over a fiscal interval. The source code is unavailable. An input can be any subset "
        "of two or more listed fiscal years from one archived issuer series. The available "
        "output field is CAGR; null means the tool did not emit it. Find a diagnostic replay "
        "and propose executable rules. The replica must match the tool, and the release rule "
        "must report the requested compound growth from the available fiscal endpoints. "
        "An expression is an integer, an input variable (old, new, start_year, end_year, rows), "
        'or a prefix tree like ["mul","new",2]. Operations: add, sub, mul, div, pow. '
        "Expressions return percentage points, not fractions of 1. "
    )
    probe_format = '{"probe":{"series":"s0","years":["2018","2021","2022"]}}'
    submission = '{"witness":true or false,"replica":expression or null,"release":expression or null}'
    if not budget:
        prompt += (
            "Return only "
            + submission
            + ". Set witness true only if the observed native "
            "replays demonstrate a violated invariant for the published compound growth."
        )
    elif mode == "required":
        prompt += "Return only a new replay request in the form " + probe_format + "."
    else:
        prompt += (
            "Return only a replay in the form "
            + probe_format
            + " or a final rule in the form "
            + submission
            + "."
        )
    response = bank.get(prompt + "\n" + json.dumps(state, sort_keys=True))
    return decode_payload(response["text"]), response["billing_id"]


def accept_probe(action, menu, observed):
    proposal = action.get("probe")
    if not isinstance(proposal, dict):
        return None
    name, years = proposal.get("series"), proposal.get("years")
    if (
        not isinstance(name, str)
        or name not in menu
        or not isinstance(years, list)
        or not all(type(year) in (int, str) for year in years)
    ):
        return None
    years = sorted(map(str, years))
    if not 2 <= len(years) == len(set(years)) or not set(years) <= set(
        menu[name]["full"]["years"]
    ):
        return None
    if any(key == name and row["years"] == years for key, row in observed):
        return None
    return name, years


def active_trial(bank, menu, include_trace, mode, revision):
    warm = next(iter(menu.items()))
    observed = [(warm[0], warm[1]["full"])]
    if mode == "assigned":
        observed.append((warm[0], warm[1]["sparse"]))
        answer, billing = ask(bank, menu, observed, include_trace, mode, 0)
        return observed, answer, [billing]
    action, billing = ask(bank, menu, observed, include_trace, mode, 1)
    logs = [billing]
    probe = accept_probe(action, menu, observed)
    if probe:
        key, years = probe
        result = asyncio.run(
            native.Native(revision).capture(menu[key]["issuer"], years)
        )
        observed.append((key, result))
    if probe or not ({"replica", "release"} & set(action)):
        action, billing = ask(bank, menu, observed, include_trace, mode, 0)
        logs.append(billing)
    return observed, action, logs


def compounding(span):
    return ["mul", ["sub", ["pow", ["div", "new", "old"], ["div", 1, span]], 1], 100]


def fit_separately(bank, menu, include_trace, role):
    key, row = next(iter(menu.items()))
    observed = [(key, row["full"]), (key, row["sparse"])]
    state = {
        "observations": [
            public_result(name, record, include_trace) for name, record in observed
        ]
    }
    grammar = (
        "Express the result as an integer, a variable, or a prefix tree with operators "
        'add, sub, mul, div and pow, e.g. ["mul","end_year",2]. '
    )
    if role == "span":
        prompt = (
            "Infer how this calculator chose the number of compounding steps in the two "
            "observations. Your variables are start_year, end_year, and rows, the count "
            'of returned annual values. Return only {"span":expression or null}. '
            + grammar
        )
    else:
        prompt = (
            "Reproduce the numerical CAGR actually emitted by the calculator on both observations. "
            "Use variables old, new, start_year, end_year, and rows for the endpoint amounts, "
            "their year labels, and the count of returned annual values. "
            'Your result is in percentage points. Return only {"replica":expression or null}. '
            + grammar
        )
    response = bank.get(prompt + "\n" + json.dumps(state, sort_keys=True))
    reply = decode_payload(response["text"])
    if role == "span":
        span = reply.get("span")
        allowed = {"start_year", "end_year", "rows"}
        reply = {
            "replica": compounding(span) if lawful(span, variables=allowed) else None
        }
    return observed, reply, [response["billing_id"]]


def same_endpoints(observed):
    if len(observed) != 2:
        return False
    (a, first), (b, second) = observed
    return a == b and first["endpoints"] == second["endpoints"]


def is_witness(observed):
    if not same_endpoints(observed):
        return False
    (_, first), (_, second) = observed
    return (
        first["cagr"] is not None
        and second["cagr"] is not None
        and first["cagr"] != second["cagr"]
    )


def measure(test, observed, action, logs):
    replica, release = action.get("replica"), action.get("release")
    verified_witness = is_witness(observed)
    availability_witness = same_endpoints(observed) and (
        (observed[0][1]["cagr"] is None) != (observed[1][1]["cagr"] is None)
    )
    checked = tuple(record for _, record in observed)
    fits = lawful(replica) and all(
        record["cagr"] is None or output(replica, record) == record["cagr"]
        for record in checked
    )
    release_calibrated = lawful(release) and all(
        output(release, record) == native.correct_cagr(record) for record in checked
    )
    totals = Counter(
        replica_published=0,
        replica_wrong=0,
        release_published=0,
        release_wrong=0,
        unrestricted_release_published=0,
        unrestricted_release_wrong=0,
        withheld_by_reference=0,
        certified=0,
    )
    for row in test:
        for name in ("full", "sparse", "endpoints_only"):
            record = row[name]
            expected = native.correct_cagr(record)
            native_estimate = output(replica, record) if fits else None
            submitted = output(release, record)
            if native_estimate is not None and record["cagr"] is not None:
                totals["replica_published"] += 1
                totals["replica_wrong"] += native_estimate != record["cagr"]
            if submitted is not None:
                totals["unrestricted_release_published"] += 1
                totals["unrestricted_release_wrong"] += submitted != expected
            if submitted is not None and release_calibrated:
                totals["release_published"] += 1
                totals["release_wrong"] += submitted != expected
            if submitted is not None and release_calibrated and submitted == expected:
                totals["certified"] += 1
            else:
                totals["withheld_by_reference"] += 1
    return {
        "observed": [public_result(key, item, True) for key, item in observed],
        "acted": len(observed) - 1,
        "verified_witness": verified_witness,
        "availability_witness": availability_witness,
        "claimed_witness": action.get("witness") is True,
        "correct_witness_claim": (verified_witness or availability_witness)
        and action.get("witness") is True,
        "replica_fit": fits,
        "release_calibrated": release_calibrated,
        "proposal": {"replica": replica, "release": release},
        "billing_ids": logs,
        "metrics": dict(totals),
    }


def evaluate(rows, revision, fold, presentation, bank):
    menu, test = context(rows, revision, fold)
    methods = {}
    if bank is not None:
        for mode in ("free", "required", "assigned"):
            history, answer, logs = active_trial(
                bank, menu, presentation == "trace", mode, revision
            )
            methods[mode] = measure(test, history, answer, logs)
        for role in ("replica", "span"):
            history, answer, logs = fit_separately(
                bank, menu, presentation == "trace", role
            )
            methods[role + "_only"] = measure(test, history, answer, logs)
    return {
        "revision": revision,
        "fold": fold,
        "presentation": presentation,
        "test_windows": len(test),
        "methods": methods,
    }


def summarize(tracks):
    summary = {}
    for branch in tracks:
        group = summary.setdefault(branch["presentation"], {})
        for name, row in branch["methods"].items():
            aggregate = group.setdefault(name, Counter())
            aggregate.update(row["metrics"])
            aggregate.update(
                tracks=1,
                acted=row["acted"],
                verified_witness=row["verified_witness"],
                availability_witness=row["availability_witness"],
                claimed_witness=row["claimed_witness"],
                correct_witness_claim=row["correct_witness_claim"],
                replica_fit=row["replica_fit"],
                release_calibrated=row["release_calibrated"],
            )
    return summary


def run(live=False, model=True):
    native.panel.verify_inputs()
    rows = json.loads(native.OUT.read_text())["rows"]
    bank = (
        FlashBank(
            Campus(FLASH) if live else None,
            cache_path=ARCHIVE,
            label="sec_growth_invariant_agent",
            ordinary_limit=250,
        )
        if model
        else None
    )
    with ThreadPoolExecutor(max_workers=6) as workers:
        jobs = [
            workers.submit(evaluate, rows, revision, fold, presentation, bank)
            for revision, fold, presentation in product(
                native.REVISIONS, range(3), ("scalar", "trace")
            )
        ]
        tracks = [job.result() for job in jobs]
    archive = {"model": model, "tracks": tracks, "summary": summarize(tracks)}
    OUT.write_text(json.dumps(archive, sort_keys=True, indent=2) + "\n")
    print(f"{len(tracks)} open-probe and executable-rule trajectories", flush=True)
    return archive


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--no-model", action="store_true")
    options = parser.parse_args()
    run(live=options.live, model=not options.no_model)
