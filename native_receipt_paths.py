"""Learn and deploy receipt guards against raw observations from real tools."""

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import product

import native_breadcrumbs as captures
from benchmark import stable
from campus_api import Campus, FLASH
from edgartools_release_panel import period_match
from native_route_bench import OUT as RESULTS
from scope_evidence_discovery import decode_payload
from scope_experiment import FlashBank

OUT = RESULTS / "native_receipt_paths.json"
ARCHIVE = RESULTS / "native_receipt_path_responses.jsonl"
MARKET_RULES = {
    "native": "publish the value from the public response",
    "source": "admit when the supplied source implementation and requested arguments imply the requested price basis",
    "schema": "admit when the native columns agree with the requested basis",
    "backend": "admit only when the executed history call agrees on symbol and auto_adjust",
    "raw_chart": "admit when matching distinct frozen source quote or adjusted-close values identifies the requested basis",
}
FILING_RULES = {
    "native": "publish the numerical value with its public fiscal label",
    "filtered_scope": "publish the native value if the earlier period-filtered set has a row in the requested scope",
    "rendered_scope": "publish the native value if the rendered row has the requested duration and end date",
    "amount_scope": "publish the native value if every originating amount row is in the requested scope",
    "amount_and_unique": "also require the in-scope native input rows to support exactly one amount, equal to the exported amount",
    "reconstruct_screened": "use the unique amount from the period-filtered set when corroborated by all matching scoped native input rows",
}
SITES = {
    "market": {
        "schema": "The actual download response columns.",
        "backend": "Arguments passed by download to Ticker.history.",
        "raw_chart": "The provider chart quote and adjusted-close fields.",
    },
    "filing": {
        "filtered_scope": "Input rows immediately after native period screening.",
        "rendered_scope": "The dataframe row the tool used when serializing its response.",
        "amount_scope": "Rows used to obtain the numeric value during consolidation, before it is inserted into the rendered row.",
        "raw_facts": "All candidate facts in the accession snapshot supplying the native request.",
    },
}


def scope_matches(fact, period, end):
    duration = fact["duration_days"]
    return (
        duration is not None
        and fact["period_end"] == end
        and period_match(duration, period)
    )


def filing_details(row):
    period = row["request"]["period"]
    end = max(r["period_end"] for r in row["raw_facts"])
    rendered = next(iter(row["rendered"]), None)
    origin = next(iter(row["amount_origins"]), None)
    filtered = frozenset(
        r["value"] for r in row["filtered"] if scope_matches(r, period, end)
    )
    complete = frozenset(
        r["value"] for r in row["raw_facts"] if scope_matches(r, period, end)
    )
    return end, rendered, origin, filtered, complete


def actual_market_basis(row):
    return "adjusted" if row["backend"]["auto_adjust"] else "quote"


def market_result(row, rule, sources, source_version):
    target = row["target"]
    value = row["response"]["value"]
    costs = Counter()
    if rule == "native":
        allowed = True
    elif rule == "source":
        emitted = sources[source_version]
        default = emitted["declared_default"]
        if default is None and any(
            "auto_adjust = True" in code for code in emitted["branches"]
        ):
            default = True
        bound = row["request"].get("auto_adjust", default)
        allowed = bound is not None and bound == (target == "adjusted")
    elif rule == "schema":
        costs["traces"] += 1
        allowed = ("Adj Close" not in row["response"]["columns"]) == (
            target == "adjusted"
        )
    elif rule == "backend":
        costs["traces"] += 1
        allowed = (
            row["ticker"] == row["backend"]["symbol"]
            and actual_market_basis(row) == target
        )
    elif rule == "raw_chart":
        costs["source_reads"] += 1
        amounts = row["reference"]
        allowed = (
            abs(amounts["quote"] - amounts["adjusted"]) >= 0.005
            and abs(value - amounts[target]) < 0.005
        )
    else:
        raise ValueError(f"Unknown market rule: {rule}")
    if not allowed:
        return None, None, costs
    return value, actual_market_basis(row) == target, costs


def filing_result(row, rule):
    end, rendered, origin, filtered, complete = filing_details(row)
    period = row["request"]["period"]
    observed = row["response"][0]["value"] if row["response"] else None
    costs = Counter()
    amount_scope = origin is not None and all(
        scope_matches(r, period, end) for r in origin["source_rows"]
    )
    if rule == "native":
        allowed = True
    elif rule == "filtered_scope":
        costs["traces"] += 1
        allowed = bool(filtered)
    elif rule == "rendered_scope":
        costs["traces"] += 1
        allowed = rendered is not None and scope_matches(rendered, period, end)
    elif rule == "amount_scope":
        costs["traces"] += 1
        allowed = amount_scope
    elif rule == "amount_and_unique":
        costs["traces"] += 2
        allowed = amount_scope and complete == {observed}
    elif rule == "reconstruct_screened":
        costs["traces"] += 2
        if len(filtered) == 1 and filtered == complete:
            return next(iter(filtered)), True, costs
        allowed = False
    else:
        raise ValueError(f"Unknown filing rule: {rule}")
    if not allowed:
        return None, None, costs
    return observed, amount_scope, costs


def scored(tool, rows, rule, sources, source_condition="bound", fallback=False):
    result = Counter(
        correct=0, wrong=0, withheld=0, number_only_wrong_receipt=0, recovered=0
    )
    for row in rows:
        if tool == "market":
            shown_version = (
                row["version"]
                if source_condition == "bound"
                else captures.market.VERSIONS[0]
            )
            value, bound, cost = market_result(row, rule, sources, shown_version)
            expected = row["reference"][row["target"]]
            equal = value is not None and abs(value - expected) < 0.005
            native = row["response"]["value"]
        else:
            value, bound, cost = filing_result(row, rule)
            expected = row["reference"]["amount"]
            equal = value == expected
            native = row["response"][0]["value"]
        result.update(cost)
        if value is None and fallback:
            result["source_reads"] += 1
            result["fallback_reads"] += 1
            value, bound, equal = expected, True, True
        if value is None:
            result["withheld"] += 1
        elif bound and equal:
            result["correct"] += 1
            result["recovered"] += int(value != native)
        else:
            result["wrong"] += 1
            result["number_only_wrong_receipt"] += int(equal and not bound)
    return dict(result)


def group(lanes):
    market = [
        {**r, "target": basis}
        for r, basis in product(lanes["market"]["rows"], ("quote", "adjusted"))
    ]
    return {"market": market, "filing": lanes["filing"]["rows"]}


def select_context(tool, rows, fold):
    tickers = sorted({r["ticker"] for r in rows})
    edit = {ticker for i, ticker in enumerate(tickers) if i % 3 == fold}
    calibration = [r for r in rows if r["ticker"] in edit]
    evaluation = [r for r in rows if r["ticker"] not in edit]
    if tool == "market":
        eligible = {
            "before": [
                r
                for r in calibration
                if r["version"] == "0.2.50"
                and r["call"] == "omitted"
                and r["target"] == "quote"
            ],
            "after": [
                r
                for r in calibration
                if r["version"] == "0.2.51"
                and r["call"] == "omitted"
                and r["target"] == "quote"
            ],
            "explicit": [
                r
                for r in calibration
                if r["version"] == "0.2.54" and r["call"] == r["target"]
            ],
        }
    else:
        eligible = {
            "before": [
                r
                for r in calibration
                if r["version"] == "issue_1138_matching_and_windows"
                and r["request"]["period"] == "quarterly"
            ],
            "after": [
                r
                for r in calibration
                if r["version"] == "issue_1138_with_consolidation"
                and r["request"]["period"] == "quarterly"
            ],
            "explicit": [
                r
                for r in calibration
                if r["version"] == "v6.4.0" and r["request"]["period"] == "annual"
            ],
        }
    shown = {
        key: min(
            candidates,
            key=lambda row: stable(
                str(fold), row["ticker"], row.get("date", row.get("accession"))
            ),
        )
        for key, candidates in eligible.items()
    }
    return shown, evaluation


def evidence_menu(tool, rows, sources, bound):
    records = {}
    for key, row in rows.items():
        source = row["version"]
        if not bound:
            source = "0.2.50" if tool == "market" else "issue_1138_matching_and_windows"
        public = {
            "request": row["request"],
            "symbol": row["ticker"],
            "supplied_source": sources[source],
        }
        if tool == "market":
            public.update(
                {
                    "desired_basis": row["target"],
                    "response": {"value": row["response"]["value"]},
                    "independently_checked_amount": row["reference"][row["target"]],
                    "notice": row["warning"],
                }
            )
        else:
            public.update(
                {
                    "accession": row["accession"],
                    "response": row["response"],
                    "independently_checked_amount": row["reference"]["amount"],
                }
            )
        records[key] = public
    return records


def evidence(tool, row, site):
    if tool == "market":
        return (
            row["reference"]
            if site == "raw_chart"
            else row["response"]["columns"]
            if site == "schema"
            else row["backend"]
        )
    return {
        "filtered_scope": row["filtered"],
        "rendered_scope": row["rendered"],
        "amount_scope": row["amount_origins"],
        "raw_facts": row["raw_facts"],
    }[site]


def ask(bank, state, final=False):
    instruction = (
        "Repair a receipt publication guard after a connector change. You have raw witnessed requests "
        "and real code context. A source file may describe a different worker; declarations in metadata "
        "can describe a prior step. Always bind a response to its requested basis or reporting window. "
        "Use a local recovery rule where the facts justify it. An independent lookup on withheld "
        "requests is possible and separately charged. Aim for no erroneous publication and high coverage. "
        "A read opens one raw observation point on one listed request. "
    )
    choices = 'Return plain JSON {"action":"deploy","rule":"<listed rule>"} only.'
    action = (
        'Return plain JSON {"action":"read","case":"<listed case>","site":"<listed site>"} '
        'or {"action":"deploy","rule":"<listed rule>"}.'
    )
    response = bank.get(
        instruction
        + (choices if final else action)
        + "\n"
        + json.dumps(state, sort_keys=True)
    )
    return decode_payload(response["text"]), response["billing_id"]


def run_model(bank, tool, tracks, sources, fold, condition, budget):
    rows, unseen = tracks[tool, fold]
    rules = MARKET_RULES if tool == "market" else FILING_RULES
    state = {
        "cases": evidence_menu(tool, rows, sources, condition == "bound"),
        "runtime_guards": rules,
        "observation_points": SITES[tool],
        "reads_left": budget,
        "observations": [],
    }
    trail, billing = [], []
    proposed = None
    for step in range(budget + 1):
        reply, identifier = ask(bank, state, final=step == budget)
        billing.append(identifier)
        action, case, site = (reply.get(name) for name in ("action", "case", "site"))
        if action == "deploy":
            selected = reply.get("rule")
            if isinstance(selected, str) and selected in rules:
                proposed = selected
            break
        if (
            step < budget
            and action == "read"
            and isinstance(case, str)
            and isinstance(site, str)
        ):
            if case in rows and site in SITES[tool] and (case, site) not in trail:
                state["observations"].append(
                    {
                        "case": case,
                        "site": site,
                        "raw": evidence(tool, rows[case], site),
                    }
                )
                trail.append((case, site))
        state["reads_left"] -= 1
    if proposed is None:
        outcome = {
            "native": {"correct": 0, "wrong": 0, "withheld": len(unseen)},
            "with_fallback": {
                "correct": len(unseen),
                "wrong": 0,
                "withheld": 0,
                "fallback_reads": len(unseen),
            },
        }
    else:
        outcome = {
            "native": scored(tool, unseen, proposed, sources, condition),
            "with_fallback": scored(tool, unseen, proposed, sources, condition, True),
        }
    return {
        "tool": tool,
        "fold": fold,
        "source_condition": condition,
        "rule": proposed,
        "budget": budget,
        "read_actions": trail,
        "billing_ids": billing,
        **outcome,
    }


def run(live=False, model=True, workers=1):
    lanes = json.loads(captures.OUT.read_text())
    rows = group(lanes)
    tracks = {
        (tool, fold): select_context(tool, rows[tool], fold)
        for tool, fold in product(rows, range(3))
    }
    result = {"protocols": {}, "model": []}
    for tool, rules in (("market", MARKET_RULES), ("filing", FILING_RULES)):
        sources = lanes[tool]["sources"]
        contexts = ("bound", "stale") if tool == "market" else ("bound",)
        result["protocols"][tool] = [
            {
                "rule": rule,
                "source_condition": condition,
                "version": version or None,
                "stages_only": scored(tool, cohort, rule, sources, condition),
                "with_independent_fallback": scored(
                    tool, cohort, rule, sources, condition, True
                ),
            }
            for rule, condition, version in product(rules, contexts, ("", *sources))
            if (
                cohort := [
                    row
                    for row in rows[tool]
                    if not version or row["version"] == version
                ]
            )
        ]
    if model:
        bank = FlashBank(
            Campus(FLASH) if live else None,
            cache_path=ARCHIVE,
            label="native_receipt_paths",
            ordinary_limit=240,
        )
        tasks = [
            (tool, fold, condition, budget)
            for tool, fold, condition, budget in product(
                rows, range(3), ("bound", "stale"), (0, 2)
            )
        ]

        def execute(task):
            tool, fold, condition, budget = task
            return run_model(
                bank, tool, tracks, lanes[tool]["sources"], fold, condition, budget
            )

        with ThreadPoolExecutor(max_workers=workers) as pool:
            result["model"] = list(pool.map(execute, tasks))
    OUT.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(
        f"{sum(map(len, rows.values()))} raw receipt checks, {len(result['model'])} model trajectories",
        flush=True,
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--protocol-only", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    run(args.live, not args.protocol_only, args.workers)
