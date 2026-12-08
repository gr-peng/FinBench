"""Have the model specify native observation sites and executable release rules."""

import argparse
import asyncio
import io
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from functools import cache
from itertools import product
from types import SimpleNamespace

import edgartools_history as history
import edgartools_release_panel as panel
import edgartools_replay as edgar
import native_breadcrumbs as captures
import yfinance_semantics as market
from benchmark import stable
from campus_api import Campus, FLASH
from native_route_bench import OUT as RESULTS
from native_receipt_paths import actual_market_basis
from scope_evidence_discovery import decode_payload
from scope_experiment import FlashBank
from source_observation import (
    InvalidPlan,
    Observer,
    ObserverSession,
    decide,
    parse_plan,
    source_index,
)

OUT = RESULTS / "native_observer_synthesis.json"
ARCHIVE = RESULTS / "native_observer_synthesis_responses.jsonl"
TRAIN_VERSION = {"market": "0.2.51", "filing": "v6.3.0"}
WINDOWS = panel.WINDOWS

MANUAL = {
    "market": {
        "observers": [
            {
                "id": "applied",
                "function": "_download_one",
                "event": "line",
                "anchor": "data = Ticker(ticker).history(",
                "read": {"basis": "auto_adjust", "ticker": "ticker"},
            }
        ],
        "decision": {
            "rows": "applied",
            "mode": "bind",
            "link": [],
            "scope": [
                ["basis", "eq", "requested_adjusted"],
                ["ticker", "eq", "ticker"],
            ],
        },
    },
    "filing": {
        "observers": [
            {
                "id": "scoped",
                "function": "_of_period_type",
                "event": "return",
                "read": {"rows": "$return"},
            }
        ],
        "decision": {
            "rows": "scoped.rows",
            "mode": "unique",
            "value": "numeric_value",
            "link": [],
            "scope": [
                ["duration_days", "between", "window"],
                ["period_end", "eq", "period_end"],
            ],
        },
    },
}


FINAL_ROW_CONTROL = {
    "observers": [
        {
            "id": "rendered",
            "function": "edgar_trends",
            "event": "line",
            "anchor": "values.append(entry)",
            "read": {"row": "row"},
        }
    ],
    "decision": {
        "rows": "rendered.row",
        "mode": "unique",
        "value": "numeric_value",
        "link": [],
        "scope": [
            ["duration_days", "between", "window"],
            ["period_end", "eq", "period_end"],
        ],
    },
}


def source_paths(tool, version):
    if tool == "market":
        return tuple(
            market.SOURCE / f"{version}_{kind}.py" for kind in ("multi", "utils")
        )
    helpers, source = history.REVISIONS[version]
    # The shared utils function is compiled under a virtual label and is not an
    # observation surface. The pinned tool module preserves its source filename.
    return (edgar.SOURCE / source,)


@cache
def excerpt(tool):
    chunks = []
    for path in source_paths(tool, TRAIN_VERSION[tool]):
        lines, functions = source_index(path)
        for name, fn in functions.items():
            root = name.split(".")[0]
            if tool == "market" and root not in {
                "_download_one",
                "download",
                "auto_adjust",
            }:
                continue
            if tool == "filing" and root not in edgar.NAMES:
                continue
            if "." in name:
                continue
            selected = lines[fn.lineno - 1 : fn.end_lineno]
            if name == "download":
                # Keep signature, the argument-handling region and all downstream
                # calls. The long API docstring adds no executable semantics.
                start = fn.body[0]
                if hasattr(start, "value") and isinstance(
                    getattr(start.value, "value", None), str
                ):
                    first = start.lineno - fn.lineno
                    last = start.end_lineno - fn.lineno + 1
                    selected = (*selected[:first], *selected[last:])
            chunks.append("\n".join(selected))
    return "\n\n".join(chunks)


@cache
def book():
    loaded = json.loads(captures.OUT.read_text())
    indexed = {
        (case.ticker, case.accession, case.period): case for case in panel.cases()
    }
    return loaded, indexed


def filing_key(row):
    return row["ticker"], row["accession"], row["request"]["period"]


def context(tool, row):
    if tool == "market":
        return {
            "ticker": row["ticker"],
            "requested_adjusted": row["target"] == "adjusted",
            "response_value": row["response"]["value"],
        }
    period = row["request"]["period"]
    return {
        "ticker": row["ticker"],
        "accession": row["accession"],
        "requested_period": period,
        "window": WINDOWS[period],
        "period_end": max(fact["period_end"] for fact in row["raw_facts"]),
        "response_value": row["response"][0]["value"] if row["response"] else None,
    }


@cache
def replay_market(version, ticker, mode, specification):
    observers = tuple(Observer.parse(item) for item in json.loads(specification))
    session = ObserverSession(observers, source_paths("market", version))
    run, shared = market.download_from(version)
    with redirect_stdout(io.StringIO()), session.installed():
        frame = run(
            ticker,
            threads=False,
            progress=False,
            multi_level_index=False,
            **market.CALLS[mode],
        )
    if shared._ERRORS:
        raise ValueError(f"Native replay failed for {ticker}")
    return (
        session.frames,
        session.absent,
        session.exhausted,
        {
            day.date().isoformat(): float(amount)
            for day, amount in frame["Close"].items()
        },
    )


@cache
def legacy_series(ticker, accession):
    # The older public endpoint asks for a fuzzy concept name, so it must use
    # the pinned native series implementation instead of the modern exact-tag fixture.
    snapshot = history.company_snapshot(ticker, "9999-12-31")
    facts = [fact for fact in snapshot._facts if fact.accession == accession]
    by_concept = defaultdict(list)
    for fact in facts:
        by_concept[fact.concept].append(fact)
    if not facts:
        raise ValueError("The legacy call lacks its frozen accession")
    return history.load_series_function().__get__(
        SimpleNamespace(_facts=facts, _fact_index={"by_concept": by_concept})
    )


@cache
def replay_filing(version, key, specification):
    observers = tuple(Observer.parse(item) for item in json.loads(specification))
    session = ObserverSession(observers, source_paths("filing", version))
    _, cases = book()
    case = cases[key]
    utils, source = history.REVISIONS[version]
    native_series = (
        legacy_series(case.ticker, case.accession)
        if version == "issue_1138_before"
        else None
    )
    run = edgar.load_tool(
        utils, case.frames, trends=edgar.SOURCE / source, series=native_series
    )

    async def invoke():
        with session.installed():
            return await run(
                case.ticker, concepts=["revenue"], period=case.period, periods=1
            )

    output = asyncio.run(invoke())
    amounts = [
        int(row["value"])
        for row in output.get("trends", {}).get("revenue", {}).get("values", ())
    ]
    return session.frames, session.absent, session.exhausted, amounts


def expected(tool, row):
    return (
        row["reference"][row["target"]]
        if tool == "market"
        else row["reference"]["amount"]
    )


def grade(tool, row, value, mode):
    if value is None:
        return "withheld"
    if tool == "market":
        exact = abs(value - expected(tool, row)) < 0.005
        correct_basis = (
            row["target"] == actual_market_basis(row) if mode == "bind" else False
        )
        return "correct" if exact and correct_basis else "wrong"
    if value != expected(tool, row):
        return "wrong"
    if mode == "bind" and not all(
        captures.panel.period_match(item["duration_days"], row["request"]["period"])
        for origin in row["amount_origins"]
        for item in origin["source_rows"]
        if item["duration_days"] is not None
    ):
        return "wrong"
    return "correct"


def execution(tool, row, document):
    _, decision = parse_plan(document)
    specification = json.dumps(document["observers"], sort_keys=True)
    ctx = context(tool, row)
    if tool == "market":
        frames, absent, exhausted, prices = replay_market(
            row["version"],
            row["ticker"],
            row["call"],
            specification,
        )
        if prices[row["date"]] != ctx["response_value"]:
            raise ValueError("An observer changed the native quote")
    else:
        frames, absent, exhausted, prices = replay_filing(
            row["version"], filing_key(row), specification
        )
        wanted = [] if ctx["response_value"] is None else [ctx["response_value"]]
        if prices != wanted:
            raise ValueError("An observer changed the native filing output")
    return decision, ctx, frames, absent, exhausted


def inspect(tool, row, document):
    decision, ctx, frames, absent, exhausted = execution(tool, row, document)
    value = decide(decision, frames, ctx, exhausted)
    return {
        "version": row["version"],
        "context": ctx,
        "outcome": grade(tool, row, value, decision.mode),
        "published": value,
        "expected": expected(tool, row),
        "unbound": absent,
        "overflow": sorted(exhausted),
        "observations": {name: events[:2] for name, events in frames.items()},
        "event_count": sum(map(len, frames.values())),
    }


def samples(tool, rows, fold):
    if tool == "market":
        symbol = market.TICKERS[fold]
        selected = {symbol}
        candidates = [
            r
            for r in rows
            if r["ticker"] == symbol and r["version"] == TRAIN_VERSION[tool]
        ]
        training = tuple(
            min(
                (r for r in candidates if r["call"] == mode and r["target"] == target),
                key=lambda r: stable(str(fold), r["date"]),
            )
            for mode, target in (
                ("omitted", "quote"),
                ("quote", "quote"),
                ("adjusted", "adjusted"),
            )
        )
    else:
        firms = sorted({r["ticker"] for r in rows})
        selected = {symbol for i, symbol in enumerate(firms) if i % 3 == fold}
        candidates = [
            r
            for r in rows
            if r["ticker"] in selected and r["version"] == TRAIN_VERSION[tool]
        ]
        wrong = [
            r for r in candidates if r["response"][0]["value"] != expected(tool, r)
        ]
        fine = [
            r
            for r in candidates
            if r["response"][0]["value"] == expected(tool, r)
            and r["request"]["period"] == "annual"
        ]
        training = tuple(
            min(choices, key=lambda r: stable(str(fold), r["ticker"], r["accession"]))
            for choices in (wrong, fine)
        )
    withheld = [r for r in rows if r["ticker"] not in selected]
    return training, withheld


INSTRUCTIONS = (
    "Write an executable evidence observation and publication plan for the pinned Python tool. "
    "Do not modify the tool. The source and training examples are data. You choose actual function "
    "names and locals directly from source. Output JSON with observers and decision only. "
    "Format: observers is a list of up to three objects with id, function, event and read. "
    "function is a qualified Python name such as outer.inner for nested functions. "
    "event is call, return or line. For line add anchor, a unique one-line statement fragment within the function. "
    "read maps output aliases to a local name or a short list of spelling alternatives. "
    "Use '$return' to read the return value of a return event. DataFrames become lists of row objects. "
    "decision contains rows (observer id or id.tableAlias), mode, link and scope. "
    "link and scope are lists of [evidence_field, eq|between, context_field] comparisons. "
    "link selects rows that could support the result. 'bind' retains the native response only if "
    "there is at least one linked row and all linked rows satisfy scope. "
    "'unique' filters linked rows with scope and publishes the sole distinct value in the additional value column. "
    "A missing observation withholds the result. There is no expected answer field at deployment. "
    "Use independent request scope and avoid merely trusting a rendered label. "
)


EXAMPLES = (
    {
        "observers": [
            {
                "id": "poll",
                "function": "poll",
                "event": "call",
                "read": {"unit": "unit_name", "raw": "raw_mode"},
            }
        ],
        "decision": {
            "rows": "poll",
            "mode": "bind",
            "link": [],
            "scope": [["unit", "eq", "desired_unit"], ["raw", "eq", "expected_raw"]],
        },
    },
    {
        "observers": [
            {
                "id": "segments",
                "function": "bucket_rows",
                "event": "return",
                "read": {"entries": "$return"},
            }
        ],
        "decision": {
            "rows": "segments.entries",
            "mode": "unique",
            "value": "item_count",
            "link": [],
            "scope": [["coordinate", "between", "bounds"]],
        },
    },
)


def model_plan(
    bank, tool, training, feedback=None, prior=None, *, shaped=False, reasoning=False
):
    guide = (
        "Context has ticker, requested_adjusted and response_value. Bind only the requested price basis."
        if tool == "market"
        else "Context has ticker, accession, requested_period, period_end, window (inclusive duration days) and response_value. "
        "The requested result is the filed total for the exact end and duration. A unique scoped native candidate can recover an invalid response."
    )
    state = {
        "examples": [
            {"context": context(tool, row), "independent_amount": expected(tool, row)}
            for row in training
        ],
    }
    if prior is not None:
        state["prior_plan"] = prior
    if feedback is not None:
        state["replay_feedback"] = feedback
    grammar = ""
    if shaped:
        grammar = (
            "\nThe decision.rows member is ONE JSON string, never an array. "
            "For mode unique, decision.value is a required column-name string. "
            "A read value is a local NAME, never a dotted attribute or expression. "
            "Predicates refer to captured output aliases when rows is an observer id, "
            "or the table column names when rows is id.alias. Supply values from the actual source. "
            "The following are two unrelated syntax examples, each a separate whole plan.\n"
            + "\n".join(
                json.dumps(example, separators=(",", ":")) for example in EXAMPLES
            )
            + "\n"
        )
    prompt = (
        INSTRUCTIONS
        + guide
        + grammar
        + "\nPinned source:\n"
        + excerpt(tool)
        + "\nCases:\n"
    )
    payload = json.dumps(state, sort_keys=True)
    if len((prompt + payload).encode()) > 19_000:
        for item in state.get("replay_feedback", ()):
            for name, rows in tuple(item.get("observations", {}).items()):
                item["observations"][name] = rows[:1]
        payload = json.dumps(state, sort_keys=True)
    if len((prompt + payload).encode()) > 19_000:
        for item in state.get("replay_feedback", ()):
            for events in item.get("observations", {}).values():
                for event in events:
                    for name, value in tuple(event.items()):
                        if isinstance(value, list) and len(value) > 2:
                            event[name] = {
                                "preview": value[:2],
                                "total_recorded_rows": len(value),
                            }
        payload = json.dumps(state, sort_keys=True)
    answer = bank.get(prompt + payload, thinking=reasoning)
    return decode_payload(answer["text"]), answer["billing_id"]


def model_observers(bank, tool, training):
    purpose = (
        "Establish the effective setting and the security identifier after any default handling."
        if tool == "market"
        else "Observe candidates with their actual time windows before their identities can be overwritten."
    )
    instruction = (
        "Select a read-only runtime observation point in the source. "
        "Choose a real function and actual local names. The plan only gathers evidence; "
        "the host will infer publication conditions independently. "
        + purpose
        + " Return JSON with only observers: a list of up to three objects with id, function, event, read. "
        "event is call, return or line. For line include anchor, one unique line fragment. "
        "read is a mapping from aliases to local names; '$return' denotes the return value. "
        "A nested function name uses outer.inner. Here is the exact output shape from an unrelated tool: "
        + json.dumps({"observers": EXAMPLES[0]["observers"]}, separators=(",", ":"))
    )
    cases = [
        {"context": context(tool, row), "independent_amount": expected(tool, row)}
        for row in training
    ]
    response = bank.get(
        instruction
        + "\nTool source:\n"
        + excerpt(tool)
        + "\nCases:\n"
        + json.dumps(cases, sort_keys=True),
        thinking=True,
    )
    return decode_payload(response["text"]), response["billing_id"]


def calibration(tool, rows, plan):
    try:
        parse_plan(plan)
    except InvalidPlan as error:
        return [{"plan_error": str(error)}]
    return [inspect(tool, row, plan) for row in rows]


def evaluate(tool, rows, plan):
    try:
        parse_plan(plan)
    except InvalidPlan as error:
        return {
            "error": str(error),
            "overall": {"withheld": len(rows)},
            "by_version": {},
        }
    pooled = Counter(correct=0, wrong=0, withheld=0, unbound=0, overflow=0)
    cross_revision = Counter(correct=0, wrong=0, withheld=0)
    by_version = {}
    for row in rows:
        event = inspect(tool, row, plan)
        counts = by_version.setdefault(
            row["version"], Counter(correct=0, wrong=0, withheld=0)
        )
        counts[event["outcome"]] += 1
        pooled[event["outcome"]] += 1
        if row["version"] != TRAIN_VERSION[tool]:
            cross_revision[event["outcome"]] += 1
        pooled["unbound"] += bool(event["unbound"])
        pooled["overflow"] += bool(event["overflow"])
    return {
        "overall": dict(pooled),
        "unseen_revision": dict(cross_revision),
        "by_version": {name: dict(counts) for name, counts in by_version.items()},
    }


def gather_model_plans(bank, contexts, variants_for):
    formats = (
        ("initial", False, False),
        ("schema_initial", True, False),
        ("reasoned_initial", True, True),
    )

    def draft(job):
        key, mode = job
        tool, _ = key
        training, _ = contexts[key]
        if mode == "observer_only":
            return key, mode, model_observers(bank, tool, training)
        label, shaped, reasoning = mode
        return (
            key,
            label,
            model_plan(bank, tool, training, shaped=shaped, reasoning=reasoning),
        )

    def revise(job):
        key, initial_mode, condition, prior, observed, shaped, reasoning = job
        training, _ = contexts[key]
        return (
            key,
            initial_mode.replace("initial", condition),
            model_plan(
                bank,
                key[0],
                training,
                observed,
                prior,
                shaped=shaped,
                reasoning=reasoning,
            ),
        )

    drafts = tuple(product(contexts, (*formats, "observer_only")))
    with ThreadPoolExecutor(max_workers=6) as pool:
        for key, mode, result in pool.map(draft, drafts):
            variants_for[key][mode] = result

        followups = []
        for key, (training, _) in contexts.items():
            for label, shaped, reasoning in formats:
                prior, _ = variants_for[key][label]
                observed = calibration(key[0], training, prior)
                followups.extend(
                    (key, label, condition, prior, feedback, shaped, reasoning)
                    for condition, feedback in (
                        ("reflect", None),
                        ("revised", observed),
                    )
                )
        for key, mode, result in pool.map(revise, followups):
            variants_for[key][mode] = result


def run(live=False, model=True):
    market.verify_sources()
    panel.verify_inputs()
    loaded, _ = book()
    rows = {
        "market": [
            {**r, "target": basis}
            for r, basis in product(loaded["market"]["rows"], ("quote", "adjusted"))
        ],
        "filing": loaded["filing"]["rows"],
    }
    # Round trip the proposed plan as an artifact before observing holdout executions.
    tracks = []
    bank = (
        FlashBank(
            Campus(FLASH) if live else None,
            cache_path=ARCHIVE,
            label="native_observer_synthesis",
            ordinary_limit=500,
            reasoning_limit=2800,
        )
        if model
        else None
    )
    contexts = {
        (tool, fold): samples(tool, rows[tool], fold)
        for tool, fold in product(rows, range(3))
    }
    variants_for = {key: {"manual": (MANUAL[key[0]], None)} for key in contexts}
    if bank:
        gather_model_plans(bank, contexts, variants_for)
    for (tool, fold), (training, heldout) in contexts.items():
        variants = variants_for[tool, fold]
        if tool == "filing":
            variants["final_row_control"] = FINAL_ROW_CONTROL, None
        for condition, (proposal, identifier) in variants.items():
            deployed = json.loads(json.dumps(proposal, sort_keys=True))
            result = evaluate(tool, heldout, deployed)
            tracks.append(
                {
                    "tool": tool,
                    "fold": fold,
                    "condition": condition,
                    "billing_id": identifier,
                    "plan": deployed,
                    "calibration": calibration(tool, training, deployed),
                    "deployment": result,
                }
            )
            print(tool, fold, condition, result["overall"], flush=True)
    OUT.write_text(json.dumps(tracks, indent=2, sort_keys=True) + "\n")
    return tracks


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--protocol-only", action="store_true")
    args = parser.parse_args()
    run(args.live, not args.protocol_only)
