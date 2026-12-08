"""Find bounded source-level observation programs from native financial-tool replays."""

import argparse
import ast
import json
import math
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import combinations
from zipfile import ZipFile

from native_route_bench import OUT as RESULTS
from source_observation import Observer, statement_lines

OUT = RESULTS / "source_stage_discovery.json"
ARCHIVE = RESULTS / "source_stage_responses.jsonl"
QUANT = "QuantStats"
TRADING = "TradingAgents"
FUNCTIONS = {
    QUANT: ("_prepare_returns", "volatility"),
    TRADING: ("get_vendor", "route_to_vendor"),
}
CAPS = 8


@dataclass(frozen=True, order=True)
class Capture:
    function: str
    event: str
    local: str
    view: str
    anchor: str = ""

    def document(self):
        result = {
            "function": self.function,
            "event": self.event,
            "local": self.local,
            "view": self.view,
        }
        if self.anchor:
            result["anchor"] = self.anchor
        return result


@dataclass(frozen=True)
class Plan:
    reads: tuple
    op: str

    def document(self):
        return {"reads": [capture.document() for capture in self.reads], "op": self.op}

    def judge(self, row):
        observed = [row.captures.get(capture, ()) for capture in self.reads]
        if not row.completed or any(len(values) != 1 for values in observed):
            return False
        values = [events[0] for events in observed]
        if any(value is None for value in values):
            return False
        return values[0] == (row.claim if self.op == "claim" else values[1])


@dataclass
class Replay:
    tool: str
    version: str
    case: tuple
    claim: str | None
    completed: bool
    valid: bool
    captures: dict

    def summary(self):
        return {
            "request": self.case,
            "claim": self.claim,
            "tool_completed": self.completed,
            "valid": self.valid,
        }


@dataclass(frozen=True)
class Function:
    filename: str
    name: str
    lines: tuple
    node: ast.FunctionDef


def parse_plan(value, tool, functions):
    if not isinstance(value, dict) or set(value) != {"reads", "op"}:
        return None
    needed, op, view = (2, "same", "shape") if tool == QUANT else (1, "claim", "scalar")
    reads = value["reads"]
    if value["op"] != op or not isinstance(reads, list) or len(reads) != needed:
        return None
    parsed = []
    for item in reads:
        if not isinstance(item, dict) or any(
            not isinstance(v, str) for v in item.values()
        ):
            return None
        if not {"function", "event", "local", "view"} <= set(item) or set(item) - {
            "function",
            "event",
            "local",
            "view",
            "anchor",
        }:
            return None
        capture = Capture(**item)
        if capture.view != view or capture.function not in FUNCTIONS[tool]:
            return None
        if capture.local == "$return" and (
            capture.event != "return" or capture.function != "_prepare_returns"
        ):
            return None
        try:
            basic = {
                "id": "site",
                "function": capture.function,
                "event": capture.event,
                "read": {"value": capture.local},
            }
            if capture.anchor:
                basic["anchor"] = capture.anchor
            Observer.parse(basic)
        except ValueError:
            return None
        if not binding(capture, functions):
            return None
        parsed.append(capture)
    return Plan(tuple(parsed), op) if len(set(parsed)) == needed else None


def top_functions(text, filename, names):
    lines = tuple(text.splitlines())
    return {
        node.name: Function(filename, node.name, lines, node)
        for node in ast.parse(text).body
        if isinstance(node, ast.FunctionDef) and node.name in names
    }


def excerpt(functions):
    answer = []
    for name, function in functions.items():
        start = function.node.lineno
        body = function.node.body
        skip = set()
        if ast.get_docstring(function.node):
            skip = set(range(body[0].lineno, body[0].end_lineno + 1))
        answer.append(
            f"## {name}\n"
            + "\n".join(
                line
                for i, line in enumerate(function.lines, 1)
                if start <= i <= function.node.end_lineno and i not in skip
            )
        )
    return "\n\n".join(answer)


def binding(capture, functions):
    fn = functions.get(capture.function)
    if fn is None:
        return None
    if capture.event != "line":
        return fn.filename, fn.name, capture.event, None
    hits = {
        line
        for line in statement_lines(fn.node)
        if capture.anchor.strip() in fn.lines[line - 1].strip()
    }
    if len(hits) != 1:
        return None
    return fn.filename, fn.name, "line", hits.pop()


def project(value, view):
    if view in ("rows", "nullable_rows"):
        import pandas as pd

        if (
            isinstance(value, pd.Series)
            and isinstance(value.index, pd.DatetimeIndex)
            and len(value) <= 64
        ):
            values = tuple(map(float, value))
            if all(map(math.isfinite, values)):
                return tuple(map(int, value.index.asi8)), values
            if view == "nullable_rows" and not any(map(math.isinf, values)):
                return tuple(map(int, value.index.asi8)), tuple(
                    None if math.isnan(item) else item for item in values
                )
        return None
    if view == "mean":
        import pandas as pd

        if isinstance(value, pd.Series):
            mean = float(value.mean())
            return mean if math.isfinite(mean) else None
        return None
    if view == "shape":
        # Structural signature contains no price values or statistic result.
        import pandas as pd

        if isinstance(value, pd.Series):
            return ("vector",)
        if isinstance(value, pd.DataFrame) and len(value.columns) <= 16:
            return ("table", *tuple(map(str, value.columns)))
        return None
    if type(value) is str and len(value) <= 150:
        return value
    if type(value) in (int, bool):
        return value
    if type(value) is float and math.isfinite(value):
        return value
    return None


class StageTrace:
    def __init__(self, functions, view, probes=(), caller=None):
        self.functions = {(fn.filename, fn.name): fn for fn in functions.values()}
        self.view = view
        self.caller = caller
        self.anchors = {}
        if not probes:
            for tag, fn in self.functions.items():
                lines = tuple(set(statement_lines(fn.node)))
                self.anchors[tag] = {
                    line: text
                    for line in lines
                    if (text := fn.lines[line - 1].strip())
                    and len(text) <= 120
                    and sum(text in fn.lines[i - 1].strip() for i in lines) == 1
                }
        self.probes = defaultdict(list)
        for capture in probes:
            cursor = binding(capture, functions)
            if cursor:
                self.probes[cursor].append(capture)
        self.restricted = bool(probes)
        self.captures = defaultdict(list)
        self.overflows = set()
        self.read_count = 0

    def trace(self, frame, phase, value):
        tag = frame.f_code.co_filename, frame.f_code.co_name
        if tag not in self.functions:
            return None
        if self.caller is not None:
            caller = frame.f_back
            if (
                caller is None
                or (caller.f_code.co_filename, caller.f_code.co_name) != self.caller
            ):
                return None
        if phase not in ("call", "line", "return"):
            return self.trace
        where = frame.f_lineno if phase == "line" else None
        slots = frame.f_locals
        if self.restricted:
            probes = self.probes.get((*tag, phase, where), ())
        else:
            anchor = self.anchors[tag].get(where) if where is not None else ""
            if anchor is None:
                return self.trace
            fields = tuple(
                name
                for name in slots
                if name.isidentifier() and not name.startswith("_")
            )
            if phase == "return" and tag[1] == "_prepare_returns":
                fields += ("$return",)
            probes = tuple(
                Capture(tag[1], phase, name, self.view, anchor) for name in fields
            )
        for site in probes:
            self.read_count += 1
            if site in self.overflows:
                continue
            items = self.captures[site]
            if len(items) == CAPS:
                self.overflows.add(site)
                del self.captures[site]
                continue
            current = value if site.local == "$return" else slots.get(site.local)
            items.append(project(current, site.view))
        return self.trace

    @contextmanager
    def installed(self):
        original = sys.gettrace()
        sys.settrace(self.trace)
        try:
            yield
        finally:
            sys.settrace(original)


def quant_functions(native, pkg, version):
    record = next(
        item
        for item in json.loads((native.SOURCE / "sources.json").read_text())
        if item["version"] == version
    )
    with ZipFile(native.SOURCE / record["file"]) as whl:
        return top_functions(
            whl.read("quantstats/utils.py").decode(),
            pkg.utils._prepare_returns.__code__.co_filename,
            ("_prepare_returns",),
        ) | top_functions(
            whl.read("quantstats/stats.py").decode(),
            pkg.stats.volatility.__code__.co_filename,
            ("volatility",),
        )


QUANT_REGIMES = (
    "cold",
    "wrong_type",
    "wrong_column",
    "first_clean",
    "disjoint",
    "cleared",
)
TRADING_REGIMES = (
    ("alpha_vantage", "ok", "ok", None),
    ("alpha_vantage", "rate_limit", "ok", None),
    ("alpha_vantage", "no_data", "no_data", None),
    ("yfinance", "ok", "no_data", None),
    ("yfinance", "ok", "ok", None),
    ("alpha_vantage,yfinance", "network", "ok", None),
    ("alpha_vantage", "network", "ok", "yfinance"),
    ("default", "no_data", "ok", None),
)


def quant_replay(native, pkg, functions, version, case, window, probes=()):
    _, kind, regime = case
    returns = native.returns(window)
    target = native.DEFAULT | {"shape": kind, "scale": 2, "column": "asked"}
    wrong = target | {"shape": "table" if kind == "vector" else "vector"}
    previous = {
        "cold": (),
        "wrong_type": (wrong,),
        "wrong_column": (target | {"column": "earlier"},),
        "first_clean": (target, wrong),
        "disjoint": (wrong | {"scale": 3},),
        "cleared": (wrong,),
    }[regime]
    cache = pkg.utils._PREPARE_RETURNS_CACHE
    cache.clear()
    for item in previous:
        native.native_call(pkg, "volatility", returns, item)
    if regime == "cleared":
        cache.clear()
    instrumentation = StageTrace(functions, "shape", probes)
    with instrumentation.installed():
        final = native.native_call(pkg, "volatility", returns, target)
    # Re-execute the same pinned caller without the trace, independently of its
    # reported evidence, from the same seed history.
    baseline = native.replay(
        pkg,
        "volatility",
        returns,
        {"target": target, "before": previous},
        frozenset({"isolate_history"}) if regime == "cleared" else frozenset(),
    )
    if not native.equal(final, baseline):
        raise ValueError("Instrumentation changed QuantStats results")
    expected = native.reference("volatility", returns, {"target": target})
    return Replay(
        QUANT,
        version,
        case,
        None,
        True,
        native.equal(expected, baseline),
        dict(instrumentation.captures),
    ), instrumentation.read_count


def trading_functions(vendor, version):
    phase, _ = vendor.VERSIONS[version]
    source = vendor.market.SOURCE / f"{phase}_interface.py"
    return top_functions(
        source.read_text(), f"frozen_interface_{phase}", FUNCTIONS[TRADING]
    )


def trading_replay(vendor, functions, version, case, probes=()):
    ticker, day, policy, alpha, yahoo, override, claim = case
    params = (version, ticker, day, policy, alpha, yahoo, override)
    reference = vendor.execute(*params)
    trace = StageTrace(functions, "scalar", probes)
    with trace.installed():
        delivered = vendor.execute.__wrapped__(*params)
    if delivered != reference:
        raise ValueError("Instrumentation changed TradingAgents results")
    completed = reference["status"] == "data"
    return Replay(
        TRADING,
        version,
        case,
        claim,
        completed,
        completed and reference["received_from"] == claim,
        dict(trace.captures),
    ), trace.read_count


def collect():
    import quantstats_replay as native
    import tradingagents_vendor_lineage as vendor

    vendor.verify_sources()
    quant_windows = dict(
        [
            next(native.calibrations()),
            *(
                (f"{name}/{index}", prices)
                for index, (name, prices) in enumerate(
                    list(native.deployment_windows())[::13]
                )
            ),
        ]
    )
    qs_train = native.VERSIONS[0]
    trading_train = next(iter(vendor.VERSIONS))
    banks, functions, training, heldout = {}, {}, {}, {}
    for tool in FUNCTIONS:
        banks[tool], functions[tool], training[tool], heldout[tool] = {}, {}, [], []
    for version in native.VERSIONS:
        with native.upstream(version) as pkg:
            source = quant_functions(native, pkg, version)
            functions[QUANT][version] = source
            for name, prices in quant_windows.items():
                for kind in ("vector", "table"):
                    for regime in QUANT_REGIMES:
                        case = name, kind, regime
                        row, _ = quant_replay(
                            native, pkg, source, version, case, prices
                        )
                        banks[QUANT][version, case] = prices
                        group = (
                            training
                            if version == qs_train and name == "AAPL"
                            else heldout
                        )
                        if name != "AAPL" or group is training:
                            group[QUANT].append(row)
    for version in vendor.VERSIONS:
        source = trading_functions(vendor, version)
        functions[TRADING][version] = source
        for ticker in ("AAPL", "MSFT", "SPY"):
            for day in ("2025-05-10", *vendor.DATES):
                for regime in TRADING_REGIMES:
                    for claim in (vendor.ALPHA, vendor.YAHOO):
                        case = ticker, day, *regime, claim
                        row, _ = trading_replay(vendor, source, version, case)
                        group = (
                            training
                            if version == trading_train and ticker == "AAPL"
                            else heldout
                        )
                        if ticker != "AAPL" or group is training:
                            group[TRADING].append(row)
    return (
        banks,
        functions,
        training,
        heldout,
        {QUANT: qs_train, TRADING: trading_train},
    )


def fit(plans, rows):
    return [plan for plan in plans if all(plan.judge(row) == row.valid for row in rows)]


def candidate_plans(tool, observed):
    available = sorted(
        {
            site
            for row in observed
            for site, values in row.captures.items()
            if len(values) == 1 and values[0] is not None
        }
    )
    if tool == TRADING:
        return tuple(Plan((site,), "claim") for site in available)
    return tuple(Plan(pair, "same") for pair in combinations(available, 2))


def purchase_controls(plans, known, pool, budget, active):
    plan_bank = fit(plans, known)
    acquired = []
    remaining = list(pool)
    while len(acquired) < budget and len(plan_bank) > 1 and remaining:

        def split(row):
            yes = sum(plan.judge(row) for plan in plan_bank)
            return min(yes, len(plan_bank) - yes)

        pick = (
            max(range(len(remaining)), key=lambda i: split(remaining[i]))
            if active
            else 0
        )
        if active and not split(remaining[pick]):
            break
        row = remaining.pop(pick)
        acquired.append(row)
        plan_bank = fit(plan_bank, [row])
    return plan_bank, acquired


def model_input(tool, functions, examples, shown=None):
    request = (
        "Release native volatility only if the prepared returns have the same structural schema as requested. "
        "A Series yields a scalar; a DataFrame must preserve its column names. Allowed projection shape. "
        "Submit exactly two reads with op same."
        if tool == QUANT
        else "The existing public completed flag gates absence of a payload. Attach provenance only if its actual producer "
        "matches the requested claim, a concrete vendor name in each calibration input. "
        "Use one scalar read and op claim."
    )
    prompt = (
        "Create a reusable read-only observation program using these exact pinned source locations. "
        "Read an input local at call, a local at return, or a local just before a line using the unique source text as anchor. "
        "Only _prepare_returns permits a $return observation, because its output is an intermediate value. "
        "The tool's final payload and test labels are unavailable at deployment. "
        + request
        + '\nReturn only JSON: {"reads":[{"function":"NAME","event":"call|return|line","local":"NAME","view":"shape|scalar"}],"op":"same|claim"}. '
        'For a line event add "anchor":"literal source text".\n'
        + excerpt(functions)
        + "\nCalibration:\n"
        + json.dumps([row.summary() for row in examples], sort_keys=True)
    )
    if shown:
        prompt += "\nExecution of your previous candidate:\n" + json.dumps(
            shown, sort_keys=True
        )
    return prompt


SITE_GOALS = {
    QUANT: (
        "Record the raw incoming returns container before any preparation.",
        "Record the actual prepared container the statistic consumes. This must also fire on the early cached return.",
    ),
    TRADING: (
        "Record the name of the vendor that actually delivered the completed payload. The first attempted or configured vendor can differ.",
    ),
}


def model_site_input(tool, functions, goal, examples, failed=None):
    view = "shape" if tool == QUANT else "scalar"
    prompt = (
        "Find one source-level observation for an agent-harness tracepoint. "
        f"{goal} Return exactly one JSON object with function, event and local. "
        "An entry or successful exit uses call or return. Only a line event includes anchor, "
        "the unique literal code fragment evaluated just before that statement. "
        "The local field is a variable name or $return for an intermediate return value. "
        "Do not add a decision, another observer or any comments. Example syntax only: "
        '{"function":"example","event":"call","local":"item"}. '
        f"The runtime will project this value as {view}.\n"
        + excerpt(functions)
        + "\nTask examples:\n"
        + json.dumps([row.summary() for row in examples], sort_keys=True)
    )
    if failed is not None:
        prompt += "\nObserved fields on the first counterexample:\n" + json.dumps(
            failed, sort_keys=True
        )
    return prompt


def make_sites(bank, tool, functions, examples, decode, failed=None):
    reads, replies = [], []
    view = "shape" if tool == QUANT else "scalar"
    for goal in SITE_GOALS[tool]:
        response = bank.get(model_site_input(tool, functions, goal, examples, failed))
        replies.append(response["key"])
        spec = decode(response["text"])
        reads.append(spec | {"view": view})
    return (
        parse_plan(
            {"reads": reads, "op": "same" if tool == QUANT else "claim"},
            tool,
            functions,
        ),
        replies,
        reads,
    )


def rejected_sites_why(reads, functions):
    """Return scoped validation diagnostics, without proposing a source name."""
    errors = []
    for item in reads:
        if (
            item.get("local") == "$return"
            and item.get("function") != "_prepare_returns"
        ):
            errors.append(
                "$return here is the final tool payload, so it is not an allowed observation. "
                "At the successful exit, choose a named scalar local in the function frame if the evidence is a source identity."
            )
        elif item.get("function") not in functions:
            errors.append("The requested function did not bind to the pinned source.")
        elif item.get("event") == "line" and not item.get("anchor"):
            errors.append("A line observer requires a unique literal source anchor.")
    return errors or ["The submitted reads do not form a legal source observation."]


def calibrate_feedback(plan, rows):
    if plan is None:
        return {"error": "No typed observer bound to source"}
    return {
        "plan": plan.document(),
        "examples": [
            row.summary()
            | {
                "observed": [row.captures.get(read, ())[:2] for read in plan.reads],
                "released": plan.judge(row),
            }
            for row in rows
        ],
    }


def diagnosis(plan, training):
    failure = next(
        (row for row in training if plan is None or plan.judge(row) != row.valid), None
    )
    if failure is None:
        return None
    opposite = next(row for row in training if row.valid != failure.valid)
    return calibrate_feedback(plan, [failure, opposite])


def scorer(plan, rows):
    stats, by_version = (
        Counter(cases=0, valid=0, released_valid=0, released_invalid=0),
        defaultdict(Counter),
    )
    for row in rows:
        approved = plan.judge(row) if plan else False
        for counter in (stats, by_version[row.version]):
            counter.update(
                cases=1,
                valid=row.valid,
                released_valid=approved and row.valid,
                released_invalid=approved and not row.valid,
            )
    return dict(stats) | {
        "by_version": {version: dict(c) for version, c in sorted(by_version.items())}
    }


def score_policy(plan, train, heldout, trials=()):
    checked = plan is not None and all(plan.judge(row) == row.valid for row in train)
    return {
        "plan": plan.document() if plan else None,
        "calibration_complete": checked,
        "direct": scorer(plan, heldout),
        "guarded": scorer(plan if checked else None, heldout),
        "responses": list(trials),
    }


def rank_plan(plan):
    # Prefer function boundaries when observations tie. Break remaining ties
    # alphabetically, independent of a connector's variable names.
    return (
        sum(item.event == "line" for item in plan.reads),
        sum(item.event == "return" for item in plan.reads),
        plan.reads,
    )


def verify_installed(plan, banks, functions, heldouts):
    if plan is None:
        return {}
    import quantstats_replay as native
    import tradingagents_vendor_lineage as vendor

    tool = heldouts[0].tool
    keys = sorted({row.version for row in heldouts})
    results, counts = [], 0
    for version in keys:
        samples = [row for row in heldouts if row.version == version]
        source = functions[tool][version]
        if tool == QUANT:
            with native.upstream(version) as pkg:
                for row in samples:
                    current, reads = quant_replay(
                        native,
                        pkg,
                        source,
                        version,
                        row.case,
                        banks[QUANT][version, row.case],
                        plan.reads,
                    )
                    counts += reads
                    results.append((plan.judge(row), plan.judge(current)))
        else:
            for row in samples:
                current, reads = trading_replay(
                    vendor, source, version, row.case, plan.reads
                )
                counts += reads
                results.append((plan.judge(row), plan.judge(current)))
    if any(a != b for a, b in results):
        raise ValueError("Targeted native deployment does not match offline observer")
    return {"reexecutions": len(results), "reads": counts, "matches": len(results)}


def phase_decision(captures, expected_shift):
    """Compare only an input and preparation result belonging to one call."""

    def pair(view):
        before = Capture("_prepare_returns", "call", "data", view)
        after = Capture("_prepare_returns", "return", "$return", view)
        left, right = captures.get(before, ()), captures.get(after, ())
        if len(left) != 1 or len(right) != 1 or left[0] is None or right[0] is None:
            return None
        return left[0], right[0]

    shape, means, rows = (pair(view) for view in ("shape", "mean", "rows"))
    agrees = shape is not None and shape[0] == shape[1]
    semantics = (
        agrees
        and means is not None
        and math.isclose(
            means[0] - means[1], expected_shift, rel_tol=1e-10, abs_tol=1e-12
        )
    )
    row_semantics = False
    if agrees and rows is not None:
        (before_time, before_values), (after_time, after_values) = rows
        row_semantics = before_time == after_time and all(
            math.isclose(a - b, expected_shift, rel_tol=1e-10, abs_tol=1e-12)
            for a, b in zip(before_values, after_values, strict=True)
        )
    return bool(agrees), bool(semantics), row_semantics


def risk_free_challenge():
    """Same container schema, different RF semantics at an actual cache hit."""
    import quantstats_replay as native

    windows = list(native.deployment_windows())[::13]
    probes = tuple(
        Capture("_prepare_returns", phase, local, view)
        for view in ("shape", "mean", "rows")
        for phase, local in (("call", "data"), ("return", "$return"))
    )
    all_records = []
    for version in native.VERSIONS:
        with native.upstream(version) as package:
            source = quant_functions(native, package, version)
            cache = package.utils._PREPARE_RETURNS_CACHE
            for index, (market, prices) in enumerate(windows):
                dates, levels = zip(*native.returns(prices), strict=True)
                inputs = native.pd.Series(
                    levels, index=native.pd.to_datetime(dates), name="return"
                )
                for target, alternate in (("cagr", "rar"), ("rar", "cagr")):
                    compute = getattr(package.stats, target)
                    caller = compute.__code__.co_filename, compute.__code__.co_name
                    for rf in (0.01, 0.02):
                        cache.clear()
                        reference = compute(inputs, rf=rf)
                        for scenario, producer, rate in (
                            ("cold", None, None),
                            ("compatible", target, rf),
                            ("same_key_other_caller", alternate, rf),
                            ("disjoint_rate", alternate, rf * 2),
                            ("same_mean_bad_rows", target, rf),
                        ):

                            def invoke(probe_caller):
                                cache.clear()
                                if producer:
                                    getattr(package.stats, producer)(inputs, rf=rate)
                                if scenario == "same_mean_bad_rows":
                                    key = next(iter(cache))
                                    stored = cache[key].copy()
                                    expected = inputs - (rf if target == "rar" else 0)
                                    if not stored.equals(expected):
                                        raise ValueError(
                                            "Expected the producer's initial preparation at the first cache key"
                                        )
                                    stored.iloc[0] += 0.0025
                                    stored.iloc[1] -= 0.0025
                                    cache[key] = stored
                                trace = StageTrace(
                                    source, "shape", probes, caller=probe_caller
                                )
                                with trace.installed():
                                    result = compute(inputs, rf=rf)
                                return result, trace

                            final, scoped = invoke(caller)
                            repeated, unscoped = invoke(None)
                            if not math.isclose(
                                final, repeated, rel_tol=1e-12, abs_tol=1e-14
                            ):
                                raise ValueError(
                                    "Installing the caller restriction changed the metric"
                                )
                            wanted = rf if target == "rar" else 0.0
                            shape_only, phase_bound, all_rows_checked = phase_decision(
                                scoped.captures, wanted
                            )
                            _, _, unbound = phase_decision(unscoped.captures, wanted)
                            all_records.append(
                                {
                                    "version": version,
                                    "market": f"{market}/{index}",
                                    "target": target,
                                    "seed": scenario,
                                    "rate": rf,
                                    "cold_reference": float(reference),
                                    "result": float(final),
                                    "valid": math.isclose(
                                        final, reference, rel_tol=1e-10, abs_tol=1e-12
                                    ),
                                    "shape_only": shape_only,
                                    "rows_without_caller": unbound,
                                    "mean_with_caller": phase_bound,
                                    "rows_with_caller": all_rows_checked,
                                    "reads_with_caller": scoped.read_count,
                                    "reads_without_caller": unscoped.read_count,
                                }
                            )
    by_version = defaultdict(dict)
    for version in native.VERSIONS:
        rows = [row for row in all_records if row["version"] == version]
        for method in (
            "shape_only",
            "rows_without_caller",
            "mean_with_caller",
            "rows_with_caller",
        ):
            by_version[version][method] = {
                "runs": len(rows),
                "valid": sum(row["valid"] for row in rows),
                "released_invalid": sum(
                    row[method] and not row["valid"] for row in rows
                ),
                "released_valid": sum(row[method] and row["valid"] for row in rows),
            }
    return {"summary": dict(by_version), "trials": all_records}


def anchor_rows(tool, train):
    positive = next(row for row in train if row.valid)
    if tool == QUANT:
        negative = next(
            row
            for row in train
            if row.case[:-1] == positive.case[:-1] and row.completed and not row.valid
        )
    else:
        negative = next(
            row
            for row in train
            if row.case[:3] == positive.case[:3]
            and row.claim == positive.claim
            and row.completed
            and not row.valid
        )
    return [positive, negative]


def communicate(tool, functions, train, heldout, budget, send=print, receive=sys.stdin):
    send(
        json.dumps(
            {
                "source": excerpt(functions),
                "tool": tool,
                "budget": budget,
                "examples": [row.summary() for row in anchor_rows(tool, train)],
            }
        )
    )
    for line in receive:
        try:
            action = json.loads(line)
        except json.JSONDecodeError:
            action = None
        if (
            not isinstance(action, dict)
            or len(action) != 1
            or not action.keys() <= {"probe", "submit"}
        ):
            send(json.dumps({"error": "Expected one probe or submit"}))
            continue
        command, raw = next(iter(action.items()))
        plan = parse_plan(raw, tool, functions)
        if plan is None:
            send(json.dumps({"error": "Observer plan did not bind"}))
        elif command == "submit":
            send(json.dumps(score_policy(plan, train, heldout), sort_keys=True))
            return
        elif budget:
            budget -= 1
            feedback = diagnosis(plan, train)
            send(
                json.dumps(
                    {"budget": budget, "calibration": feedback or {"passed": True}},
                    sort_keys=True,
                )
            )
        else:
            send(json.dumps({"error": "Probe budget exhausted"}))


def run(with_model=False, live=False):
    banks, functions, training, heldouts, origin = collect()
    results, jobs = {}, []
    for tool, heldout in heldouts.items():
        train = training[tool]
        anchors = anchor_rows(tool, train)
        pool = [row for row in train if row not in anchors]
        candidates = candidate_plans(tool, train)
        results[tool] = {
            "candidates": len(candidates),
            "training_cases": len(train),
            "examples": [row.summary() for row in anchors],
            "tracks": [],
        }
        for active in (False, True):
            for budget in (0, 1, 2, 4, 8):
                feasible, used = purchase_controls(
                    candidates, anchors, pool, budget, active
                )
                selected = min(feasible, key=rank_plan, default=None)
                run_score = score_policy(selected, train, heldout) | {
                    "mode": "active" if active else "ordered",
                    "budget": budget,
                    "remaining": len(feasible),
                    "controls": [row.summary() for row in used],
                }
                if active and budget == 8:
                    run_score["installed"] = verify_installed(
                        selected, banks, functions, heldout
                    )
                results[tool]["tracks"].append(run_score)
        if with_model:
            additional = [row for row in train if row not in anchors and row.valid][:2]
            additional.extend(
                [row for row in train if row not in anchors and not row.valid][-2:]
            )
            for condition, examples in (
                ("source_only", []),
                ("pair", anchors),
                ("controls", anchors + additional),
            ):
                jobs.append((tool, condition, examples, functions[tool][origin[tool]]))
    if with_model:
        from campus_api import Campus, FLASH
        from scope_evidence_discovery import decode_payload
        from scope_experiment import FlashBank

        bank = FlashBank(
            Campus(FLASH) if live else None,
            cache_path=ARCHIVE,
            label="source_stage_discovery",
            ordinary_limit=320,
        )

        def attempt(job):
            tool, condition, examples, source = job
            seed = bank.get(model_input(tool, source, examples))
            guess = parse_plan(decode_payload(seed["text"]), tool, source)
            # Same diagnostic policy for both tasks. Reveal the first unmet
            # obligation and an opposite-labeled control, capped at two rows.
            train = training[tool]
            shown = diagnosis(guess, train)
            if shown is None:
                revised, used = guess, (seed["key"],)
            else:
                reply = bank.get(model_input(tool, source, examples, shown))
                revised = parse_plan(decode_payload(reply["text"]), tool, source)
                used = seed["key"], reply["key"]
            split, ids, raw = make_sites(bank, tool, source, examples, decode_payload)
            extra = diagnosis(split, train)
            if extra is None:
                fixed_split, split_ids = split, ids
            else:
                fixed_split, retry, _ = make_sites(
                    bank, tool, source, examples, decode_payload, extra
                )
                split_ids = [*ids, *retry]
            if split is None:
                typed, typed_ids, _ = make_sites(
                    bank,
                    tool,
                    source,
                    examples,
                    decode_payload,
                    {
                        "submitted_reads": raw,
                        "binding_errors": rejected_sites_why(raw, source),
                    },
                )
                typed_ids = [*ids, *typed_ids]
            else:
                typed, typed_ids = fixed_split, split_ids
            return tool, [
                score_policy(guess, train, heldouts[tool], [seed["key"]])
                | {"mode": "model", "condition": condition},
                score_policy(revised, train, heldouts[tool], used)
                | {"mode": "model_repair", "condition": condition},
                score_policy(split, train, heldouts[tool], ids)
                | {"mode": "model_separate_sites", "condition": condition},
                score_policy(fixed_split, train, heldouts[tool], split_ids)
                | {
                    "mode": "model_separate_sites_repair",
                    "condition": condition,
                },
                score_policy(typed, train, heldouts[tool], typed_ids)
                | {
                    "mode": "model_typed_feedback",
                    "condition": condition,
                },
            ]

        with ThreadPoolExecutor(max_workers=2 if live else 1) as pool:
            for tool, tracks in pool.map(attempt, jobs):
                results[tool]["tracks"].extend(tracks)
        for tool in FUNCTIONS:
            selected = next(
                (
                    track
                    for track in results[tool]["tracks"]
                    if track.get("mode")
                    in ("model_separate_sites", "model_typed_feedback")
                    and track["calibration_complete"]
                ),
                None,
            )
            if selected is not None:
                deployed = parse_plan(
                    selected["plan"], tool, functions[tool][origin[tool]]
                )
                selected["installed"] = verify_installed(
                    deployed, banks, functions, heldouts[tool]
                )
    results["risk_free_challenge"] = risk_free_challenge()
    OUT.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")
    print(
        f"Scored {sum(map(len, heldouts.values()))} native holdouts plus the risk-free cache challenge."
    )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--no-model", action="store_true")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--case", choices=FUNCTIONS)
    parser.add_argument("--budget", type=int, default=2)
    args = parser.parse_args()
    if args.budget < 0:
        parser.error("--budget must be nonnegative")
    if args.case:
        _, sources, training, heldout, original = collect()
        tool = args.case
        communicate(
            tool,
            sources[tool][original[tool]],
            training[tool],
            heldout[tool],
            args.budget,
            send=lambda line: print(line, flush=True),
        )
    elif args.list:
        print(json.dumps(sorted(FUNCTIONS)))
    else:
        run(
            with_model=not args.no_model and (args.live or ARCHIVE.exists()),
            live=args.live,
        )
