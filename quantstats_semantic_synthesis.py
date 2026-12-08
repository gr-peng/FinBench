"""Synthesize numerical source contracts, separating arithmetic from observation scope."""

import argparse
import json
import math
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import product
from zipfile import ZipFile

from native_route_bench import OUT as RESULTS
from source_stage_discovery import Capture, StageTrace, excerpt, top_functions

OUT = RESULTS / "quantstats_semantic_synthesis.json"
ARCHIVE = RESULTS / "quantstats_semantic_synthesis_responses.jsonl"
IN = Capture("_prepare_returns", "call", "data", "nullable_rows")
OUTCOME = Capture("_prepare_returns", "return", "$return", "nullable_rows")
METRICS = ("cagr", "rar", "sharpe")
SCOPES = ("invocation", "caller", "first", "last", "unique")
ALIGNMENTS = ("index", "position")
CHECKS = ("rows", "mean", "mean_std")
TRANSFORMS = ("auto", "identity", "pct_change")
VERSIONS = ("0.0.81", "0.0.82", "0.0.84")
MISSING = ("zero", "preserve")
POLICIES = (("zero",), ("preserve",), ("zero", ("0.0.84", "preserve")))
OPS = ("add", "sub", "div", "mul", "pow")
SHIFT_LIBRARY = (
    0,
    "rf",
    ("div", "rf", "periods"),
    ("sub", ("pow", ("add", 1, "rf"), ("div", 1, "periods")), 1),
)
PERTURBATIONS = ("cold", "warm", "cross", "mean_cancel", "permute", "date_shift")


def close(a, b):
    if a is None or b is None:
        return a is b
    return math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-12)


def bounded_expression(raw, depth=0):
    if depth > 6:
        raise ValueError("Expression is too deep")
    if type(raw) in (float, int) and math.isfinite(raw) and abs(raw) <= 10_000:
        return raw
    if isinstance(raw, str) and raw in ("rf", "periods"):
        return raw
    if isinstance(raw, list) and len(raw) == 3 and raw[0] in OPS:
        return (
            raw[0],
            bounded_expression(raw[1], depth + 1),
            bounded_expression(raw[2], depth + 1),
        )
    raise ValueError("Invalid arithmetic expression")


def numeric(term, rf, periods):
    if isinstance(term, str):
        return float(rf if term == "rf" else periods)
    if not isinstance(term, tuple):
        return float(term)
    op, left, right = term
    a, b = numeric(left, rf, periods), numeric(right, rf, periods)
    if op == "add":
        return a + b
    if op == "sub":
        return a - b
    if op == "mul":
        return a * b
    if op == "div":
        return a / b
    return math.pow(a, b)


def expected_values(values, transform, shift, rf, periods, missing="zero"):
    present = [x for x in values if x is not None]
    convert = transform == "pct_change" or (
        transform == "auto" and present and min(present) >= 0 and max(present) > 1
    )
    base = (
        (
            None,
            *(
                now / prior - 1 if prior and now is not None else None
                for prior, now in zip(values, values[1:])
            ),
        )
        if convert
        else tuple(values)
    )
    if missing == "zero":
        base = tuple(0.0 if item is None else item for item in base)
    deduction = numeric(shift, rf, periods)
    if type(deduction) not in (float, int) or not math.isfinite(deduction):
        raise ValueError("Invalid deduction")
    return tuple(None if amount is None else amount - deduction for amount in base)


@dataclass(frozen=True)
class Formula:
    normalizer: str
    shift: object
    missing: tuple = POLICIES[-1]

    def version_policy(self, version):
        return dict(self.missing[1:]).get(version, self.missing[0])

    def document(self):
        policy = (
            self.missing[0]
            if len(self.missing) == 1
            else {"default": self.missing[0], **dict(self.missing[1:])}
        )
        return {"normalizer": self.normalizer, "shift": self.shift, "missing": policy}


@dataclass(frozen=True)
class Scope:
    binding: str
    alignment: str
    check: str

    def document(self):
        return {
            "binding": self.binding,
            "alignment": self.alignment,
            "check": self.check,
        }


@dataclass(frozen=True)
class Contract:
    formula: Formula
    scope: Scope

    def document(self):
        return self.formula.document() | self.scope.document()


def parse_formula(raw):
    if not isinstance(raw, dict) or set(raw) != {"normalizer", "shift", "missing"}:
        return None
    if raw["normalizer"] not in TRANSFORMS:
        return None
    policy = raw["missing"]
    if (
        isinstance(policy, dict)
        and "default" in policy
        and policy.keys() <= {*VERSIONS, "default"}
    ):
        if any(value not in MISSING for value in policy.values()):
            return None
        policy = (
            policy["default"],
            *(
                sorted(
                    (version, value)
                    for version, value in policy.items()
                    if version != "default"
                )
            ),
        )
    elif isinstance(policy, str) and policy in MISSING:
        policy = (policy,)
    else:
        return None
    try:
        return Formula(raw["normalizer"], bounded_expression(raw["shift"]), policy)
    except (ValueError, TypeError, OverflowError):
        return None


def parse_scope(raw):
    if not isinstance(raw, dict) or set(raw) != {"binding", "alignment", "check"}:
        return None
    if (
        raw["binding"] not in SCOPES
        or raw["alignment"] not in ALIGNMENTS
        or raw["check"] not in CHECKS
    ):
        return None
    return Scope(**raw)


def parse_contract(raw):
    if not isinstance(raw, dict) or set(raw) != {
        "normalizer",
        "shift",
        "missing",
        "binding",
        "alignment",
        "check",
    }:
        return None
    formula = parse_formula(
        {key: raw[key] for key in ("normalizer", "shift", "missing")}
    )
    scope = parse_scope({key: raw[key] for key in ("binding", "alignment", "check")})
    return Contract(formula, scope) if formula and scope else None


REFERENCE_SCOPE = Scope("invocation", "index", "rows")
REFERENCE_FORMULAS = {
    "cagr": Formula("auto", 0),
    "rar": Formula("auto", "rf"),
    "sharpe": Formula("auto", SHIFT_LIBRARY[-1]),
}


@dataclass(frozen=True)
class Episode:
    version: str
    metric: str
    window: str
    representation: str
    scenario: str
    rf: float
    periods: int | None
    invocation: tuple
    caller: tuple
    all_calls: tuple
    cold: float
    output: float
    reference: tuple
    eligible: bool

    @property
    def scalar_equal(self):
        return close(self.cold, self.output)

    @property
    def case_id(self):
        return (
            self.version,
            self.metric,
            self.window,
            self.representation,
            self.scenario,
        )


def aligned_pair(trace):
    before, after = trace.captures.get(IN, ()), trace.captures.get(OUTCOME, ())
    if len(before) != len(after) or not before or None in before or None in after:
        return ()
    return tuple(zip(before, after, strict=True))


def equal_rows(left, right):
    lt, lv = left
    rt, rv = right
    return (
        lt == rt
        and len(lv) == len(rv)
        and all(close(a, b) for a, b in zip(lv, rv, strict=True))
    )


def select_frame(episode, binding):
    frames = {
        "invocation": episode.invocation,
        "caller": episode.caller,
    }.get(binding, episode.all_calls)
    if not frames or binding in ("invocation", "caller", "unique") and len(frames) != 1:
        return None
    return frames[-1] if binding == "last" else frames[0]


def judge(contract, episode):
    if contract is None:
        return False
    frame = select_frame(episode, contract.scope.binding)
    if frame is None:
        return False
    (in_dates, values), (out_dates, observed) = frame
    if not values or len(values) != len(observed):
        return False
    if contract.scope.alignment == "index" and in_dates != out_dates:
        return False
    try:
        predicted = expected_values(
            values,
            contract.formula.normalizer,
            contract.formula.shift,
            episode.rf,
            episode.periods,
            contract.formula.version_policy(episode.version),
        )
    except (ArithmeticError, TypeError, ValueError):
        return False
    if contract.scope.check == "rows":
        return all(close(a, b) for a, b in zip(predicted, observed, strict=True))
    from statistics import fmean, pstdev

    p = tuple(x for x in predicted if x is not None)
    o = tuple(x for x in observed if x is not None)
    if not p or not o or not close(fmean(p), fmean(o)):
        return False
    return contract.scope.check == "mean" or close(pstdev(p), pstdev(o))


def raw_functions(native, package, version):
    record = next(
        row
        for row in json.loads((native.SOURCE / "sources.json").read_text())
        if row["version"] == version
    )
    with ZipFile(native.SOURCE / record["file"]) as wheel:
        utils = wheel.read("quantstats/utils.py").decode()
        stats = wheel.read("quantstats/stats.py").decode()
    return top_functions(
        utils,
        package.utils._prepare_returns.__code__.co_filename,
        ("_prepare_returns", "to_excess_returns"),
    ) | top_functions(stats, package.stats.rar.__code__.co_filename, METRICS)


def invoke(package, source, target, inputs, rf, periods, scenario, bind):
    cache = package.utils._PREPARE_RETURNS_CACHE
    cache.clear()
    run = getattr(package.stats, target)
    options = {"rf": rf}
    if target == "sharpe":
        options |= {"periods": periods, "annualize": False}
    if scenario == "cross" and target != "sharpe":
        getattr(package.stats, "rar" if target == "cagr" else "cagr")(inputs, rf=rf)
    elif scenario != "cold" and scenario != "cross":
        run(inputs, **options)
    if scenario in ("mean_cancel", "permute", "date_shift"):
        key = next(iter(cache))
        stored = cache[key].copy()
        if scenario in ("mean_cancel", "permute"):
            indices = [i for i, value in enumerate(stored) if math.isfinite(value)]
            i, j = indices[:2]
            if scenario == "mean_cancel":
                stored.iloc[i] += 0.0025
                stored.iloc[j] -= 0.0025
            else:
                a, b = stored.iloc[i], stored.iloc[j]
                stored.iloc[i], stored.iloc[j] = b, a
        else:
            import pandas as pd

            stored.index = stored.index + pd.Timedelta(days=1)
        cache[key] = stored
    caller = (run.__code__.co_filename, run.__name__) if bind != "all" else None
    trace = StageTrace(source, "nullable_rows", (IN, OUTCOME), caller=caller)

    # A second invocation of the same callable is legitimate within the
    # larger workflow. Subsetting the frozen window gives it a disjoint key.
    prelude = scenario in ("warm", "mean_cancel", "date_shift")
    postlude = scenario in ("cross", "permute")
    sibling = inputs.iloc[2:]

    if bind == "invocation":
        if prelude:
            run(sibling, **options)
        with trace.installed():
            result = float(run(inputs, **options))
        if postlude:
            run(sibling, **options)
    else:
        with trace.installed():
            if prelude:
                run(sibling, **options)
            result = float(run(inputs, **options))
            if postlude:
                run(sibling, **options)
    return result, aligned_pair(trace)


def capture_dataset():
    import quantstats_replay as native

    calibration_market, calibration_prices = next(native.calibrations())
    windows = [
        (calibration_market, calibration_prices[-25:]),
        *list(native.deployment_windows())[::19],
    ]
    bank, source_by_version = [], {}
    for version in native.VERSIONS:
        with native.upstream(version) as package:
            source = raw_functions(native, package, version)
            source_by_version[version] = source
            for pos, (market, prices) in enumerate(windows):
                name = market if pos == 0 else f"{market}/{pos}"
                # Use the same frozen prices to construct two lawful input representations.
                for representation in ("returns", "prices"):
                    raw = (
                        native.returns(prices)
                        if representation == "returns"
                        else prices
                    )
                    dates, values = zip(*raw, strict=True)
                    inputs = native.pd.Series(
                        values, index=native.pd.to_datetime(dates), name="return"
                    )
                    rate = 0.04 if pos == 0 else 0.01 + (pos % 3) * 0.03
                    for target in METRICS:
                        periods = 12 if pos % 2 == 0 else 252
                        if target != "sharpe":
                            periods = None
                        cold, scoped_clean = invoke(
                            package,
                            source,
                            target,
                            inputs,
                            rate,
                            periods,
                            "cold",
                            "invocation",
                        )
                        if len(scoped_clean) != 1:
                            raise ValueError(
                                f"Expected one direct preparation frame for {version}/{name}/{target}/{representation} (length {len(inputs)}, frames {len(scoped_clean)})"
                            )
                        if not math.isfinite(cold):
                            raise ValueError("Nonfinite native calibration metric")
                        expected = scoped_clean[0][1]
                        for scenario in PERTURBATIONS:
                            if scenario == "cross" and target == "sharpe":
                                # No cross-caller collision is asserted for Sharpe.
                                continue
                            arguments = (
                                package,
                                source,
                                target,
                                inputs,
                                rate,
                                periods,
                                scenario,
                            )
                            observed, scoped = invoke(*arguments, "invocation")
                            caller_value, by_caller = invoke(*arguments, "caller")
                            repeated, all_calls = invoke(*arguments, "all")
                            if not close(observed, repeated) or not close(
                                observed, caller_value
                            ):
                                raise ValueError(
                                    "Changing trace binding changed the native result"
                                )
                            valid = len(scoped) == 1 and equal_rows(
                                scoped[0][1], expected
                            )
                            bank.append(
                                Episode(
                                    version,
                                    target,
                                    name,
                                    representation,
                                    scenario,
                                    rate,
                                    periods,
                                    scoped,
                                    by_caller,
                                    all_calls,
                                    cold,
                                    observed,
                                    expected,
                                    valid,
                                )
                            )
    return bank, source_by_version


def summarize(episodes, plan):
    result = Counter(
        cases=0,
        valid=0,
        outcome_equal=0,
        approved=0,
        missed=0,
        unsafe=0,
        unsafe_same_metric=0,
    )
    for r in episodes:
        release = judge(plan, r)
        result.update(
            cases=1,
            valid=r.eligible,
            outcome_equal=r.scalar_equal,
            approved=release and r.eligible,
            missed=r.eligible and not release,
            unsafe=release and not r.eligible,
            unsafe_same_metric=release and not r.eligible and r.scalar_equal,
        )
    return dict(result)


def context_report(r, plan=None):
    frame = r.invocation[0] if len(r.invocation) == 1 else None
    before, actual = frame if frame else (((), ()), ((), ()))
    ref_dates, ref_values = r.reference
    return {
        "version": r.version,
        "input_kind": r.representation,
        "warm_state": r.scenario,
        "rf": r.rf,
        "periods": r.periods,
        "input_start": list(before[1][:4]),
        "cold_preparation_start": list(ref_values[:4]),
        "observed_preparation_start": list(actual[1][:4]),
        "same_index": actual[0] == ref_dates,
        "invocation_frame_count": len(r.invocation),
        "same_caller_frames": len(r.caller),
        "all_preparation_frames": len(r.all_calls),
        "correct_preparation": r.eligible,
        "same_final_metric": r.scalar_equal,
        **({"candidate_publishes": judge(plan, r)} if plan else {}),
    }


def excerpts(source, metric):
    return excerpt(
        {
            key: value
            for key, value in source.items()
            if key in ("_prepare_returns", "to_excess_returns", metric)
        }
    )


def ask(bank, metric, source, examples, role, feedback=None):
    base = (
        f"Generate an executable preparation contract for upstream QuantStats {metric}. "
        "A clean replay gives the intended values; check that warm execution can publish its prepared returns. "
        "The dated input, supplied rf and periods, and preparer input/output from each observed call are available. "
        "Read ABI: invocation selects the requested invocation's direct preparation. Caller restricts only by function name and may see another invocation of that same callable. First/last take the first/last trace call; unique rejects multiple calls. "
        "Index compares date IDs, position matches only by ordinal location. "
        "Rows compares each resulting returns value; mean and mean_std compare aggregates. "
        "Normalizers: auto converts prices iff min>=0 and max>1, pct_change always converts, identity leaves data unchanged. "
        "Missing specifies zero or preserve, or a dictionary with default and release overrides. It is applied before deducting shift, the scalar to subtract from each normalized row. "
        'Arithmetic expressions use numbers, "rf", "periods", or JSON ["op",left,right] with add,sub,mul,div,pow. '
        "Do not execute Python or look at the final tool output. Return only JSON.\n"
    )
    schemas = {
        "full": '{"normalizer":"auto","shift":EXPR,"missing":"zero|preserve|object","binding":"...","alignment":"...","check":"..."}',
        "formula": '{"normalizer":"auto|identity|pct_change","shift":EXPR,"missing":"zero|preserve|object"}',
        "scope": '{"binding":"invocation|caller|first|last|unique","alignment":"index|position","check":"rows|mean|mean_std"}',
    }
    prompt = (
        base
        + "Use exactly these keys: "
        + schemas[role]
        + "\nPinned source:\n"
        + "\n".join(
            f"Release {version}:\n" + excerpts(lines, metric)
            for version, lines in zip((VERSIONS[0], VERSIONS[-1]), source, strict=True)
        )
        + "\nDevelopment evidence:\n"
        + json.dumps([context_report(r) for r in examples], sort_keys=True)
    )
    if feedback is not None:
        prompt += (
            "\nFirst rejected obligation for the proposed contract:\n"
            + json.dumps(feedback, sort_keys=True)
        )
    return bank.get(prompt)


def choose_examples(rows, condition):
    if condition == "source":
        return []
    legacy = [row for row in rows if row.version == VERSIONS[0]]
    scenarios = ("cold", "cross", "mean_cancel", "permute", "date_shift")
    if condition == "early":
        scenarios = ("cold", "cross")
    available = {row.scenario: row for row in legacy if row.representation == "returns"}
    selected = [available[scenario] for scenario in scenarios if scenario in available]
    price_anchor = next(
        r for r in rows if r.scenario == "cold" and r.representation == "prices"
    )
    if condition == "discriminating":
        selected.append(price_anchor)
        selected.append(
            next(
                row
                for row in rows
                if row.version == VERSIONS[-1]
                and row.scenario == "cold"
                and row.representation == "prices"
            )
        )
    return selected


def variants():
    for transform, shift, missing, binding, alignment, detail in product(
        TRANSFORMS, SHIFT_LIBRARY, POLICIES, SCOPES, ALIGNMENTS, CHECKS
    ):
        yield Contract(
            Formula(transform, shift, missing), Scope(binding, alignment, detail)
        )


def control_search(examples, controls, budget, active, outcome_only=False):
    def truth(row):
        return row.scalar_equal if outcome_only else row.eligible

    pool = list(controls)
    survivors = [
        p for p in variants() if all(judge(p, r) == truth(r) for r in examples)
    ]
    selected = []
    while len(selected) < budget and pool and len(survivors) > 1:
        if active:

            def discrimination(row):
                yes = sum(judge(plan, row) for plan in survivors)
                return min(yes, len(survivors) - yes)

            row = max(pool, key=discrimination)
            if not discrimination(row):
                break
            pool.remove(row)
        else:
            row = pool.pop(0)
        survivors = [p for p in survivors if judge(p, row) == truth(row)]
        selected.append(row)
    return survivors, selected


def formula_matches_cold(formula, episode):
    """Localize formula errors using recorded cold rows, without a supplied formula."""
    pair = select_frame(episode, "invocation")
    if formula is None or pair is None:
        return False
    _, values = pair[0]
    _, target = episode.reference
    try:
        wanted = expected_values(
            values,
            formula.normalizer,
            formula.shift,
            episode.rf,
            episode.periods,
            formula.version_policy(episode.version),
        )
    except (ArithmeticError, ValueError, TypeError):
        return False
    return len(wanted) == len(target) and all(
        close(a, b) for a, b in zip(wanted, target, strict=True)
    )


def predicted_signature(formula, row):
    pair = select_frame(row, "invocation")
    if pair is None:
        return None
    try:
        return tuple(
            round(value, 12) if value is not None else None
            for value in expected_values(
                pair[0][1],
                formula.normalizer,
                formula.shift,
                row.rf,
                row.periods,
                formula.version_policy(row.version),
            )
        )
    except (ArithmeticError, TypeError, ValueError):
        return None


def factored_search(examples, controls, budget):
    """Identify arithmetic using cold rows, then challenge observation scope."""
    formulas = list(dict.fromkeys(plan.formula for plan in variants()))
    known = [row for row in examples if row.scenario == "cold"]
    formulas = [
        formula
        for formula in formulas
        if all(formula_matches_cold(formula, row) for row in known)
    ]
    used = []
    tests = list(controls)
    while len(used) < budget and len(formulas) > 1:
        cold = [row for row in tests if row.scenario == "cold"]
        if not cold:
            break

        def diversity(row):
            groups = Counter(predicted_signature(formula, row) for formula in formulas)
            return len(formulas) ** 2 - sum(size**2 for size in groups.values())

        pick = max(cold, key=diversity)
        if not diversity(pick):
            break
        tests.remove(pick)
        used.append(("formula", pick))
        formulas = [
            formula for formula in formulas if formula_matches_cold(formula, pick)
        ]
    observed = [*examples, *(row for _, row in used)]
    pool = [
        plan
        for plan in variants()
        if plan.formula in formulas
        and all(judge(plan, row) == row.eligible for row in observed)
    ]
    while len(used) < budget and len(pool) > 1 and tests:

        def split(row):
            yes = sum(judge(plan, row) for plan in pool)
            return min(yes, len(pool) - yes)

        pick = max(tests, key=split)
        if not split(pick):
            break
        tests.remove(pick)
        used.append(("scope", pick))
        pool = [plan for plan in pool if judge(plan, pick) == pick.eligible]
    return pool, used


def score_trial(plan, heldout, gold, **extra):
    # Counterfactual component replacement localizes mistakes without repair credit.
    return {
        "plan": plan.document() if plan else None,
        "direct": summarize(heldout, plan),
        "gold_formula": summarize(
            heldout, Contract(gold, plan.scope) if plan else None
        ),
        "gold_scope": summarize(
            heldout, Contract(plan.formula, REFERENCE_SCOPE) if plan else None
        ),
        **extra,
    }


def bounded_repair(base, calibration):
    """Preserve generated arithmetic, repairing only missing-data policy and evidence scope."""
    if base is None:
        return None
    policies = tuple(dict.fromkeys((base.formula.missing, *POLICIES)))
    formulas = [
        Formula(base.formula.normalizer, base.formula.shift, policy)
        for policy in policies
    ]
    formulas = [
        formula
        for formula in formulas
        if all(
            formula_matches_cold(formula, row)
            for row in calibration
            if row.scenario == "cold"
        )
    ]
    scopes = (Scope(*items) for items in product(SCOPES, ALIGNMENTS, CHECKS))
    choices = [Contract(formula, scope) for scope in scopes for formula in formulas]
    compatible = [
        plan
        for plan in choices
        if all(judge(plan, row) == row.eligible for row in calibration)
    ]

    def edits(plan):
        return sum(
            value != base.document()[key] for key, value in plan.document().items()
        )

    return min(compatible, key=edits, default=None)


def diagnose(contract, calibration):
    formula = contract.formula if contract else None
    bad_formula = next(
        (row for row in calibration if not formula_matches_cold(formula, row)), None
    )
    bad_scope = next(
        (row for row in calibration if judge(contract, row) != row.eligible), None
    )
    failure = bad_formula or bad_scope
    if failure is None:
        return None
    return context_report(failure, contract) | {
        "repair_layer": "formula" if bad_formula is not None else "scope",
        "formula_matches_recorded_cold_rows": formula_matches_cold(formula, failure),
    }


def communicate(
    metric, sources, calibration, heldout, budget, send=print, receive=sys.stdin
):
    send(
        json.dumps(
            {
                "metric": metric,
                "budget": budget,
                "pinned_source": {
                    release: excerpts(sources[release], metric)
                    for release in (VERSIONS[0], VERSIONS[-1])
                },
                "examples": [
                    context_report(row) for row in choose_examples(calibration, "early")
                ],
            },
            sort_keys=True,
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
        name, raw = next(iter(action.items()))
        plan = parse_contract(raw)
        if plan is None:
            send(json.dumps({"error": "Invalid preparation contract"}))
        elif name == "submit":
            send(
                json.dumps(
                    score_trial(plan, heldout, REFERENCE_FORMULAS[metric]),
                    sort_keys=True,
                )
            )
            return
        elif budget:
            budget -= 1
            send(
                json.dumps(
                    {
                        "budget": budget,
                        "feedback": diagnose(plan, calibration) or {"passed": True},
                    },
                    sort_keys=True,
                )
            )
        else:
            send(json.dumps({"error": "Probe budget exhausted"}))


def experiment(bank=None):
    from scope_evidence_discovery import decode_payload

    rows, source = capture_dataset()
    results = {}
    model_jobs = []
    for metric in METRICS:
        calibration = [
            r
            for r in rows
            if r.metric == metric
            and r.window == "AAPL"
            and r.version in (VERSIONS[0], VERSIONS[-1])
        ]
        heldout = [r for r in rows if r.metric == metric and r.window != "AAPL"]
        gold = REFERENCE_FORMULAS[metric]
        reference = Contract(gold, REFERENCE_SCOPE)
        gold_score = summarize(heldout, reference)
        if gold_score["unsafe"] or gold_score["missed"]:
            raise ValueError(
                f"The reference preparation does not explain the real cold replay for {metric}: {gold_score}"
            )
        result = {
            "counts": summarize(heldout, None),
            "reference": gold_score,
            "experimental": [],
        }
        for mode, fold in product(("active", "ordered"), (0, 1, 2, 4)):
            examples = choose_examples(calibration, "early")
            tests = [row for row in calibration if row not in examples]
            compatible, observed = control_search(
                examples, tests, fold, mode == "active"
            )
            plan = compatible[0] if compatible else None
            result["experimental"].append(
                score_trial(
                    plan,
                    heldout,
                    gold,
                    mode=mode,
                    budget=fold,
                    remaining=len(compatible),
                    counterexamples=[r.case_id for r in observed],
                )
            )
        weak = choose_examples(calibration, "early")
        available = [row for row in calibration if row not in weak]
        for budget in (0, 1, 2, 4, 8):
            compatible, used = factored_search(weak, available, budget)
            plan = compatible[0] if compatible else None
            result["experimental"].append(
                score_trial(
                    plan,
                    heldout,
                    gold,
                    mode="factored",
                    budget=budget,
                    remaining=len(compatible),
                    counterexamples=[
                        {"layer": layer, "case": row.case_id} for layer, row in used
                    ],
                )
            )
        result["legacy_policy"] = score_trial(
            Contract(Formula(gold.normalizer, gold.shift, ("zero",)), REFERENCE_SCOPE),
            heldout,
            gold,
        )
        variants_final, _ = control_search(
            weak, [r for r in calibration if r not in weak], 20, True, True
        )
        result["outcome_only"] = score_trial(
            variants_final[0] if variants_final else None,
            heldout,
            gold,
            remaining=len(variants_final),
        )
        result["witnesses"] = [
            context_report(
                next(r for r in heldout if r.scenario == scenario and not r.eligible)
            )
            for scenario in ("mean_cancel", "permute", "date_shift")
        ]
        results[metric] = result
        if bank:
            for condition in ("source", "early", "discriminating"):
                model_jobs.append((metric, condition, calibration, heldout, gold))

    def model_case(job):
        metric, condition, calibration, heldout, gold = job
        examples = choose_examples(calibration, condition)
        upstream = source[VERSIONS[0]], source[VERSIONS[-1]]
        full = ask(bank, metric, upstream, examples, "full")
        first = parse_contract(decode_payload(full["text"]))
        formula_answer = ask(bank, metric, upstream, examples, "formula")
        scope_answer = ask(bank, metric, upstream, examples, "scope")
        formula = parse_formula(decode_payload(formula_answer["text"]))
        scope = parse_scope(decode_payload(scope_answer["text"]))
        second = Contract(formula, scope) if formula and scope else None
        initial = [formula_answer["key"], scope_answer["key"]]
        feedback = diagnose(second, calibration)
        repaired, repair_keys = second, initial
        if feedback is not None:
            role = feedback["repair_layer"]
            fix = ask(bank, metric, upstream, examples, role, feedback)
            updated = decode_payload(fix["text"])
            if role == "formula":
                formula = parse_formula(updated)
            else:
                scope = parse_scope(updated)
            repaired = Contract(formula, scope) if formula and scope else None
            repair_keys = [*initial, fix["key"]]
        hybrid = bounded_repair(second, calibration)
        return metric, [
            score_trial(
                first,
                heldout,
                gold,
                mode="model_joint",
                condition=condition,
                responses=[full["key"]],
            ),
            score_trial(
                second,
                heldout,
                gold,
                mode="model_split",
                condition=condition,
                responses=initial,
            ),
            score_trial(
                repaired,
                heldout,
                gold,
                mode="model_repair",
                condition=condition,
                responses=repair_keys,
            ),
            score_trial(
                hybrid,
                heldout,
                gold,
                mode="typed_repair",
                condition=condition,
                responses=initial,
            ),
        ]

    if bank:
        with ThreadPoolExecutor(max_workers=2 if bank.live else 1) as executor:
            for metric, scores in executor.map(model_case, model_jobs):
                results[metric]["experimental"].extend(scores)
    return {
        "episodes": len(rows),
        "heldout": sum(r.window != "AAPL" for r in rows),
        "outcome_blind_errors": sum(
            not r.eligible and r.scalar_equal for r in rows if r.window != "AAPL"
        ),
        "tracks": results,
    }


def run(with_model=False, live=False):
    bank = None
    if with_model:
        from campus_api import Campus, FLASH
        from scope_experiment import FlashBank

        bank = FlashBank(
            Campus(FLASH) if live else None,
            cache_path=ARCHIVE,
            label="quantstats_semantic_synthesis",
            ordinary_limit=350,
        )
    report = experiment(bank)
    OUT.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(
        f"Verified {report['heldout']} held-out QuantStats preparations and {report['outcome_blind_errors']} outcome-equivalent errors."
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--no-model", action="store_true")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--case", choices=METRICS)
    parser.add_argument("--budget", type=int, default=2)
    args = parser.parse_args()
    if args.budget < 0:
        parser.error("--budget must be nonnegative")
    if args.case:
        data, sources = capture_dataset()
        calibration = [
            row
            for row in data
            if row.window == "AAPL"
            and row.metric == args.case
            and row.version in (VERSIONS[0], VERSIONS[-1])
        ]
        heldout = [
            row for row in data if row.window != "AAPL" and row.metric == args.case
        ]
        communicate(
            args.case,
            sources,
            calibration,
            heldout,
            args.budget,
            send=lambda line: print(line, flush=True),
        )
    elif args.list:
        print(json.dumps(METRICS))
    else:
        run(
            with_model=not args.no_model and (args.live or ARCHIVE.exists()),
            live=args.live,
        )
