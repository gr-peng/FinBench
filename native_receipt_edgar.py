"""Measure scoped reject certificates across actual EdgarTools revenue revisions."""

import argparse
import asyncio
from collections import Counter, defaultdict
import json
from statistics import median
from time import perf_counter_ns

import edgartools_release_panel as panel
from native_receipt_quantstats import Ranking, consumed, issued, save, load, r


REPORT = panel.OUT.with_name("edgartools_native_decision_receipts.json")
TIMING = panel.OUT.with_name("edgartools_native_decision_receipt_timing.json")
DEV_ISSUERS = ("AAPL", "ALL", "AMZN", "MSFT")
FAMILIES = ("annual_recent", "annual_previous", "quarter_recent", "quarter_previous")
ORDERS = {
    "annual_first": FAMILIES,
    "quarter_first": (*FAMILIES[2:], *FAMILIES[:2]),
}
EARLY, REGRESSION, RELEASE_BEFORE_FIX, FIX = panel.REVISIONS
ROUTES = {
    "regression_then_fix": (EARLY, RELEASE_BEFORE_FIX, FIX),
    "pre_release_regression": (EARLY, REGRESSION, RELEASE_BEFORE_FIX),
    "stable_fix": (FIX, FIX, FIX),
    "stable_regression": (RELEASE_BEFORE_FIX, RELEASE_BEFORE_FIX, RELEASE_BEFORE_FIX),
}


def batches(cases):
    grouped = defaultdict(lambda: defaultdict(list))
    for case in cases:
        grouped[case.ticker][case.period].append(case)
    result, exclusions = {}, {}
    for ticker, periods in grouped.items():
        n = min(len(periods["annual"]), len(periods["quarterly"]))
        if n < 4:
            exclusions[ticker] = {period: len(rows) for period, rows in periods.items()}
            continue
        a, q = (periods[period][-n:] for period in ("annual", "quarterly"))
        result[ticker] = [dict(zip(FAMILIES, (a[i], a[i-1], q[i], q[i-1]))) for i in range(1, n)]
    return result, exclusions


def tagged(case):
    return case.accession, case.period


def series_to_test(case, outcome):
    value = outcome["value"]
    return dict(ok=value == case.expected, value={"reported": value, "period": outcome["reported_period"]}, native_calls=1)


async def captured(cases):
    facts = {}
    frozen = {(row["accession"], row["period"]): row for row in load(panel.OUT)["rows"]}
    if len(frozen) != len(cases):
        raise ValueError("The pinned SEC case catalog changed")
    for case in cases:
        key = tagged(case)
        outcome = await panel.capture(case)
        if outcome != frozen[key]:
            raise ValueError("Pinned upstream code failed to reproduce the audited SEC revenue panel")
        facts[key] = {release: series_to_test(case, value) for release, value in outcome["outputs"].items()}
    return facts


def aggregate(facts, groups):
    prior = {family: [facts[tagged(batch[family])][EARLY]["ok"] for ticker in DEV_ISSUERS
                     for batch in groups[ticker]] for family in FAMILIES}
    needs = dict.fromkeys(FAMILIES, 1)
    fixed_methods = [(f"{order}/{mode}", order, "fixed", mode) for order in ORDERS
                     for mode in ("raw", "verdict")]
    adaptive = [(f"{strategy}/{mode}", "annual_first", strategy, mode)
                for mode in ("verdict", "witness") for strategy in ("history", "decay", "explore")]
    methods = [*fixed_methods, *adaptive, ("oracle", "annual_first", "fixed", "witness")]
    scores, phases = {}, {}
    for route, releases in ROUTES.items():
        scores[route] = {name: Counter() for name, *_ in methods}
        phases[route] = {str(i): {name: Counter() for name, *_ in methods} for i in range(len(releases))}
        for ticker, deals in groups.items():
            if ticker in DEV_ISSUERS:
                continue
            learners = {name: Ranking(prior, needs, strategy) for name, _, strategy, _ in methods}
            namespace = f"edgar/{route}/{ticker}"
            for index, deal in enumerate(deals):
                phase = min(len(releases) - 1, len(releases)*index // len(deals))
                release = releases[phase]
                truth = {f: facts[tagged(case)][release] for f, case in deal.items()}
                scope = r.commitment({f: tagged(case) for f, case in deal.items()})
                expected = all(row["ok"] for row in truth.values())
                for name, layout, _, mode in methods:
                    order = (tuple(sorted(FAMILIES, key=lambda f: truth[f]["ok"])) if name == "oracle"
                             else learners[name].order(ORDERS[layout], index))
                    receipt, calls = issued(namespace, index, scope, FAMILIES, order, mode, truth.__getitem__)
                    approved, evidence = consumed(receipt, namespace, index, scope, FAMILIES, order, mode)
                    if approved != expected or any(truth[f]["ok"] != ok for f, ok in evidence):
                        raise ValueError("The receipt invalidated the native release decision")
                    learners[name].update(evidence)
                    measure = dict(batches=1, accepts=approved, native_calls=calls, bytes=len(r.encoding(receipt)))
                    scores[route][name].update(measure)
                    phases[route][str(phase)][name].update(measure)
    return dict(prior=prior, routes=ROUTES, phase_totals=phases, totals=scores)


def executable(case, release):
    helpers, path = panel.history.REVISIONS[release]
    return panel.native.load_tool(helpers, case.frames, trends=panel.native.SOURCE / path)


def live_checks(group, release, runner):
    calls = {family: executable(case, release) for family, case in group.items()}

    def read(family):
        case = group[family]
        value = runner.run(calls[family](case.ticker, concepts=["revenue"], period=case.period, periods=1))
        rows = value.get("trends", {}).get("revenue", {}).get("values", [])
        if len(rows) > 1:
            raise ValueError("Expected at most one report value")
        result = {"value": int(rows[0]["value"]) if rows else None, "reported_period": rows[0]["period"] if rows else None}
        return series_to_test(case, result)

    return read


def timed(groups, known, rounds):
    modes = ("raw", "raw_projected", "verdict", "witness")
    data = {mode: [] for mode in modes}
    holdout = [plans[0] for key, plans in groups.items() if key not in DEV_ISSUERS]
    with asyncio.Runner() as runner:
        for release in (RELEASE_BEFORE_FIX, FIX):
            for view, group in enumerate(holdout * rounds):
                reader = live_checks(group, release, runner)
                scope = r.commitment({f: tagged(case) for f, case in group.items()})
                order = ORDERS["quarter_first"] if view % 2 else ORDERS["annual_first"]
                expected = all(known[tagged(case)][release]["ok"] for case in group.values())
                for shift in range(len(modes)):
                    mode = modes[(view + shift) % len(modes)]
                    t0 = perf_counter_ns()
                    receipt, calls = issued("edgar/timing", view, scope, FAMILIES, order, mode, reader)
                    encoded = r.encoding(receipt)
                    answer, _ = consumed(json.loads(encoded), "edgar/timing", view, scope, FAMILIES, order, mode)
                    elapsed = perf_counter_ns() - t0
                    if answer != expected:
                        raise ValueError("A live EdgarTools approval differs from the audited release")
                    data[mode].append(dict(release=release, scope=scope, approved=answer, order=order,
                                           calls=calls, bytes=len(encoded), elapsed_ns=elapsed))
    return dict(summary={mode: dict(observations=len(rows), calls=sum(row["calls"] for row in rows),
                                    median_ms=median(row["elapsed_ns"] for row in rows) / 1e6,
                                    median_bytes=median(row["bytes"] for row in rows)) for mode, rows in data.items()},
                measurements=data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--record", action="store_true")
    action.add_argument("--timing", type=int, nargs="?", const=2)
    action.add_argument("--record-timing", nargs="?", const=2, type=int)
    args = parser.parse_args()
    rounds = args.timing if args.record_timing is None else args.record_timing
    if rounds is not None and rounds < 1:
        parser.error("Expected a positive number of timing rounds")
    panel.verify_inputs()
    cases = panel.cases()
    groups, excluded = batches(cases)
    known = asyncio.run(captured(cases))
    if rounds is not None:
        timings = timed(groups, known, rounds)
        if args.record_timing is not None:
            save(TIMING, timings)
        print(json.dumps(timings["summary"]))
    else:
        data = aggregate(known, groups)
        data.update(development_issuers=DEV_ISSUERS, source_reports=len(known),
                    holdout_issuers=[t for t in groups if t not in DEV_ISSUERS], excluded=excluded,
                    batches_per_issuer={t: len(v) for t, v in groups.items()},
                    source_digest=r.commitment(load(panel.OUT)))
        result = json.loads(r.encoding(data))
        if args.record:
            save(REPORT, result)
        elif result != load(REPORT):
            raise ValueError("The native EdgarTools receipt results changed")
        for name, models in result["totals"].items():
            print(name, {method: (counts["native_calls"], counts["bytes"]) for method, counts in models.items()})


if __name__ == "__main__":
    main()
