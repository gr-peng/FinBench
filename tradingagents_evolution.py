"""Replay durable TradingAgents boundary repairs under controlled provider-contract changes."""

import argparse
import io
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from functools import cache
from tempfile import TemporaryDirectory

import pandas as pd

import tradingagents_replay as trading
from benchmark import stable
from campus_api import Campus, FLASH
from native_route_bench import OUT as RESULTS
from scope_experiment import FlashBank
from surface_refinement import conflicts, smallest_extensions

OUT = RESULTS / "tradingagents_evolution.json"
ARCHIVE = RESULTS / "tradingagents_evolution_responses.jsonl"
BASE = {"endpoint", "ticker", "requested_day"}
CATALOG = BASE | {"adapter_release", "boundary_mode"}
START = "2025-05-05"
DIAGNOSIS_DAY = "2025-05-08"
POLICIES = ("frozen", "natural", "independent", "full_surface")
# The first configuration is the captured Yahoo protocol. Subsequent changes to
# the provider cutoff semantics are controlled changes, with the same price rows.
VERSIONS = (
    ("A", "exclusive", "A", "exclusive"),
    ("A", "exclusive", "B", "inclusive"),
    ("A", "exclusive", "B", "exclusive"),
    ("C", "inclusive", "B", "exclusive"),
    ("C", "exclusive", "D", "inclusive"),
    ("D", "inclusive", "D", "exclusive"),
)


@dataclass(frozen=True)
class View:
    endpoint: str
    ticker: str
    requested_day: str
    adapter_release: str
    boundary_mode: str

    @property
    def key(self):
        return stable(
            "trading/provider",
            self.endpoint,
            self.ticker,
            self.requested_day,
            self.adapter_release,
            self.boundary_mode,
        )[:16]

    def project(self, fields):
        return tuple((name, getattr(self, name)) for name in sorted(fields))

    def difference(self, other):
        return {name for name in CATALOG if getattr(self, name) != getattr(other, name)}


@dataclass(frozen=True)
class Receipt:
    view: View
    action: int


@cache
def replay(view, offset):
    """Execute the real wrapper with a typed day offset and the specified provider stub."""
    capture = []
    frame = trading.chart(view.ticker)
    cutoff = view.requested_day
    correct_dates = trading.days(frame.index[frame.index <= cutoff])
    with TemporaryDirectory(prefix="finharness-evolution-") as folder:
        cached, ranged = trading.compile_tools(
            view.ticker,
            folder,
            "after",
            capture,
            today=cutoff,
            offsets={**dict.fromkeys(("cache", "range"), 1), view.endpoint: offset},
            inclusive=(view.endpoint,) if view.boundary_mode == "inclusive" else (),
        )
        if view.endpoint == "cache":
            returned = trading.days(cached(view.ticker, cutoff)["Date"])
        else:
            correct_dates = tuple(day for day in correct_dates if day >= START)
            csv = ranged(view.ticker, START, cutoff)
            returned = trading.days(
                pd.read_csv(io.StringIO(csv), comment="#", index_col=0).index
            )
    provider_rows = capture[0]["provider_rows"]
    return {
        "exact": returned == correct_dates and provider_rows == correct_dates,
        "returned_exact": returned == correct_dates,
        "offset": offset,
        "future_returned": sum(day > cutoff for day in returned),
        "future_provider": sum(day > cutoff for day in provider_rows),
        "missing_returned": len(set(correct_dates) - set(returned)),
    }


def certify(view):
    offsets = [offset for offset in (0, 1) if replay(view, offset)["exact"]]
    if len(offsets) != 1:
        raise ValueError(
            "The diagnostic session must distinguish the two endpoint offsets"
        )
    return Receipt(view, offsets[0])


def deployments_for(version, ticker="AAPL", when=DIAGNOSIS_DAY):
    return (
        View("cache", ticker, when, *version[:2]),
        View("range", ticker, when, *version[2:]),
    )


def request(bank, receipts, fields):
    visible = [
        dict(list(item.view.project(fields)) + [("verified_day_offset", item.action)])
        for item in receipts
    ]
    prompt = (
        "Repair the date-boundary adapter in a market data harness. The caller always requests the final session "
        "inclusively. Verified replays identify when the upstream request needs 0 or 1 additional calendar days. "
        "A repair applies to future provider settings, ticker symbols, and both callers, so avoid fitting a specific date "
        "or ticker when a contract-level feature explains the observations. Return one JSON object with keys field, offsets, "
        "default. field is one listed observable field or null for a constant rule; offsets maps field values to 0 or 1; "
        "default is the integer offset to use for unmatched values or a constant rule. With null use an empty map. "
        "Output only JSON. Observable fields: "
        + ", ".join(sorted(fields))
        + "\nVerified replays:\n"
        + json.dumps(visible, sort_keys=True)
    )
    response = bank.get(prompt)
    raw = (response["text"] or "").strip()
    if raw.startswith("```") and raw.endswith("```"):
        raw = raw.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
    try:
        rule = json.loads(raw)
    except json.JSONDecodeError:
        rule = None
    if not (
        isinstance(rule, dict)
        and set(rule) == {"field", "offsets", "default"}
        and (
            rule["field"] is None
            or isinstance(rule["field"], str)
            and rule["field"] in fields
        )
        and isinstance(rule["offsets"], dict)
        and (rule["field"] is not None or not rule["offsets"])
        and all(
            type(value) is int and value in (0, 1)
            for value in [rule["default"], *rule["offsets"].values()]
        )
    ):
        rule = None
    return rule, response["billing_id"]


def day_offset(rule, view):
    if rule["field"] is None:
        return rule["default"]
    return rule["offsets"].get(getattr(view, rule["field"]), rule["default"])


def natural_probe(current, previous, fields):
    return min(
        current,
        key=lambda view: (
            min(len(view.difference(item.view) & fields) for item in previous),
            -min(len(view.difference(item.view)) for item in previous),
            view.endpoint,
        ),
    )


def followup(first, previous, remaining, independent):
    """Use a one-coordinate intervention to disambiguate changes that occurred together."""
    if independent:
        related = [
            r
            for r in previous
            if r.action != first.action
            and r.view.project(BASE) == first.view.project(BASE)
        ]
        ambiguous = [r for r in related if len(first.view.difference(r.view)) > 1]
        if ambiguous:
            older = min(
                ambiguous,
                key=lambda r: (len(first.view.difference(r.view)), r.view.key),
            )
            fields = sorted(first.view.difference(older.view))
            # Hold the first changed coordinate at the older value and re-run the new setting.
            key = fields[0]
            return replace(first.view, **{key: getattr(older.view, key)}), key
    return remaining, None


def validate_heldout(version, state, diagnosis_day=DIAGNOSIS_DAY):
    restored = json.loads(json.dumps(state))
    output = []
    for ticker in ("MSFT", "SPY"):
        for when in ("2025-05-15", "2025-05-16"):
            if when == diagnosis_day:
                raise ValueError("Diagnostic day must be unseen in deployment scoring")
            for view in deployments_for(version, ticker, when):
                output.append(
                    {
                        "key": view.key,
                        "ticker": ticker,
                        "day": when,
                        "endpoint": view.endpoint,
                        **replay(view, day_offset(restored["rule"], view)),
                    }
                )
    return output


def trajectory(policy, bank):
    exposed = set(CATALOG if policy == "full_surface" else BASE)
    active = {"field": None, "offsets": {}, "default": 1}
    previous = [certify(view) for view in deployments_for(VERSIONS[0])]
    records = []
    for index, version in enumerate(VERSIONS[1:], 1):
        available = deployments_for(version)
        first_view = natural_probe(available, previous, exposed)
        first = certify(first_view)
        other = next(view for view in available if view != first_view)
        second_view, intervened = followup(
            first, previous, other, policy in {"independent", "full_surface"}
        )
        newly_verified = (first, certify(second_view))
        previous.extend(item for item in newly_verified if item not in previous)
        witnesses = conflicts(previous, exposed)
        minimal = smallest_extensions(witnesses)
        added = ()
        response = None
        accepted = False
        if policy != "frozen" and minimal:
            added = minimal[0]
            exposed.update(added)
            if not all(
                day_offset(active, item.view) == item.action for item in previous
            ):
                proposal, response = request(bank, previous, exposed)
                if proposal is not None and all(
                    day_offset(proposal, r.view) == r.action for r in previous
                ):
                    active = proposal
                    accepted = True
        state = {"version": index, "available_fields": sorted(exposed), "rule": active}
        scores = validate_heldout(version, state)
        records.append(
            {
                "version": index,
                "state": state,
                "learned_fields": added,
                "certificates": [
                    {"left": left, "right": right, "different_fields": sorted(diff)}
                    for left, right, diff in witnesses
                ],
                "replays": [
                    {
                        "call": r.view.key,
                        "endpoint": r.view.endpoint,
                        "offset": r.action,
                    }
                    for r in newly_verified
                ],
                "intervention": intervened,
                "model_response": response,
                "accepted": accepted,
                "holdout": scores,
            }
        )
    return records


def run(live=False, workers=1):
    trading.verify_sources()
    bank = FlashBank(
        Campus(FLASH) if live else None,
        cache_path=ARCHIVE,
        label="tradingagents_evolution",
        ordinary_limit=512,
    )
    with ThreadPoolExecutor(max_workers=workers) as pool:
        traces = dict(
            zip(
                POLICIES,
                pool.map(lambda policy: trajectory(policy, bank), POLICIES),
                strict=True,
            )
        )
    summary = {}
    for policy, records in traces.items():
        scores = [row for stage in records for row in stage["holdout"]]
        summary[policy] = {
            "exact": sum(row["exact"] for row in scores),
            "total": len(scores),
            "future_returned": sum(row["future_returned"] for row in scores),
            "future_provider": sum(row["future_provider"] for row in scores),
            "versions_exact": sum(
                all(row["exact"] for row in stage["holdout"]) for stage in records
            ),
            "accepted": sum(record["accepted"] for record in records),
            "model_calls": sum(
                record["model_response"] is not None for record in records
            ),
            "extra_fields": sorted(
                set(records[-1]["state"]["available_fields"]) - BASE
            ),
        }
    OUT.write_text(
        json.dumps(
            {"protocol": VERSIONS, "summary": summary, "traces": traces},
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    print(json.dumps(summary, sort_keys=True), flush=True)
    return summary


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--live", action="store_true")
    cli.add_argument("--workers", type=int, default=1)
    args = cli.parse_args()
    run(live=args.live, workers=args.workers)
