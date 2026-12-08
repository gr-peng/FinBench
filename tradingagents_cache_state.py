"""Validate an evolved TradingAgents rule against warm caches from prior provider states."""

import datetime as dt
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

import tradingagents_replay as trading
from benchmark import stable
from native_route_bench import OUT as RESULTS
from tradingagents_evolution import BASE, OUT as EVOLUTION, View, day_offset

OUT = RESULTS / "tradingagents_cache_state.json"
DAY = "2025-05-08"
POLICIES = ("shared", "release", "learned_fields", "separate_every_epoch")
# The input price rows stay fixed. The first case starts with the originally
# reported TradingAgents omission; the second seeds a too-wide snapshot.
TRANSITIONS = (
    ("legacy_missing_day", "exclusive", 0, "inclusive", "A"),
    ("stale_future_day", "inclusive", 1, "exclusive", "A"),
    ("compatible_release", "exclusive", 1, "exclusive", "B"),
)


def namespace(folder, view, policy, epoch, learned):
    if policy == "shared":
        key = ()
    elif policy == "release":
        key = (view.adapter_release,)
    elif policy == "learned_fields":
        key = tuple(getattr(view, name) for name in sorted(learned))
    else:
        key = (str(epoch),)
    return str(Path(folder) / stable(policy, *key)[:20])


def execute(view, offset, folder):
    requests = []
    load, _ = trading.compile_tools(
        view.ticker,
        folder,
        "after",
        requests,
        today=view.requested_day,
        offsets={"cache": offset, "range": 1},
        inclusive=("cache",) if view.boundary_mode == "inclusive" else (),
    )
    data = load(view.ticker, view.requested_day)
    provider_end = (
        dt.date.fromisoformat(view.requested_day) + dt.timedelta(days=offset)
    ).isoformat()
    five_year_start = (
        (pd.Timestamp(view.requested_day) - pd.DateOffset(years=5)).date().isoformat()
    )
    path = (
        Path(folder) / f"{view.ticker}-YFin-data-{five_year_start}-{provider_end}.csv"
    )
    snapshot = trading.days(pd.read_csv(path)["Date"])
    result = trading.days(data["Date"])
    frame = trading.chart(view.ticker)
    truth = trading.days(frame.index[frame.index <= view.requested_day])
    return {
        "returned_exact": result == truth,
        "cached_exact": snapshot == truth,
        "missing_returned": len(set(truth) - set(result)),
        "future_cached": sum(day > view.requested_day for day in snapshot),
        "future_returned": sum(day > view.requested_day for day in result),
        "cache_hit": len(requests) == 0,
        "provider_calls": len(requests),
        "offset": offset,
    }


def transition(ticker, case, policy, state):
    name, before, offset, after, release = case
    prior = View("cache", ticker, DAY, "A", before)
    newer = View("cache", ticker, DAY, release, after)
    # Re-load the actual accepted refinement policy from its saved representation.
    state = json.loads(json.dumps(state))
    learned = set(state["available_fields"]) - BASE
    with TemporaryDirectory(prefix="finharness-warm-cache-") as folder:
        seed_path = namespace(folder, prior, policy, 0, learned)
        target_path = namespace(folder, newer, policy, 1, learned)
        seeded = execute(prior, offset, seed_path)
        current = execute(newer, day_offset(state["rule"], newer), target_path)
    return {
        "ticker": ticker,
        "case": name,
        "policy": policy,
        "seeded": seeded,
        "current": current,
    }


def run():
    trading.verify_sources()
    prior_eval = json.loads(EVOLUTION.read_text())
    state = prior_eval["traces"]["independent"][-1]["state"]
    rows = [
        transition(ticker, case, policy, state)
        for ticker in ("AAPL", "MSFT", "SPY")
        for case in TRANSITIONS
        for policy in POLICIES
    ]
    summary = {}
    for policy in POLICIES:
        seq = [row["current"] for row in rows if row["policy"] == policy]
        summary[policy] = {
            "tests": len(seq),
            **{
                metric: sum(r[metric] for r in seq)
                for metric in (
                    "returned_exact",
                    "cached_exact",
                    "cache_hit",
                    "provider_calls",
                    "missing_returned",
                    "future_cached",
                    "future_returned",
                )
            },
        }
    OUT.write_text(
        json.dumps(
            {"state": state, "summary": summary, "rows": rows}, sort_keys=True, indent=2
        )
        + "\n"
    )
    print(json.dumps(summary, sort_keys=True), flush=True)
    return summary


if __name__ == "__main__":
    run()
