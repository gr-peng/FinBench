"""Acquire verified actions through potentially faulty and correlated replay channels."""

from collections import Counter
from dataclasses import dataclass

from receipt_consensus import (
    Report,
    fits,
    possible_actions,
    source_edges,
    unavoidable_faults,
)

METHODS = (
    "single_report",
    "independent_majority",
    "provenance",
    "provenance_sentinel",
    "naive_retries",
    "grouped_retries",
)
DISTINCT = tuple((f"channel{i}", f"source{i}") for i in range(3))
RETRIES = tuple((channel, "source0") for channel, _ in DISTINCT)


@dataclass(frozen=True)
class Outcome:
    labels: dict
    reports: tuple
    trace: tuple
    blamed_sources: frozenset
    inconsistent: bool


def acquire(
    views,
    fetch,
    method,
    available,
    actions,
    *,
    fault_budget=1,
    prior=None,
    replay_budget=None,
    challenge_limit=1,
):
    """Take at most one report per transport and view, grouping correlated transports."""
    if method not in METHODS or fault_budget < 0:
        raise ValueError("Invalid replay protocol")
    if replay_budget is not None and replay_budget < 0:
        raise ValueError("Replay budget must be nonnegative")
    if challenge_limit is not None and challenge_limit < 0:
        raise ValueError("Challenge limit must be nonnegative")
    channels = RETRIES if method.endswith("retries") else DISTINCT
    if method == "single_report":
        channels = channels[:1]
    global_policy = method in {"provenance", "provenance_sentinel", "grouped_retries"}
    trace = list(prior.trace) if prior is not None else []
    reports = list(prior.reports) if prior is not None else []
    unavailable = {r["channel"] for r in trace if r["transport"] == "unavailable"}
    labels = {}
    bad_sources = frozenset()
    inconsistent = False
    checks = sum(r["sentinel"] for r in trace)
    tried = {(r["view"], r["channel"]) for r in trace}
    while True:
        if global_policy:
            edges = source_edges(reports, available)
            if not fits(edges, fault_budget):
                inconsistent = True
                labels = {}
                break
            bad_sources = unavoidable_faults(reports, available, fault_budget)
            labels = {}
            for view in views:
                options = possible_actions(
                    reports, view, available, actions, fault_budget
                )
                if len(options) == 1:
                    labels[view.key] = options[0]
        else:
            threshold = 1 if method == "single_report" else fault_budget + 1
            for view in views:
                choices = Counter(
                    report.action for report in reports if report.view.key == view.key
                )
                winners = [
                    action for action, count in choices.items() if count >= threshold
                ]
                if len(winners) == 1:
                    labels[view.key] = winners[0]

        if replay_budget is not None and len(trace) >= replay_budget:
            break
        request = next(
            (
                (view, channel, source)
                for view in views
                if view.key not in labels
                for channel, source in channels
                if (view.key, channel) not in tried
                and source not in bad_sources
                and channel not in unavailable
            ),
            None,
        )
        if (
            request is None
            and method == "provenance_sentinel"
            and (challenge_limit is None or checks < challenge_limit)
            and len(labels) == len(views)
        ):
            # A label inferred by exhausting the fault budget can rest on only
            # one observed vote. Spend one unused read to challenge that saving.
            request = next(
                (
                    (view, channel, source)
                    for view in views
                    if len(
                        {
                            r.source
                            for r in reports
                            if r.view.key == view.key and r.action == labels[view.key]
                        }
                    )
                    <= fault_budget
                    for channel, source in channels
                    if (view.key, channel) not in tried
                    and source not in bad_sources
                    and channel not in unavailable
                ),
                None,
            )
            checks += request is not None
        if request is None:
            break
        view, channel, source = request
        tried.add((view.key, channel))
        action = fetch(view, source)
        trace.append(
            {
                "view": view.key,
                "channel": channel,
                "source": source,
                "transport": "unavailable" if action is None else "received",
                "action": action,
                "sentinel": view.key in labels,
            }
        )
        if action is None:
            unavailable.add(channel)
        else:
            if action not in actions:
                raise ValueError("Receipt does not use an authorized action")
            identity = channel if method == "naive_retries" else source
            reports.append(Report(view, identity, action))
    return Outcome(labels, tuple(reports), tuple(trace), bad_sources, inconsistent)
