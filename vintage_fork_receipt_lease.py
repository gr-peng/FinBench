"""Meter finite cache leases separately from individual receipt checks."""

from collections import Counter
from dataclasses import dataclass
from functools import reduce
from operator import or_

import vintage_fork_receipt_epochs as epochs


STRATEGIES = ("conditional", "buy_first", "break_even", "history")


@dataclass(frozen=True)
class Visit:
    order: epochs.Order
    window: int
    required_fields: int


@dataclass(frozen=True)
class Lease:
    notice: int
    fields: int
    selector: tuple
    receipt: epochs.Receipt
    expiration: int

    def covers(self, notice, fields, window):
        return (notice == self.notice and window < self.expiration
                and epochs.projection(fields, self.fields) == self.selector)


def grant(visit, cached, fields, check_scope=True, release_deadline=False):
    """Authority binds the request class, a full receipt and the next permitted change."""
    order = visit.order
    request = order.request
    if cached is None or cached.identity() != order.receipt.identity():
        return None
    if check_scope and visit.required_fields & ~fields:
        return None
    end = 2 * request.edition + 2 if release_deadline else visit.window + 1
    return Lease(request.notice, fields, epochs.projection(request.fields, fields), cached, end)


def rent_count_to_buy(lease_fee, stamp_fee):
    return (lease_fee - 1) // stamp_fee


def policy_choice(strategy, paid_hits, recent_visits, fees):
    if strategy == "conditional":
        return False
    if strategy == "buy_first":
        return True
    if strategy == "break_even":
        return paid_hits >= rent_count_to_buy(fees["lease"], fees["stamp"])
    if strategy == "history":
        return (recent_visits - paid_hits) * fees["stamp"] > fees["lease"]
    raise ValueError("Unknown lease purchase policy")


def settle_stream(visits, strategy, fees, capacity, *, check_scope=True, release_deadline=False, aggressive=False):
    """Plan using public request history and settle against independent authority."""
    harness = epochs.Harness(epochs.Rule("factored", "conditional"), capacity)
    active = []
    past_activity = Counter()
    activity, rents, credits = Counter(), Counter(), Counter()
    current_window = None
    totals, trace = Counter(), []
    for visit in visits:
        order = visit.order
        request = order.request
        actual = order.receipt
        if current_window != visit.window:
            current_window = visit.window
            past_activity, activity = activity, Counter()
            rents, credits = Counter(), Counter()
            active = [lease for lease in active if lease.expiration > visit.window]
        harness.receive(request.announced)
        candidate = harness.candidate(request)
        mask = reduce(or_, harness.masks[request.notice], 0)
        if aggressive:
            mask &= ~(1 << 4)
        demand = request.notice, mask, epochs.projection(request.fields, mask)
        activity[demand] += 1
        existing = next((lease for lease in reversed(active) if lease.covers(
            request.notice, request.fields, visit.window
        )), None)
        path = "leased" if existing else "fresh"
        if existing:
            used, cash = existing.receipt, 0
        elif candidate is None or candidate.identity() != actual.identity():
            # A rejected conditional attempt becomes a fresh checkout at the same quote fee.
            used, cash = actual, fees["quote"]
            harness.receive(order.authoritative)
            harness.observe_purchase(request, used)
        else:
            used, cash, path = candidate, fees["stamp"], "stamp"
            authority_key = request.notice, actual.identity()
            want_lease = strategy == "credit" or policy_choice(
                strategy, rents[demand], past_activity[demand], fees
            )
            eligible = not visit.required_fields & ~mask
            counts = credits[authority_key]
            if strategy == "credit":
                if eligible:
                    cash = min(cash, max(0, fees["lease"] - counts))
                    credits[authority_key] += cash
                want_lease = eligible and credits[authority_key] >= fees["lease"]
            new = grant(visit, candidate, mask, check_scope, release_deadline) if want_lease else None
            if new:
                active.append(new)
                path = "grant"
                if strategy != "credit":
                    cash = fees["lease"]
            else:
                rents[demand] += 1
        old_action = epochs.action(epochs.KINDS[request.notice], used.value)
        new_action = epochs.action(epochs.KINDS[request.notice], actual.value)
        metrics = dict(visits=1, paid_quotes=int(path == "fresh"), stamps=int(path == "stamp"), grants=int(path == "grant"),
                       lease_reuses=int(path == "leased"), wrong_scope=int(used.scope_token != actual.scope_token),
                       wrong_epoch=int(used.scope_epoch != actual.scope_epoch), stale=int(used.revision != actual.revision),
                       wrong_action=int(old_action != new_action), fees=cash,
                       operating_regret=(old_action - new_action) * order.operating_fee)
        totals.update(metrics)
        trace.append(dict(edition=request.edition, window=visit.window, path=path, **metrics))
    return dict(totals) | {
        "net_saving": totals["visits"] * fees["quote"] - totals["fees"] - totals["operating_regret"],
    }, trace


def option_frontier(count, lease_fee, stamp_fee):
    """Costs once one key and the lifetime of the buy option remain fixed."""
    rent = count * stamp_fee
    waiting = rent_count_to_buy(lease_fee, stamp_fee)
    threshold = rent if count <= waiting else waiting * stamp_fee + lease_fee
    return dict(rent=rent, immediate=lease_fee if count else 0, threshold=threshold, credit=min(rent, lease_fee))
