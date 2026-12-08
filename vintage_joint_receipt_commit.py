"""Combine revocable pricing evidence at the simulated settlement boundary."""

from collections import Counter
from dataclasses import dataclass


VALIDATORS = ("unchecked", "point_checks", "epoch_only", "full_vector")
REPAIRS = ("all", "changed", "stop")
RETRIES = ("same_id", "new_id")


@dataclass(frozen=True)
class Receipt:
    scope: tuple
    epoch: int
    revision: int
    approval: bool


@dataclass(frozen=True)
class Change:
    tick: int
    source: int
    receipt: Receipt


@dataclass(frozen=True)
class Flight:
    initial: tuple
    changes: tuple
    lost_ack: bool = False

    def at(self, tick):
        state = list(self.initial)
        for change in self.changes:
            if change.tick > tick:
                break
            state[change.source] = change.receipt
        return tuple(state)


@dataclass(frozen=True)
class Rule:
    validate: str
    repair: str
    retry: str
    attempts: int


def parse(program):
    if not isinstance(program, dict) or set(program) != {"validate", "repair", "retry", "attempts"}:
        raise ValueError("Expected validation, repair, acknowledgement and attempt rules")
    r = Rule(**program)
    if (r.validate not in VALIDATORS or r.repair not in REPAIRS or r.retry not in RETRIES
            or type(r.attempts) is not int or not 1 <= r.attempts <= 5):
        raise ValueError("A rule is outside the settlement language")
    return r


def conflicts(receipts, truth, validation):
    pairs = enumerate(zip(receipts, truth, strict=True))
    if validation == "epoch_only":
        return tuple(i for i, (old, new) in pairs if (old.scope, old.epoch) != (new.scope, new.epoch))
    return tuple(i for i, (old, new) in pairs if old != new)


def action(receipts):
    return all(x.approval for x in receipts)


def guaranteed_commit_window(local_tick, skew, delay, intervals):
    """Check a common acceptance interval under skew and bounded in-flight delay."""
    return all(start <= local_tick - skew and local_tick + skew + delay < expiry for start, expiry in intervals)


class Ledger:
    """A single authority validates and writes in one simulation event."""

    def __init__(self, flight, fees):
        self.flight = flight
        self.fees = fees
        self.committed = {}
        self.totals = Counter()
        self.trace = []

    def checkout(self, source, previous, tick):
        actual = self.flight.at(tick)[source]
        cash = self.fees["stamp"] if actual == previous else self.fees["quote"]
        self.totals.update(checkouts=1, quote_buys=int(actual != previous), fees=cash)
        self.trace.append(dict(event="checkout", source=source, tick=tick, fee=cash, replaced=actual != previous))
        return actual

    def submit(self, receipts, tick, identity, validate):
        self.totals.update(submissions=1, fees=self.fees["submit"])
        if identity in self.committed:
            if self.committed[identity] != receipts:
                raise ValueError("A settled operation ID was reused for a different request")
            self.totals["deduplicated"] += 1
            self.trace.append(dict(event="deduplicated", tick=tick))
            return ()
        truth = self.flight.at(tick)
        stale = conflicts(receipts, truth, "full_vector")
        rejected = conflicts(receipts, truth, validate) if validate in ("full_vector", "epoch_only") else ()
        if rejected:
            self.totals["aborts"] += 1
            self.trace.append(dict(event="rejected", tick=tick, sources=list(rejected)))
            return rejected
        self.committed[identity] = receipts
        self.totals.update(settlements=1, duplicate_settlements=int(len(self.committed) > 1),
                           unsafe_settlements=int(bool(stale)), stale_receipts=len(stale),
                           wrong_actions=int(action(receipts) != action(truth)),
                           wrong_scope=sum(old.scope != new.scope for old, new in zip(receipts, truth, strict=True)),
                           wrong_epoch=sum(old.epoch != new.epoch for old, new in zip(receipts, truth, strict=True)),
                           wrong_revision=sum(old.revision != new.revision for old, new in zip(receipts, truth, strict=True)))
        self.trace.append(dict(event="settled", tick=tick, stale=list(stale), approval=action(receipts),
                               actual_approval=action(truth)))
        return ()


def execute(flight, rule, fees):
    ledger = Ledger(flight, fees)
    receipts = list(flight.initial)
    width = len(receipts)
    tick = width + 1
    confirmed = False
    if rule.validate == "point_checks":
        for source in range(width):
            receipts[source] = ledger.checkout(source, receipts[source], source + 1)
    for attempt in range(rule.attempts):
        failed = ledger.submit(tuple(receipts), tick, "order", rule.validate)
        if not failed:
            confirmed = not flight.lost_ack
            if flight.lost_ack and attempt + 1 < rule.attempts:
                tick += 1
                ledger.totals["ack_retries"] += 1
                identity = "order" if rule.retry == "same_id" else "resubmitted_order"
                result = ledger.submit(tuple(receipts), tick, identity, rule.validate)
                confirmed = rule.retry == "same_id" and not result
            break
        if attempt + 1 == rule.attempts or rule.repair == "stop":
            break
        repair = failed if rule.repair == "changed" else range(width)
        for source in repair:
            tick += 1
            receipts[source] = ledger.checkout(source, receipts[source], tick)
        tick += 1
    totals = ledger.totals
    totals.update(jobs=1, elapsed_ticks=tick, unsettled=int(not ledger.committed),
                  outcome_unknown=int(bool(ledger.committed) and not confirmed),
                  exactly_once_valid=int(len(ledger.committed) == 1 and not totals["unsafe_settlements"]),
                  acknowledged_valid=int(confirmed and len(ledger.committed) == 1 and not totals["unsafe_settlements"]))
    return dict(totals), ledger.trace
