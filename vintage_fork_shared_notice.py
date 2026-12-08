"""Shared, version-bound contract receipts at an actual paid acquisition fork."""

from dataclasses import dataclass

from vintage_fork_notice_policy import leaf, signal


@dataclass(frozen=True)
class Fork:
    client: str
    archive: str
    successor: str
    horizon_end: str
    entitlement: int
    public: dict
    deltas: dict

    def key(self, name, entitlement_bound=True):
        end = self.horizon_end if name == "prolonged_outage" else self.successor
        return self.archive, self.successor, end, self.entitlement if entitlement_bound else None, name


@dataclass(frozen=True)
class Arrival:
    fork: Fork
    tape: str
    revision: int
    notified_revision: int


@dataclass(frozen=True)
class Receipt:
    transaction: int
    bit: int
    authority_key: tuple
    revision: int


@dataclass(frozen=True)
class Decision:
    action: int
    receipt: Receipt | None = None
    quote_fee: int = 0
    stamp_fee: int = 0
    path: str = "direct"


@dataclass(frozen=True)
class Contract:
    name: str
    entitlement_bound: bool = True
    shared: bool = True
    invalidate: bool = True
    check_stamp: bool = False
    fallback_on_correction: bool = False


CONTRACTS = (
    Contract("independent", shared=False),
    Contract("release_key", entitlement_bound=False, invalidate=False),
    Contract("scope_only", invalidate=False),
    Contract("versioned"),
    Contract("versioned_fallback", fallback_on_correction=True),
    Contract("checked_version", check_stamp=True),
    Contract("checked_fallback", check_stamp=True, fallback_on_correction=True),
)


class Exchange:
    """The real revision is revealed only on a paid stamp check or receipt purchase."""

    def __init__(self, quote_fee, stamp_fee):
        self.quote_fee = quote_fee
        self.stamp_fee = stamp_fee
        self.bills = 0

    def issue(self, arrival, name):
        self.bills += 1
        return Receipt(self.bills, signal(arrival.tape, name), arrival.fork.key(name), arrival.revision)

    def stamp(self, arrival):
        return arrival.revision


class Desk:
    def __init__(self, contract, exchange):
        self.contract = contract
        self.exchange = exchange
        self.cache = {}

    def decide(self, program, old, arrival):
        fork = arrival.fork
        terminal = leaf(program, fork.public)
        if isinstance(terminal, int):
            return Decision(terminal)
        name = terminal["notice"]
        key = fork.key(name, self.contract.entitlement_bound)
        receipt = self.cache.get(key) if self.contract.shared else None
        stamp_fee = 0
        known_revision = arrival.notified_revision
        if receipt is not None and self.contract.check_stamp and known_revision <= receipt.revision:
            known_revision = self.exchange.stamp(arrival)
            stamp_fee = self.exchange.stamp_fee
        invalid = receipt is not None and self.contract.invalidate and receipt.revision < known_revision
        if self.contract.fallback_on_correction and (invalid or receipt is None and known_revision > 0):
            self.cache.pop(key, None)
            return Decision(leaf(old, fork.public), stamp_fee=stamp_fee, path="correction_fallback")
        if receipt is None or invalid:
            receipt = self.exchange.issue(arrival, name)
            if self.contract.shared:
                self.cache[key] = receipt
            return Decision(terminal["one"] if receipt.bit else terminal["zero"], receipt,
                            quote_fee=self.exchange.quote_fee, stamp_fee=stamp_fee, path="reprice" if invalid else "buy")
        return Decision(terminal["one"] if receipt.bit else terminal["zero"], receipt,
                        stamp_fee=stamp_fee, path="reuse")


def clients(arrivals, tree, old, contract, quote_fee, stamp_fee):
    desk = Desk(contract, Exchange(quote_fee, stamp_fee))
    for event in arrivals:
        yield event, desk.decide(tree, old, event)
