"""Assess an absorbing purchase rule from a causal rental trace and verify it in execution."""

from dataclasses import dataclass
from itertools import product

import vintage_stream_data as workload
import vintage_stream_engine as stream


@dataclass(frozen=True)
class Decision:
    request: int
    public: dict


def buy(public, preference, guarded):
    stated = preference(public)
    valid = type(stated) is int and stated in (0, 1)
    accrued = public["spent"] + public["next_cost"]
    price = public["price"]
    can_advance = not guarded or 2 * accrued >= price
    return accrued >= price or (valid and stated == 1 and can_advance), not valid


class TraceStream(stream.Stream):
    def __init__(self, source, earlier, fees):
        super().__init__(source, earlier, fees, stream.REGIONAL)
        self.asked = set()
        self.locations = set()
        self.opportunities = []

    def run(self, request):
        self.asked.update(request.keys)
        self.locations.update(k // workload.BLOCK_SIZE for k in request.keys)
        return super().run(request)

    def public(self, amount):
        return dict(spent=self.cost, next_cost=amount, price=self.fees.snapshot,
                    regions=len(self.locations), distinct=len(self.asked), span=max(self.asked) - min(self.asked) + 1,
                    requests=self.metrics["requests"], hits=self.metrics["answer_hits"],
                    points=self.metrics["point"], transferred=self.metrics["transferred_cells"],
                    bad_checks=self.metrics["regions_changed"])

    def purchase(self, price, name):
        self.opportunities.append(Decision(self.metrics["requests"], self.public(price)))
        return super().purchase(price, name)


class PolicyStream(TraceStream):
    def __init__(self, source, earlier, fees, preference, guarded):
        super().__init__(source, earlier, fees)
        self.preference = preference
        self.guarded = guarded

    def purchase(self, price, name):
        s = self.public(price)
        take, error = buy(s, self.preference, self.guarded)
        self.metrics["invalid_predicates"] += int(error)
        if take:
            self.download()
            return False
        return super().purchase(price, name)


def scan(actor, requests, prefixes=workload.PREFIXES):
    costs = {}
    for i, req in enumerate(requests, 1):
        actor.run(req)
        if i in prefixes or i == len(requests):
            costs[i] = actor.cost
    if actor.metrics["wrong"] or actor.metrics["unsupported"]:
        raise ValueError("A snapshot strategy emitted an invalid financial answer")
    return costs


def counterfactual(trace, prefixes, preference, guarded):
    bought = None
    invalid = 0
    if prefixes:
        final = max(prefixes)
        for event in trace:
            if event.request > final:
                break
            take, error = buy(event.public, preference, guarded)
            invalid += int(error)
            if take:
                bought = event
                break
    costs = {}
    for n, rental_cost in prefixes.items():
        if bought is None or n < bought.request:
            costs[n] = rental_cost
        else:
            costs[n] = bought.public["spent"] + bought.public["price"]
    return costs, bought, invalid


def check_bound(rent, predicted, price, ratio):
    for n, cost in rent.items():
        lower = min(cost, price)
        if predicted[n] > ratio * lower:
            raise ValueError("Purchase rule exceeded its bound")


def verify_thresholds():
    checks = 0
    for price, path in product(range(1, 7), product(range(1, 5), repeat=4)):
        cumulative = 0
        trace, rent = [], {}
        for k, charge in enumerate(path, 1):
            trace.append(Decision(k, dict(spent=cumulative, next_cost=charge, price=price, requests=k)))
            cumulative += charge
            rent[k] = cumulative
        for flags in product((0, 1), repeat=4):
            plan, _, _ = counterfactual(trace, rent, lambda f: flags[f["requests"] - 1], True)
            check_bound(rent, plan, price, 3)
            checks += len(rent)
        plan, _, _ = counterfactual(trace, rent, lambda _: 0, True)
        check_bound(rent, plan, price, 2)
        checks += len(rent)
    return checks
