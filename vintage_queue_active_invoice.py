"""Buy archived counterfactual invoices when their answer may change a spending decision."""

from collections import Counter
from hashlib import sha256
from math import log

import numpy as np

import vintage_queue_interactive_path_likelihood as likelihood


def observed_invoice(prefix):
    invoice = [None, None]
    invoice[prefix["side"]] = prefix["paid"]
    return tuple(invoice)


def conditional(cells, invoice, theta):
    matrix = np.asarray(cells)
    keep = likelihood.compatible(matrix, invoice)
    picked = matrix[keep]
    if not len(picked):
        raise ValueError("The factual invoice is outside the public query tree")
    return likelihood.distribution(picked, theta)


def score(offer, theta, fees):
    matrix, mass = conditional(offer["cells"], offer["invoice"], theta)
    side = 0 if offer["invoice"][0] is None else 1
    counts = Counter()
    for row, p in zip(matrix, mass, strict=True):
        counts[row[8 + side]] += float(p)
    entropy = -sum(p * log(p) for p in counts.values() if p > 0)
    benefit = matrix[:, 8] - matrix[:, 9]
    # The missing invoice determines the gross saving when the factual invoice is known.
    advantage = 0.
    for fee in fees:
        delta = benefit - fee
        advantage += float(mass @ np.maximum(delta, 0.)) - max(float(mass @ delta), 0.)
    return entropy, max(0., advantage / len(fees))


class Ledger:
    def __init__(self, quote, budget, revealed):
        self.quote, self.budget, self.reveal = quote, budget, revealed
        self.spent, self.purchases = 0, []

    def purchase(self, item):
        if self.spent + self.quote > self.budget:
            raise ValueError("Counterfactual archive budget exhausted")
        if item["ref"] in self.purchases:
            raise ValueError("Counterfactual invoice was already acquired")
        invoice = self.reveal(item["ref"])
        for observed, verified in zip(item["invoice"], invoice, strict=True):
            if observed is not None and observed != verified:
                raise ValueError("Paired archive contradicts the factual invoice")
        self.spent += self.quote
        self.purchases.append(item["ref"])
        return dict(item, invoice=invoice)


def visible(prefixes, archive):
    """Build training views without reading any complementary invoice values."""
    factual = []
    candidates = []
    for i, row in enumerate(prefixes):
        options = []
        invoice = observed_invoice(row)
        for ref in row["offers"]:
            costs = archive[ref]["cells"]
            item = dict(prefix=i, index=row["index"], ref=ref, group=row["group"], cells=costs, invoice=invoice)
            options.append(item)
            matrix = np.asarray(costs)
            attached = matrix[likelihood.compatible(matrix, invoice)]
            if len(set(attached[:, 8 + (1 - row["side"])])) > 1:
                candidates.append(item)
        factual.append(options[0])
    return factual, candidates


def acquire(initial, options, ledger, fees, policy, seed=0):
    examples = list(initial)
    costs = list(options)
    theta = likelihood.fit(examples)
    while costs and ledger.spent + ledger.quote <= ledger.budget:
        if policy == "random":
            def priority(q):
                return sha256(f"{seed}/{q['ref']}".encode()).hexdigest()
        else:
            position = 0 if policy == "entropy" else 1

            def priority(q):
                return score(q, theta, fees)[position], -q["ref"]
        selected = max(costs, key=priority)
        examples[selected["prefix"]] = ledger.purchase(selected)
        # Spend at most once on a fixture, including its alternative tariff realization.
        costs = [row for row in costs if row["index"] != selected["index"]]
        theta = likelihood.fit(examples)
    return theta


def identify(prefixes, archive, fees):
    stats = Counter()
    for prefix in prefixes:
        invoice = observed_invoice(prefix)
        for ref in prefix["offers"]:
            matrix = np.asarray(archive[ref]["cells"])
            per_path = matrix[:, 8] - matrix[:, 9]
            mask = likelihood.compatible(matrix, invoice)
            remaining = per_path[mask]
            stats.update(offers=1, exact_gross=len(set(remaining)) == 1,
                         exact_without_factual=len(set(per_path)) == 1)
            for fee in fees:
                prior = len(set(per_path > fee)) == 1
                after = len(set(remaining > fee)) == 1
                stats.update(thresholds=1, definite_before=prior, definite_after=after,
                             relieved=not prior and after)
    return stats
