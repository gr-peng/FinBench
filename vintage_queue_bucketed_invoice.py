"""Acquisition with an interval-valued factual bill and one exact alternative bill."""

from collections import Counter
from hashlib import sha256
from math import log

import numpy as np

import vintage_queue_active_invoice as active

likelihood = active.likelihood


def visible(prefixes, archive, width):
    posted = []
    candidates = []
    for i, prefix in enumerate(prefixes):
        factual = prefix["side"]
        low = (prefix["paid"] // width) * width
        invoice = [None, None]
        invoice[factual] = (low, low + width - 1)
        public = []
        for ref in prefix["offers"]:
            cells = archive[ref]["cells"]
            row = dict(prefix=i, index=prefix["index"], ref=ref, group=prefix["group"],
                       cells=cells, invoice=invoice)
            mat = np.asarray(cells)
            kept = mat[likelihood.compatible(mat, invoice)]
            if len(set(kept[:, 9 - factual])) > 1:
                candidates.append(row)
            public.append(row)
        posted.append(public[0])
    return posted, candidates


def score(row, theta, fees):
    mat, masses = active.conditional(row["cells"], row["invoice"], theta)
    column = 8 if row["invoice"][0] is None else 9
    benefit = mat[:, 8] - mat[:, 9]
    by_invoice = {}
    for possible, p, gain in zip(mat[:, column], masses, benefit, strict=True):
        weight, value = by_invoice.get(possible, (0., 0.))
        by_invoice[possible] = weight + p, value + p * gain
    entropy = -sum(p * log(p) for p, _ in by_invoice.values() if p > 0)
    expected = float(masses @ benefit)
    choice = 0.
    for fee in fees:
        choice += sum(max(0., v - p * fee) for p, v in by_invoice.values()) - max(0., expected - fee)
    return entropy, max(0., choice / len(fees))


class Archive:
    def __init__(self, price, budget, reveal):
        self.price, self.budget, self.reveal = price, budget, reveal
        self.spent, self.purchases = 0, []

    def purchase(self, row):
        ref = row["ref"]
        if self.spent + self.price > self.budget or ref in self.purchases:
            raise ValueError("Invoice is unavailable under the current budget")
        missing = 0 if row["invoice"][0] is None else 1
        seen = self.reveal(ref, missing)
        completed = list(row["invoice"])
        completed[missing] = seen
        if not likelihood.compatible(np.asarray(row["cells"]), completed).any():
            raise ValueError("Exact counterpart contradicts the posted interval")
        self.spent += self.price
        self.purchases.append(ref)
        return dict(row, invoice=completed)


def acquire(posted, candidates, archive, fees, target, seed=0):
    samples, pool = list(posted), list(candidates)
    theta = likelihood.fit(samples)
    while pool and archive.spent + archive.price <= archive.budget:
        if target == "random":
            def priority(row):
                return sha256(f"{seed}/{row['ref']}".encode()).hexdigest()
        else:
            i = 0 if target == "entropy" else 1

            def priority(row):
                return score(row, theta, fees)[i], -row["ref"]
        choice = max(pool, key=priority)
        samples[choice["prefix"]] = archive.purchase(choice)
        theta = likelihood.fit(samples)
        pool = [alternative for alternative in pool if alternative["index"] != choice["index"]]
    return theta


def census(prefixes, paths, width, fees):
    stats = Counter()
    for prefix in prefixes:
        side = prefix["side"]
        low = width * (prefix["paid"] // width)
        invoice = [None, None]
        invoice[side] = (low, low + width - 1)
        for ref in prefix["offers"]:
            matrix = np.asarray(paths[ref]["cells"])
            coarse = matrix[likelihood.compatible(matrix, invoice)]
            other = paths[ref]["invoice"][1 - side]
            paired = coarse[coarse[:, 9 - side] == other]
            gross, narrowed = coarse[:, 8] - coarse[:, 9], paired[:, 8] - paired[:, 9]
            stats.update(offers=1, exact_gross=len(set(gross)) == 1, exact_after=len(set(narrowed)) == 1)
            for fee in fees:
                stats.update(decisions=1, definite_before=len(set(gross > fee)) == 1,
                             definite_after=len(set(narrowed > fee)) == 1)
    return stats
