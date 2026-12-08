"""Identify the effect of a queue change from exported receipts and settlement bills."""

from dataclasses import dataclass
from functools import lru_cache
from itertools import product
from random import Random

import numpy as np

import vintage_feedback_queue as queue

evidence = queue.evidence


@dataclass(frozen=True)
class Settlement:
    bill: tuple
    receipts: tuple
    likelihood: tuple


def bill(result):
    return tuple(result[x] for x in ("objective", "verified", "authorized"))


def receipt_log(result):
    return tuple((r["i"], r["tool"], r["observed"]) for r in result["history"])


def observation(report, tool):
    if tool == "stamp" and report != evidence.MATCH:
        return evidence.STALE
    return report


def ambiguity(interval):
    lo, hi = interval
    return max(0, min(-lo, hi))


def resolved(interval):
    return interval[0] >= 0 or interval[1] <= 0


class Compiler:
    def __init__(self, engine):
        self.engine = engine
        self.trials = lru_cache(maxsize=1024)(self._trials)

    def _trials(self, task, policy):
        planner = self.engine.planners(task)[0][policy]
        likelihoods = tuple(evidence.likelihoods(task.cached, task.risk, event) for event in self.engine.events)
        results = {}
        for world in product(evidence.REPORTS, repeat=len(task.cached)):
            result = evidence.execute(planner, world, task.cap, planner.exact)
            state = queue.evidence_state(result["history"], len(task.cached))
            results[world] = Settlement(bill(result), receipt_log(result),
                                        tuple(queue.base.state_likelihood(p, state) for p in likelihoods))
        return results

    def support(self, slots, factual, use_bills=True):
        rows = sorted(factual["tasks"], key=lambda r: r["index"])
        if len(rows) != len(slots):
            raise ValueError("The factual run did not settle the same mandatory queue")
        support = []
        for slot, row in zip(slots, rows, strict=True):
            policy = self.engine.palette.index(row["policy"])
            paid = receipt_log(row["result"]) if slot.exports else None
            observed = bill(row["result"])
            worlds = tuple(w for w, outcome in self.trials(slot.task, policy).items()
                           if (paid is None or outcome.receipts == paid)
                           and (not use_bills or outcome.bill == observed))
            if not worlds:
                raise ValueError("Archived receipts disagree with the recorded policy or bill")
            support.append(worlds)
        return tuple(support)


class Contrast:
    """Strict bounds over independent admissible worlds for each job, not their probabilities."""

    def __init__(self, compiled, slots, factual, chosen, other):
        if (
            factual["probe"] is not None or other.allow_probe or not other.transfer_logs
            or other.dispatch != "planned" or chosen not in ("fifo", "reorder")
        ):
            raise ValueError("Contrast requires two registered dispatch policies without probes")
        self.compiled, self.slots, self.chosen = compiled, slots, chosen
        self.factual = factual["objective"]
        self.rule = queue.Queue(compiled.engine, slots, None, other)
        self.rng = Random(0)
        self.emissions = lru_cache(maxsize=2048)(self._emissions)
        self.action = lru_cache(maxsize=8192)(self._action)

    def _action(self, mask, p):
        kind, index, policy = self.rule.choose(mask, p, False, self.rng)
        if kind != "task":
            raise ValueError("The alternate policy attempted to buy an unsupported probe")
        return index, policy

    def _emissions(self, index, policy, support):
        slot = self.slots[index]
        trials = self.compiled.trials(slot.task, policy)
        groups = {}
        for world in support:
            out = trials[world]
            key = out.likelihood if slot.exports else ()
            cost = out.bill[0]
            lo, hi = groups.get(key, (cost, cost))
            groups[key] = (min(lo, cost), max(hi, cost))
        return tuple((law, lo, hi) for law, (lo, hi) in groups.items())

    def alternate(self, support):
        @lru_cache(maxsize=None)
        def suffix(mask, p):
            if not mask:
                return 0, 0
            index, policy = self.action(mask, p)
            rest = mask ^ (1 << index)
            ranges = []
            for law, cost_lo, cost_hi in self.emissions(index, policy, support[index]):
                after = queue.base.posterior(p, *law) if law else p
                lo, hi = suffix(rest, after)
                ranges.append((cost_lo + lo, cost_hi + hi))
            return min(r[0] for r in ranges), max(r[1] for r in ranges)

        result = suffix(self.rule.all, self.compiled.engine.stationary)
        suffix.cache_clear()
        return result

    def savings(self, support):
        lo, hi = self.alternate(support)
        if self.chosen == "fifo":
            return self.factual - hi, self.factual - lo
        return lo - self.factual, hi - self.factual

    def split(self, support, job, position, tool):
        worlds = support[job]
        parts = {}
        for w in worlds:
            parts.setdefault(observation(w[position], tool), []).append(w)
        if len(parts) <= 1:
            return {}
        return {k: (len(subset) / len(worlds), support[:job] + (tuple(subset),) + support[job + 1:])
                for k, subset in parts.items()}

    def buy(self, support, remaining, read, method, seed):
        start = self.savings(support)
        interval, history = start, []
        rng = Random(seed)
        while remaining > 0 and not resolved(interval):
            fees = self.compiled.engine.fees
            offers = []
            for j, slot in enumerate(self.slots):
                for i in range(len(slot.task.cached)):
                    for tool in ("stamp", "quote"):
                        if fees[tool] > remaining:
                            continue
                        parts = self.split(support, j, i, tool)
                        if parts:
                            offers.append((j, i, tool, parts))
            if not offers:
                break
            if method == "targeted":
                before = ambiguity(interval)
                width = interval[1] - interval[0]
                scored = []
                for j, i, tool, parts in offers:
                    projected = [(w, self.savings(sub)) for w, sub in parts.values()]
                    regret = sum(w * ambiguity(r) for w, r in projected)
                    span = sum(w * (r[1] - r[0]) for w, r in projected)
                    scored.append(((before - regret) / fees[tool], (width - span) / fees[tool]))
                k = max(range(len(offers)), key=scored.__getitem__)
                if max(scored[k]) <= 1e-10:
                    break
            elif method == "random":
                k = rng.randrange(len(offers))
            else:
                raise ValueError("Unknown receipt selection method")
            j, i, tool, parts = offers[k]
            seen = read(j, i, tool)
            if seen not in parts:
                raise ValueError("A paid receipt contradicts the earlier audit record")
            _, support = parts[seen]
            remaining -= fees[tool]
            refined = self.savings(support)
            if not interval[0] <= refined[0] <= refined[1] <= interval[1]:
                raise ValueError("An additional receipt enlarged the set of possible savings")
            interval = refined
            history.append(dict(job=j, receipt=i, tool=tool, seen=seen, fee=fees[tool], bounds=interval))
        return dict(start=start, bounds=interval, reads=history, fee=sum(r["fee"] for r in history))

    def close(self):
        self.rule.close()
        self.action.cache_clear()
        self.emissions.cache_clear()


def forecast_gain(engine, slots, fifo, candidate):
    predicted = []
    for rule in (fifo, candidate):
        plan = queue.Queue(engine, slots, None, rule)
        values = plan.value(plan.all, False)
        predicted.append(float(np.interp(engine.stationary, engine.grid, values)))
        plan.close()
    return predicted[0] - predicted[1]
