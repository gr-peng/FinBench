"""Find where validated acquisition policies first require different paid actions."""

import argparse
from collections import Counter, defaultdict
from itertools import product

import vintage_delayed_feedback as delayed
import vintage_intervention_experiment as interventions
import vintage_staggered as serving
import vintage_staggered_diagnostics as grade
import vintage_staggered_experiment as study
import vintage_stream_engine as stream

files = study.files
OUT = study.cohort.writers.OUT / "vintage_staggered_prefix.json"
SEAL = study.cohort.writers.OUT / "vintage_staggered_prefix_sha256.json"


class PaidTrace(stream.Stream):
    def __init__(self, source, earlier, fees, strategy):
        super().__init__(source, earlier, fees, strategy)
        self.paid = []
        self.divergence = None
        self.current = None

    def tally(self, price, name):
        self.paid.append((self.metrics["requests"], price, name))
        super().tally(price, name)

    def purchase(self, price, name):
        if self.divergence is None and self.strategy.break_even and not self.loaded and self.cost + price >= self.fees.snapshot:
            q = self.current
            self.divergence = {"already_paid": self.cost, "quote": self.fees.snapshot, "next_fee": price,
                               "queued_tool": name, "arrived_requests": self.metrics["requests"],
                               "raw_keys": len(self.raw), "request_width": len(q.keys),
                               "unread_in_request": sum(k not in self.raw for k in q.keys),
                               "common_calls": len(self.paid)}
        return super().purchase(price, name)

    def run(self, request):
        self.current = request
        return super().run(request)


def trace(world, age, keys, action):
    phase = world.phases[age]
    parent = delayed.archive({k: phase.old[k] for k in keys})
    runner = PaidTrace(stream.Source(phase.old, phase.current), parent,
                       stream.Tariffs(phase.price, phase.block, phase.index),
                       stream.STRATEGIES["regional_break_even" if action == 3 else "regional"])
    for q in phase.requests:
        runner.run(q)
    check = world.transition(age, keys, action)
    if runner.metrics["wrong"] or runner.metrics["unsupported"] or check.cash != runner.cost or check.observed != frozenset(runner.raw):
        raise ValueError("The trace diverged from the original acquisition program")
    return runner


def compare(path, age, parent, regime):
    w = path.world
    raw = w.start
    for i in range(age):
        chosen, _, _ = interventions.parent_action(w, i, raw, parent, regime)
        raw = w.transition(i, raw, chosen).observed
    incumbent, valid, view = interventions.parent_action(w, age, raw, parent, regime)
    _, patch = serving.alternative(view, incumbent)
    if (incumbent, patch) != (3, 0) or patch not in valid:
        return None
    fixed = trace(w, age, raw, 3)
    alternate = trace(w, age, raw, 0)
    end = grade.after_dispatch(w, age, raw, 0, parent, regime) - grade.after_dispatch(w, age, raw, 3, parent, regime)
    if fixed.divergence is None:
        if fixed.paid != alternate.paid or fixed.raw != alternate.raw or end:
            raise ValueError("Programs without a divergence must have identical execution and continuation")
        return {"scope": serving.scope(view), "fork": None, "lifetime_diff": end}
    q = fixed.divergence
    k = q["common_calls"]
    if (fixed.paid[:k] != alternate.paid[:k] or fixed.paid[k] != (q["arrived_requests"], q["quote"], "snapshot")
            or alternate.paid[k] != (q["arrived_requests"], q["next_fee"], q["queued_tool"])):
        raise ValueError("The reported fork is not the first differing paid action")
    return {"scope": serving.scope(view), "fork": q, "first_diff": alternate.cost - fixed.cost, "lifetime_diff": end}


def evaluate():
    spec = files.load(study.PROTOCOL)
    editions = study.archives(spec)
    parent = dict(study.cohort.candidates())[files.load(study.cohort.FROZEN)["fitted"]]
    age = spec["arrival"]["dispatch_age"]
    scores, details = {}, {}
    config = spec["conditions"]
    for market, regime in product(config["markets"], config["regimes"]):
        text = f"{market}/{regime}"
        by_key = {}
        known = defaultdict(set)
        metrics = Counter()
        for key, path in study.clients(editions, spec["arrival"], market):
            result = compare(path, age, parent, regime)
            if result is None:
                continue
            by_key[key] = result
            metrics["opportunities"] += 1
            q = result["fork"]
            if q is None:
                metrics["never_diverge"] += 1
                continue
            change = result["lifetime_diff"]
            metrics.update(diverged=1, prefix_fee=q["already_paid"], prefix_calls=q["common_calls"],
                           beneficial=int(change < 0), harmful=int(change > 0),
                           first_lifetime_flip=int((change < 0) != (result["first_diff"] < 0)))
            known[tuple(q.values())].add(-1 if change < 0 else 1 if change > 0 else 0)
        metrics["distinct_observable_summaries"] = len(known)
        metrics["summaries_with_opposite_effects"] = sum({-1, 1} <= s for s in known.values())
        scores[text] = dict(metrics)
        details[text] = by_key
    return {"results": scores, "case_details": details,
            "diagnostic": "Registered clients reused after the main experiment. Both strategies share each current request prefix. Only the first purchase they would make differently is considered a fork. The original purchase policy and ground-truth continuation are verified independently."}


if __name__ == "__main__":
    command = argparse.ArgumentParser(description=__doc__)
    command.add_argument("--record", action="store_true")
    args = command.parse_args()
    got = evaluate()
    interventions.scope.recorded(OUT, got)
    directory = study.cohort.writers.ROOT
    refs = [OUT, study.SEAL, grade.SEAL, directory / "vintage_staggered_prefix.py"]
    hashes = {str(p.relative_to(directory)): files.sha(p.read_bytes()) for p in refs}
    if args.record:
        interventions.scope.recorded(SEAL, hashes)
    elif files.load(SEAL) != hashes:
        raise ValueError("Paid-prefix matching did not reproduce")
    print(f"Verified identical prefixes and actual forks in {len(got['results'])} staggered conditions", flush=True)
