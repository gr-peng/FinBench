"""Learn cache scope from metadata returned by ordinary billed receipts."""

from collections import Counter
from functools import reduce
from operator import or_
from random import Random

import vintage_fork_reuse_arrival as arrival


study = arrival.study
OUT = study.SUMMARY.with_name("vintage_fork_receipt_feedback_loop_summary.json")
ORDERS = (29, 47)
MODES = ("opaque", "version_bound_identifier", "scope_identifier", "scope_and_clock")


class Observations:
    def __init__(self):
        self.scopes = [set(range(study.probe.FIELD_MASK + 1)) for _ in study.probe.KINDS]
        self.prompt = [False] * len(study.probe.DELIVERIES)

    def update_scope(self, notice, difference, same_scope):
        consistent = {mask for mask in self.scopes[notice] if bool(mask & difference) != same_scope}
        if not consistent:
            raise ValueError("Paid identifiers contradict the registered dependency interface")
        useful = consistent != self.scopes[notice]
        self.scopes[notice] = consistent
        return useful

    def update_clock(self, channel, immediate):
        useful = immediate and not self.prompt[channel]
        self.prompt[channel] |= immediate
        return useful

    def deployment(self):
        scopes = tuple(reduce(or_, allowed, 0) for allowed in self.scopes)
        return study.probe.World(scopes, tuple(not known for known in self.prompt)).deployment()


def paid_observations(mode, result, visits):
    """Reveal only facts delivered by two ordinary purchases on the baseline pair."""
    if mode == "opaque" or not result[1]["buys"]:
        return None, None
    first, second = visits
    timing = None
    if mode == "scope_and_clock" and second.revision > first.revision:
        timing = second.published_revision == second.revision
    if mode == "version_bound_identifier" and second.revision != first.revision:
        return None, timing
    return first.scope() == second.scope(), timing


def stream(pairs, fees, mode):
    learner = Observations()
    total = Counter()
    feedback = []
    for i, (shape, visits) in enumerate(pairs):
        patch = learner.deployment()
        settlement, receipt = study.policy.apply(visits, patch, fees["quote"], fees["stamp"])
        total.update(settlement)
        scope, timing = paid_observations(mode, receipt, visits)
        if scope is not None:
            total["scope_comparisons"] += 1
            total["scope_updates"] += learner.update_scope(shape.notice, shape.changed, scope)
        if timing is not None:
            total["clock_comparisons"] += 1
            total["clock_updates"] += learner.update_clock(shape.channel, timing)
        if scope is not None or timing is not None:
            feedback.append(dict(pair=i, scope=scope, immediate=timing))
    if any(total[k] for k in ("wrong_scope", "stale", "wrong_bit", "harm_vs_fresh")):
        raise ValueError("Runtime receipt feedback admitted an unsafe reuse")
    return dict(total=dict(total), final=learner.deployment(), feedback=feedback)


def run():
    cfg = study.files.load(study.PROTOCOL)
    fit = study.files.load(study.FIT)
    raw = study.files.load(study.OUT)
    fees = cfg["fee"]
    evaluated = {}
    for key, log in raw.items():
        name, layout, code, _ = key.split("/")
        case = cfg["cases"][name]
        realized = tuple(arrival.realized_pairs(cfg, case, layout, code, log))
        for seed in ORDERS:
            ordered = Random(f"{key}/{seed}").sample(realized, len(realized))
            outputs = {mode: stream(ordered, fees, mode) for mode in MODES}
            lookahead = arrival.score(fit["acquisition"][name]["lookahead_value"], ordered, fees)
            evaluated[f"{key}/{seed}"] = outputs | {"paid_lookahead": lookahead}
    sources = {p.name: study.files.sha(p.read_bytes()) for p in (study.SEAL, study.OUT, study.FIT)}
    study.record(OUT, dict(binding=sources, deployment=evaluated))
    print(f"Replayed ordinary settlement feedback on {len(evaluated)} archived arrival sequences", flush=True)


if __name__ == "__main__":
    run()
