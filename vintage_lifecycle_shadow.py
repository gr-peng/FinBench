"""Replay alternate evidence policies from a completed release's actual receipts."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass, field

import vintage_lifecycle_engine as lifecycle
import vintage_lifecycle_experiment as cohort
import vintage_stream_data as data
import vintage_stream_engine as runtime

writers = cohort.writers
PROTOCOL = writers.PROTOCOL.with_name("vintage_lifecycle_shadow_protocol.json")
OUT = writers.OUT / "vintage_lifecycle_shadow.json"
SEAL = writers.OUT / "vintage_lifecycle_shadow_sha256.json"


class MissingReply(Exception):
    """A receipt cannot justify the response to a counterfactual purchase."""


@dataclass
class Transcript:
    raw: dict = field(default_factory=dict)
    block_notices: dict = field(default_factory=dict)
    certified_results: dict = field(default_factory=dict)
    change_index: set | None = None


class RecordingSource(runtime.Source):
    def __init__(self, prior, current):
        super().__init__(prior, current)
        self.tape = Transcript()

    def unchanged(self):
        result = super().unchanged()
        self.tape.change_index = result
        return result

    def block_unchanged(self, start):
        result = super().block_unchanged(start)
        self.tape.block_notices[start] = result
        return result


class ReceiptSource:
    def __init__(self, previous, past_keys, current_keys, tape):
        self.previous = previous
        self.old_keys = past_keys
        self.new_keys = current_keys
        self.tape = tape

    def endpoints(self, keys):
        return {k: self.cell(k) for k in (keys[0], keys[-1])}

    def cell(self, key):
        if key not in self.tape.raw:
            raise MissingReply("point")
        return self.tape.raw[key]

    def answer(self, req):
        if req.result_key not in self.tape.certified_results:
            raise MissingReply("certified_answer")
        return self.tape.certified_results[req.result_key]

    def snapshot(self):
        if not self.new_keys.issubset(self.tape.raw):
            raise MissingReply("raw_snapshot")
        return {k: self.tape.raw[k] for k in self.new_keys}

    def unchanged(self):
        if self.tape.change_index is not None:
            return self.tape.change_index.copy()
        common = self.old_keys & self.new_keys
        if not common.issubset(self.previous.keys() & self.tape.raw.keys()):
            raise MissingReply("change_index")
        return {k for k in common if self.previous[k] == self.tape.raw[k]}

    def block_unchanged(self, start):
        if start in self.tape.block_notices:
            return self.tape.block_notices[start]
        keys = set(range(start, start + data.BLOCK_SIZE))
        if not keys.issubset(self.old_keys & self.new_keys):
            return False
        known = keys & self.previous.keys() & self.tape.raw.keys()
        if any(self.previous[k] != self.tape.raw[k] for k in known):
            return False
        if known == keys:
            return True
        if self.tape.change_index is not None:
            return keys.issubset(self.tape.change_index)
        raise MissingReply("region")


def play(source, phase, earlier, choice):
    fees = runtime.Tariffs(phase.price or 1, phase.block, phase.index)
    actor = runtime.Stream(source, earlier, fees, runtime.STRATEGIES[lifecycle.POLICIES[choice]])
    try:
        for req in phase.requests:
            answer = actor.run(req)
            if isinstance(source, RecordingSource):
                source.tape.certified_results[req.result_key] = answer
    except MissingReply as missing:
        return dict(cost=actor.cost, identified=False, missing=str(missing))
    if actor.metrics["wrong"] or actor.metrics["unsupported"]:
        raise ValueError("A transcript replay emitted an incorrect result")
    return actor


def study_phase(world, i, earlier, selected):
    phase = world.phases[i]
    raw = RecordingSource(phase.old, phase.current)
    collected = play(raw, phase, earlier, selected)
    raw.tape.raw.update(collected.raw)
    replay = ReceiptSource(earlier.raw, set(phase.old), set(phase.current), raw.tape)
    alternatives = {}
    for next in lifecycle.legal(phase):
        decoded = play(replay, phase, earlier, next)
        exact = world.transition(i, frozenset(earlier.raw), next)
        if isinstance(decoded, dict):
            if decoded["cost"] > exact.cash:
                raise ValueError("Incomplete shadow overstates the cost of a full execution")
            result = decoded
        else:
            if decoded.cost != exact.cash or frozenset(decoded.raw) != exact.observed:
                raise ValueError("Authorized-log replay disagrees with real acquisition")
            result = dict(cost=decoded.cost, identified=True, retained=len(decoded.raw))
        result["budget_only_exact"] = next == 2 and not result["identified"]
        result["oracle_cheaper"] = exact.cash < collected.cost
        result["oracle_cost"] = exact.cash
        alternatives[lifecycle.POLICIES[next]] = result
    return collected, alternatives


def run():
    chosen = writers.files.load(cohort.FROZEN)
    controls = dict(cohort.candidates())
    behavior = {"fitted": controls[chosen["fitted"]], "local_break_even": controls["local_break_even"]}
    stats = defaultdict(Counter)
    blocked = defaultdict(Counter)
    for label, world in cohort.cases(True):
        for name, policy in behavior.items():
            earlier = world.initial
            for i, phase in enumerate(world.phases):
                view = world.public(i, frozenset(earlier.raw), "hidden")
                selected, _ = lifecycle.normalize(policy(view), phase)
                actual, results = study_phase(world, i, earlier, selected)
                first = "materialized" if actual.metrics["snapshot"] else "partial"
                for action, result in results.items():
                    for by in (name + "/" + action, first + "/" + action, "all/" + action):
                        row = stats[by]
                        row["replays"] += 1
                        row["fully_identified"] += result["identified"]
                        row["budget_only_exact"] += result["budget_only_exact"]
                        row["cheaper_possible"] += result["oracle_cheaper"]
                        row["cheaper_identified"] += result["oracle_cheaper"] and result["identified"]
                        if "missing" in result:
                            blocked[by][result["missing"]] += 1
                earlier = data.Earlier(actual.raw, {}, 0, 0, 0)
    writers.files.save(OUT, dict(scores=stats, unresolved_replies=blocked))
    return sum(r["replays"] for k, r in stats.items() if k.startswith("all/"))


def signatures():
    paths = [OUT, PROTOCOL, cohort.SEAL, writers.ROOT / "vintage_lifecycle_shadow.py"]
    return {str(p.relative_to(writers.ROOT)): writers.files.sha(p.read_bytes()) for p in paths}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    n = run()
    result = signatures()
    if args.record:
        if SEAL.exists():
            raise ValueError("Receipt-only replay reference already exists")
        writers.files.save(SEAL, result)
    elif SEAL.exists() and writers.files.load(SEAL) != result:
        raise ValueError("Receipt-only replay differs")
    print(f"Verified {n} alternate policies on completed release receipts")
