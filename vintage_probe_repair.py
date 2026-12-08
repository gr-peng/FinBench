"""Generate matched second edits, with or without a counterexample to the parent's own action."""

import argparse
from functools import lru_cache
import json

import vintage_probe as bench
import vintage_probe_writer as writers

REGISTRATION = writers.PROTOCOL.with_name("vintage_probe_learning.json")
RESPONSES = writers.OUT / "vintage_probe_repair_flash.jsonl"
FROZEN = writers.OUT / "vintage_probe_repaired.json"


def sample_pair(terminal, g, q):
    known, different = terminal["known"], terminal["different"]
    outputs = {}
    for world in range(1 << g):
        if world & known == different:
            label = bench.oracle_by_transitions(world, g, q)
            if label not in outputs:
                levels = [(world >> i) & 1 for i in range(g + 1)]
                outputs[label] = dict(normalized_levels=levels, correct_action=label)
    return list(outputs.values())[:2]


def first_failure(program, alert):
    policy = bench.SqlPolicy(program)
    try:
        for g in (1, 2, 4, 8):
            cutoffs = range(1, g + 1) if alert else (0,)
            for q in cutoffs:
                for w in range(1 << g):
                    trace = []
                    score = bench.run(policy, g, w, q, 20, trace=trace)
                    if score["unsupported"] or score["wrong"]:
                        return dict(g=g, q=q, fee=20, trace=trace,
                                    histories_consistent_with_observations=sample_pair(trace[-1], g, q))
    finally:
        policy.close()
    return None


@lru_cache(maxsize=1)
def parents():
    return writers.files.load(writers.FROZEN)["proposals"]


def prompt(variant, arm):
    original, intervention = arm.split("/")
    parent = parents()[f"{variant}/{original}"]["source"]
    message = (writers.prompt(variant, original) + " One maintenance edit was attempted. "
               "The program to revise now is " + json.dumps(parent, sort_keys=True)
               + ". Reconsider its evidence and cost. Write the improved executable action using the same JSON interface.")
    if intervention == "counterexample":
        errors = [first_failure(parent, alert) for alert in (False, True)]
        message += (" A development verifier found the following results for that attempted edit. They use synthetic binary "
                    "levels normalized relative to the terminal level. A null result means no unsupported answer was found. "
                    + json.dumps(errors, sort_keys=True))
    return message


def freeze(live):
    arms = [f"{arm}/{intervention}" for arm in writers.ARMS for intervention in ("retry", "counterexample")]
    p = writers.generate(live, prompt, arms, RESPONSES, "vintage_probe_second_edit")
    payload = dict(proposals=p, parents_sha256=writers.files.sha(writers.FROZEN.read_bytes()),
                   registration_sha256=writers.files.sha(REGISTRATION.read_bytes()))
    if FROZEN.exists() and writers.files.load(FROZEN) != payload:
        raise ValueError("Second edits differ from frozen outputs")
    writers.files.save(FROZEN, payload)
    print("Frozen matched second edits", len(p))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--live-campus", action="store_true")
    freeze(p.parse_args().live_campus)
