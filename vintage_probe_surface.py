"""Cross incumbent visibility with the syntax used to author an evidence-acquisition patch."""

import argparse
import json

import vintage_probe as sim
import vintage_probe_writer as writers

PROTOCOL = writers.PROTOCOL.with_name("vintage_probe_surface.json")
CACHE = writers.OUT / "vintage_probe_surface_flash.jsonl"
FROZEN = writers.OUT / "vintage_probe_surface_programs.json"
GATED_PARENT = {"stop": ":eq=1", "emit": "CASE WHEN :kind=0 THEN 0 ELSE 300 END", "read": "200"}
GATED = ('Return only JSON {"stop":"one SQLite scalar","emit":"one SQLite scalar","read":"one SQLite scalar"}. '
         'These three expressions execute repeatedly on all callers. stop must be 0 or 1. When stop is 1, '
         'emit gives the final caller action. When stop is 0, read gives a cell purchase or action 200 for a full answer. ')


def prompt(variant, arm):
    surface, visible, evidence = arm.split("/")
    if surface == "one" and visible == "shown":
        return writers.prompt(variant, evidence)
    body, _ = writers.INTERFACE.rsplit("The current deployed action is ", 1)
    if surface == "gated":
        body = GATED + body[body.index("A sequence of published financial levels"):]
    if visible == "shown":
        body += "The current deployed program is " + json.dumps(GATED_PARENT, sort_keys=True) + "."
    if evidence == "both":
        body += writers.INCIDENT + writers.CALLER
    return writers.BRIEFS[variant] + body


class GatedPolicy:
    def __init__(self, obj):
        self.parts = {}
        self.error = None
        if not isinstance(obj, dict) or set(obj) != set(GATED_PARENT):
            self.error = "Expected stop, emit, and read"
            return
        for k in GATED_PARENT:
            p = sim.SqlPolicy({"action": obj[k]})
            self.parts[k] = p
            if p.error:
                self.error = p.error

    def __call__(self, s):
        if self.error:
            return None
        stop = self.parts["stop"](s)
        if type(stop) is not int or stop not in (0, 1):
            return None
        action = self.parts["emit" if stop else "read"](s)
        move = sim.classify(action, s)
        if (stop and move == "emit") or (not stop and move in ("probe", "full")):
            return action
        return None

    def close(self):
        for p in self.parts.values():
            p.close()


def freeze(live):
    arms = [f"{s}/{v}/{e}" for s, v in (("one", "hidden"), ("gated", "shown"), ("gated", "hidden"))
            for e in ("docs", "both")]
    results = writers.generate(live, prompt, arms, CACHE, "vintage_probe_surface")
    initial = writers.files.load(writers.FROZEN)["proposals"]
    for variant in range(2):
        for e in ("docs", "both"):
            key = "one/shown/" + e
            if prompt(variant, key) != writers.prompt(variant, e):
                raise ValueError("Matched prompt changed")
            results[f"{variant}/{key}"] = initial[f"{variant}/{e}"]
    payload = dict(proposals=results, protocol_sha256=writers.files.sha(PROTOCOL.read_bytes()),
                   initial_sha256=writers.files.sha(writers.FROZEN.read_bytes()))
    if FROZEN.exists() and writers.files.load(FROZEN) != payload:
        raise ValueError("Visibility experiment differs from the frozen submission")
    writers.files.save(FROZEN, payload)
    print("Frozen 16 surface and visibility cells, reusing four original calls")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--live-campus", action="store_true")
    freeze(p.parse_args().live_campus)
