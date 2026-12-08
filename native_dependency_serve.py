"""Serve versioned executable dependency synthesis as a JSONL benchmark."""

import argparse
import json
from secrets import token_hex
import sys

import native_dependency_contracts as study


class Session:
    def __init__(self, mode, budget):
        if mode not in ("verdict", "witness") or type(budget) is not int or budget < 0:
            raise ValueError("Select a receipt view and a nonnegative calibration budget")
        self.namespace = "native-dependency/" + token_hex(10)
        self.mode = mode
        self.available = budget
        self.facts = study.capture(study.corpus())
        self.ledger = study.Ledger()
        self.known = study.training(self.facts, mode)
        for view in self.known:
            for stage, passed in view["observed"].items():
                self.ledger.observe(stage, study.BY_KEY[view["setting"]], passed)
        self.menu = {f"p{i}": values for i, values in enumerate(study.menu())}
        self.patch = None
        self.visited = set()
        self.report = None

    @property
    def done(self):
        return self.report is not None

    def observation(self):
        if self.done:
            return dict(done=True, score=self.report)
        probes = {key: dict(stage=stage, flags=setting.atoms(),
                            cost=self.facts[study.DEV[1]][setting.key][stage]["native_calls"])
                  for key, (setting, stage) in self.menu.items() if key not in self.visited}
        return dict(done=False, view=self.mode, remaining=self.available, fields=study.FIELDS, seed=self.known,
                    probes=probes, active_patch=self.patch, candidate_counts={k: len(v) for k, v in self.ledger.versions.items()},
                    commands=("probe", "propose", "submit"))

    def step(self, request):
        if self.done or not isinstance(request, dict):
            raise ValueError("Expected a dependency request in a live session")
        op = request.get("action")
        if op == "propose":
            self.patch = study.parse_patch(request["patch"])
            return dict(observation=self.observation())
        if op == "probe":
            probe = request.get("probe")
            if not isinstance(probe, str) or probe not in self.menu or probe in self.visited:
                raise ValueError("Select a published probe that has not run")
            setting, stage = self.menu[probe]
            row = self.facts[study.DEV[1]][setting.key][stage]
            if row["native_calls"] > self.available:
                raise ValueError("The probe exceeds the remaining calibration budget")
            index = len(self.visited)
            scope = study.receipts.r.commitment((study.DEV[1], setting.key))
            ticket, cost = study.receipts.issued(self.namespace, index, scope, (stage,), (stage,), "witness", lambda _: row)
            accepted, _ = study.receipts.consumed(ticket, self.namespace, index, scope, (stage,), (stage,), "witness")
            self.visited.add(probe)
            self.available -= cost
            self.ledger.observe(stage, setting, accepted)
            return dict(probe=probe, answer=accepted, receipt=ticket, observation=self.observation())
        if op == "submit":
            if self.patch is None:
                raise ValueError("Propose a typed dependency patch before submitting")
            names = tuple(name for name in self.facts if name not in study.DEV)
            def direct(stage, setting):
                return study.accepts(self.patch[stage], setting.atoms())

            self.report = dict(unverified=study.assess(self.facts, names, direct),
                               guarded=study.assess(self.facts, names, self.ledger.predict),
                               conflicts=self.ledger.conflicts, probes=len(self.visited))
            return self.observation()
        raise ValueError("Unknown dependency synthesis request")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--view", choices=("verdict", "witness"), default="witness")
    parser.add_argument("--budget", type=int, default=10)
    args = parser.parse_args()
    session = Session(args.view, args.budget)
    print(json.dumps(session.observation()), flush=True)
    for line in sys.stdin:
        try:
            result = session.step(json.loads(line))
        except (TypeError, ValueError, KeyError) as error:
            result = dict(error=str(error), observation=session.observation())
        print(json.dumps(result), flush=True)
        if session.done:
            break


if __name__ == "__main__":
    main()
