"""JSON Lines evaluation sessions for the native budgeted diagnosis tasks."""

import argparse
import json
import sys

from benchmark import stable
from probe_decision import HOLD
import quantstats_probe_transfer as quant
import talib_probe_budget as ta
import talib_probe_fixture as fixture
from talib_state_replay import CALIBRATION_AMOUNT

SUITES = ("talib", "quantstats")


class Session:
    def __init__(self, problem, world, budget, header):
        if type(budget) is not int or budget < 0:
            raise ValueError("The probe budget must be a nonnegative integer")
        self.problem = problem
        self.world = world
        self.remaining = budget
        self.initial_budget = budget
        self.header = header
        self.states = problem.initial
        self.observations = {}
        self.invalid_moves = 0
        self.finished = False

    def public(self):
        return {
            **self.header,
            "remaining_budget": self.remaining,
            "probes": {
                probe: cost
                for probe, cost in self.problem.costs.items()
                if probe not in self.observations and cost <= self.remaining
            },
            "decisions": sorted({HOLD, *self.problem.approvals.values()}),
            "actions": [{"probe": "probe id"}, {"commit": "decision"}],
        }

    def reject(self, reason):
        self.invalid_moves += 1
        return {
            "status": "invalid",
            "error": reason,
            "remaining_budget": self.remaining,
        }

    def step(self, action):
        if self.finished:
            return self.reject("This evaluation has ended")
        if not isinstance(action, dict) or len(action) != 1:
            return self.reject("Provide exactly one probe or commit")
        if "probe" in action:
            probe = action["probe"]
            if not isinstance(probe, str) or probe not in self.public()["probes"]:
                return self.reject("Probe is unavailable within this budget")
            outcome = self.world["observations"][probe]
            self.remaining -= self.problem.costs[probe]
            self.observations[probe] = outcome
            self.states = self.problem.retain(self.states, probe, outcome)
            return {
                "status": "observed",
                "probe": probe,
                "outcome": outcome,
                "remaining_budget": self.remaining,
            }
        submitted = action.get("commit")
        if submitted not in self.public()["decisions"]:
            return self.reject("Decision is not in this task's contract")
        self.finished = True
        certified = self.problem.classify(self.states, self.observations)
        accepted = submitted if submitted in (HOLD, certified) else HOLD
        return {
            "status": "complete",
            "submitted": submitted,
            "applied": accepted,
            "unsupported_authorization": submitted != accepted,
            "correct": accepted == self.world["decision"],
            "spent": self.initial_budget - self.remaining,
            "probes": len(self.observations),
            "invalid_moves": self.invalid_moves,
        }


def suite_cases(suite):
    if suite == "talib":
        data = json.loads(fixture.OUT.read_text())
        problems = ta.get_problems(data, "support", 5, allow=1, deny=7)
        for version, bundle in data["versions"].items():
            for row in bundle["trials"]:
                requested = row["requested"]
                case_id = stable(
                    suite, version, row["instrument"], requested, row["kind"]
                )
                header = {
                    "suite": suite,
                    "case_id": case_id,
                    "requested_setting": requested,
                    "configured_amount": CALIBRATION_AMOUNT,
                    "legacy_destination": data["legacy_destinations"][requested],
                    "contract": "Approve an exact known physical setting write or hold.",
                    "decision_meanings": {
                        "current": "The named native setting was written without extra changes.",
                        "legacy": "The confirmed historical redirection still requires its existing repair.",
                    },
                    "probe_meanings": {
                        "support": "Compare the finite output interval before and after the write.",
                        "panel": "Compare finite intervals of the listed indicator group.",
                        "audit-c": "Independently read the complete native settings.",
                    },
                }
                yield case_id, problems[requested, "guarded"], row, header
    elif suite == "quantstats":
        recorded = json.loads(quant.OUT.read_text())
        guarded = quant.get_models(recorded["training"])["guarded"]
        for row in recorded["evaluation_cases"]:
            case_id = stable(suite, row["version"], str(row["window"]), row["scenario"])
            header = {
                "suite": suite,
                "case_id": case_id,
                "contract": "Approve the shared worker, approve isolation for only key A, or hold.",
                "decision_meanings": {
                    "current": "Reuse the existing worker for all three declared cache keys.",
                    "legacy": "Isolate only key A and keep the other two keys.",
                },
                "probe_meanings": {
                    "kind": "Compare the returned container type at one declared cache key.",
                    "schema": "Compare the type and column names at one declared cache key.",
                    "value": "Check the reported numeric value at one declared cache key.",
                    "audit-cache": "Return four booleans for matches at keys A, B, C and for the isolated replacement at A.",
                },
            }
            yield case_id, guarded, row, header
    else:
        raise ValueError(f"Unknown suite: {suite}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", default="talib", choices=SUITES)
    parser.add_argument("--budget", type=int, default=7)
    destinations = parser.add_mutually_exclusive_group(required=True)
    destinations.add_argument("--list", action="store_true")
    destinations.add_argument("--case")
    args = parser.parse_args()
    if args.list:
        print(json.dumps([header for _, _, _, header in suite_cases(args.suite)]))
        return
    found = next(
        (item for item in suite_cases(args.suite) if item[0] == args.case), None
    )
    if found is None:
        parser.error("Unknown case ID for this suite")
    _, problem, world, header = found
    session = Session(problem, world, args.budget, header)
    print(json.dumps(session.public()), flush=True)
    for line in sys.stdin:
        try:
            action = json.loads(line)
        except ValueError:
            output = session.reject("Invalid JSON")
        else:
            output = session.step(action)
        print(json.dumps(output), flush=True)
        if session.finished:
            return
    print(
        json.dumps({"status": "incomplete", "remaining_budget": session.remaining}),
        flush=True,
    )


if __name__ == "__main__":
    main()
