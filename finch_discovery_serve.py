"""Serve priced status probes when a spreadsheet provider has no capability directory."""

import argparse
from collections import Counter
import json
from secrets import token_hex
import sys

import finch_capability_discovery_experiment as study
from finch_discovery_action_quotes import first_quotes

d = study.learner


class Interaction:
    def __init__(self, case, profile, compiler, demand, length, price, ticks, *, scope, timeout, shift, assist=False):
        cfg, _, signatures, corpus = study.prepare()
        if case not in corpus or profile not in cfg["registered_profiles"]:
            raise ValueError("Use a registered unseen workbook and engine profile")
        if demand not in cfg["workloads"] or not 1 <= length <= len(corpus[case][profile]):
            raise ValueError("Use a registered workload and a supported horizon")
        group = study.demands(cfg["workloads"][demand], length)
        known = {x: signatures[x] for x in cfg["registered_profiles"]}
        actual = (profile,) * length
        pinned = {"registry": True, "stable": "stable", "none": False}[scope]
        if shift:
            if pinned:
                raise ValueError("A backend swap requires the unpinned experiment")
            target = "calc_native" if profile != "calc_native" else "hyperformula"
            cut = length // 2
            actual = actual[:cut] + (target,) * (length - cut)
        self.feed = d.Provider(f"{case}/{compiler}/{demand}/{token_hex(8)}", signatures, group, actual, corpus[case],
                               {"bundle": price, "probe": cfg["probe_price"]}, registered=known,
                               pin=pinned, timeout=timeout)
        self.book = d.Ledger(self.feed.name, known, self.feed.open())
        self.calibration = known
        self.max_probes = cfg["maximum_probes_per_lease"]
        self.cursor, self.ticks, self.mode = 0, ticks, scope
        self.result = Counter()
        self.probes = set()
        self.assist = assist
        direct = scope == "stable"
        self.planner = d.DiagnosticPlan(known, group, dict.fromkeys(known, 1), price, cfg["probe_price"], direct=direct)

    @property
    def spent(self):
        return sum(self.feed.billed.values())

    @property
    def done(self):
        return self.cursor == len(self.feed.demands)

    def observation(self):
        if self.done:
            return dict(done=True, spent=self.spent, score=self.result)
        requested = self.feed.demands[self.cursor]
        state = dict(done=False, session=self.feed.name, view=self.cursor, required=requested, remaining_ticks=self.ticks - self.spent,
                    accepted_scope=self.mode, scope_conflicts=self.book.conflicts,
                    possible_profiles=self.book.worlds if self.book.stable else (),
                    witnessed_failures=self.book.proved(), reusable=self.book.derive(requested),
                    profile_calibration=self.calibration if self.cursor == 0 else None,
                    quotes=self.feed.prices, remaining_probes=self.max_probes - len(self.probes),
                    commands={"probe": {"action": "probe", "family": "sheet_here"},
                              "reuse": {"action": "reuse"}, "bundle": {"action": "bundle"}})
        if self.assist:
            state["commands"]["quote"] = {"action": "quote"}
        return state

    def quote(self):
        if not self.assist:
            raise ValueError("Verified continuation quotes are disabled for this run")
        if not self.book.stable or not self.book.worlds or (self.mode == "registry" and not self.book.scoped):
            return dict(remaining_costs={}, immediate_bundle_price=self.feed.prices["bundle"],
                        observation=self.observation())
        known = self.book.proved() if self.planner.direct else ()
        values = first_quotes(self.planner, self.cursor, self.book.worlds, self.max_probes - len(self.probes), known)
        prices = {"reuse": 0, "bundle": self.feed.prices["bundle"], "probe": self.feed.prices["probe"]}
        afford = {k: v for k, v in values.items() if prices[k.split(":")[0]] <= self.ticks - self.spent}
        return dict(remaining_costs=afford, observation=self.observation())

    def advance(self, answers):
        target = self.feed.values[self.feed.worlds[self.cursor]][self.cursor]
        for family in self.feed.demands[self.cursor]:
            self.result.update(queries=1, matches=answers[family] == target[family])
        self.cursor += 1
        return dict(delivered=answers, observation=self.observation())

    def step(self, request):
        if not isinstance(request, dict) or self.done:
            raise ValueError("Expected an action in a live session")
        mode = request.get("action")
        required = self.feed.demands[self.cursor]
        if mode == "quote":
            return self.quote()
        if mode == "reuse":
            answer = self.book.derive(required)
            if answer is None:
                raise ValueError("The current receipts do not establish every required result")
            return self.advance(answer)
        if mode == "probe":
            family = request.get("family")
            if not isinstance(family, str) or family not in next(iter(self.calibration.values())):
                raise ValueError("Expected one published probe operation")
            tested = (family,)
        elif mode == "bundle":
            tested = required
        else:
            raise ValueError("Unknown evidence action")
        request_id = self.cursor, mode, tested
        if self.feed.attempts[request_id] >= 2:
            raise ValueError("The registered transport retry was already attempted")
        if mode == "probe" and request_id not in self.probes and len(self.probes) >= self.max_probes:
            raise ValueError("The session probe allowance is exhausted")
        if self.spent + self.feed.prices[mode] > self.ticks:
            raise ValueError("The requested receipt exceeds the remaining budget")
        if mode == "probe":
            self.probes.add(request_id)
        envelope = self.feed.request(self.cursor, mode, tested)
        codes, result = self.book.admit(envelope, self.cursor, mode, tested)
        if any(code is None for code in codes):
            return dict(retryable=True, receipt=envelope, observation=self.observation())
        if mode == "bundle":
            return dict(self.advance(dict(zip(tested, result, strict=True))), receipt=envelope)
        return dict(receipt=envelope, observation=self.observation())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", default="0")
    parser.add_argument("--true-profile", default="hyperformula")
    parser.add_argument("--workload", default="staggered")
    parser.add_argument("--limit", type=int, default=4)
    parser.add_argument("--price", type=int, default=4, choices=(1, 4, 16))
    parser.add_argument("--budget", type=int, default=32)
    parser.add_argument("--scope", choices=("registry", "stable", "none"), default="registry")
    parser.add_argument("--timeout", action="store_true")
    parser.add_argument("--shift", action="store_true")
    parser.add_argument("--assist", action="store_true")
    args = parser.parse_args()
    if args.budget < 0:
        parser.error("The budget must be nonnegative")
    game = Interaction(args.case, args.true_profile, "discovery", args.workload, args.limit, args.price, args.budget,
                       scope=args.scope, timeout=args.timeout, shift=args.shift, assist=args.assist)
    print(json.dumps(game.observation()), flush=True)
    for line in sys.stdin:
        try:
            reply = game.step(json.loads(line))
        except (TypeError, ValueError) as error:
            reply = dict(error=str(error), observation=game.observation())
        print(json.dumps(reply), flush=True)
        if game.done:
            break
