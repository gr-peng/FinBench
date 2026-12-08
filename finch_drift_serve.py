"""Serve the FINCH silent-drift benchmark as a budgeted JSONL decision loop."""

import argparse
from collections import Counter
import json
from secrets import token_hex
import sys

import finch_drift_renewal_experiment as experiment

e = experiment.engine


class Session:
    def __init__(self, case, workload, schedule, width, price, addon, cap, budget, *, assist):
        spec, _, profiles, examples = experiment.facts()
        if (case not in examples or workload not in spec["workloads"] or schedule not in spec["schedules"]
                or not 1 <= width <= spec["workbook_views"] or cap not in spec["caps"]):
            raise ValueError("Choose a registered FINCH workbook, workload, and exposure cap")
        self.program = experiment.group(spec["workloads"][workload], width)
        all_worlds = experiment.expand(spec["schedules"][schedule], spec["workbook_views"])
        self.source = e.Provider(f"{case}/{workload}/{token_hex(8)}", profiles, self.program,
                                 all_worlds[:width], examples[case], price, spec["prices"]["point"], addon)
        self.book = e.Ledger(self.source.identity, self.source.open(), profiles)
        self.cap, self.budget, self.assist = cap, budget, assist
        self.lookahead = spec["lookahead"]
        self.index = 0
        self.spell = self.source.actual[0]
        self.spell_wrong = 0
        self.score = Counter()
        self.book.start(0)

    @property
    def done(self):
        return self.index == len(self.program)

    def observation(self):
        if self.done:
            return dict(done=True, spent=self.source.meter["ticks"], score=self.score)
        group = self.program[self.index]
        state = self.book.state
        predicted = state.predicted(group)
        limits = state.overwhelmed(group, self.cap, predicted)
        data = dict(done=False, workflow=self.source.identity, view=self.index,
                    demands=group, open_worlds=state.plausible, exposure=state.exposure.copy(),
                    current_observations=state.current.copy(), possible_reuse=predicted is not None and not limits,
                    threatened_profiles=limits, prices=dict(bundle=self.source.bundle, point=self.source.point,
                                                            addon=self.source.attachment),
                    remaining_ticks=self.budget - self.source.meter["ticks"], cap=self.cap,
                    profile_table=state.signatures if self.index == 0 else None,
                    commands={"point": {"action":"point","family":"sheet_here"},
                              "bundle": {"action":"bundle","addon":None}, "reuse":{"action":"reuse"}})
        if self.assist:
            data["directional_probes"] = e.distinguishing_points(state, limits, self.source.point,
                                                               self.source.bundle) if limits else ()
            data["suggested_addon"] = e.select_addon(
                state, self.index, group, self.program[self.index + 1:self.index + 1 + self.lookahead],
                self.cap, self.source.point, self.source.attachment)
        return data

    def finish_view(self, delivered):
        world = self.source.actual[self.index]
        truth = self.source.corpus[world][self.index]
        group = self.program[self.index]
        if self.spell != world:
            self.spell_wrong, self.spell = 0, world
        wrong = sum(delivered[f] != truth[f] for f in group)
        suppressed = sum(e.r.failed(delivered[f]) and not e.r.failed(truth[f]) for f in group)
        self.score.update(queries=len(group), wrong=wrong, suppressed_success=suppressed)
        self.spell_wrong += wrong
        self.score["worst_spell"] = max(self.score["worst_spell"], self.spell_wrong)
        if self.spell_wrong > self.cap:
            raise RuntimeError("The registered within-spell exposure bound failed")
        self.index += 1
        if not self.done:
            self.book.start(self.index)
        return dict(delivered=delivered, observation=self.observation())

    def pay(self, action, probe=None, addon=None):
        if self.source.meter["ticks"] + self.source.quote(action, addon) > self.budget:
            raise ValueError("The operation exceeds the remaining evidence budget")
        receipt = self.source.request(self.index, action, probe, addon)
        _, _, answers, _ = self.book.check(receipt)
        if action == "point":
            return dict(receipt=receipt, observation=self.observation())
        return dict(self.finish_view(answers), receipt=receipt)

    def step(self, request):
        if not isinstance(request, dict) or self.done:
            raise ValueError("Expected one action in a live workflow")
        action = request.get("action")
        if action == "point":
            family = request.get("family")
            if not isinstance(family, str) or family in self.book.state.current:
                raise ValueError("Select a published operation still absent from this view")
            return self.pay("point", probe=family)
        if action == "bundle":
            return self.pay("bundle", addon=request.get("addon"))
        if action == "reuse":
            return self.finish_view(self.book.reuse(self.program[self.index], self.cap))
        raise ValueError("Unknown renewal action")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", default="0")
    parser.add_argument("--workload", default="ordinary_blind")
    parser.add_argument("--schedule", default="same_engine_switch")
    parser.add_argument("--limit", type=int, default=32)
    parser.add_argument("--price", type=int, choices=(1, 4, 16), default=4)
    parser.add_argument("--addon", type=int, choices=(0, 1), default=0)
    parser.add_argument("--cap", type=int, choices=(0, 1, 2, 4), default=2)
    parser.add_argument("--budget", type=int, default=128)
    parser.add_argument("--assist", action="store_true")
    args = parser.parse_args()
    if args.budget < 0:
        parser.error("The evidence budget must be nonnegative")
    client = Session(args.case, args.workload, args.schedule, args.limit, args.price, args.addon,
                     args.cap, args.budget, assist=args.assist)
    print(json.dumps(client.observation()), flush=True)
    for line in sys.stdin:
        try:
            message = client.step(json.loads(line))
        except (TypeError, ValueError) as error:
            message = dict(error=str(error), observation=client.observation())
        print(json.dumps(message), flush=True)
        if client.done:
            break
