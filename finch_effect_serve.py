"""Serve the FINCH dependency-discovery benchmark as an agent JSONL task."""

import argparse
import json
import sys

import finch_effect_discovery_experiment as study

r = study.rules


class Interaction:
    def __init__(self, budget, *, blind=False, routing_shift=False):
        self.protocol, self.versions, self.training, self.heldout = study.data()
        self.families = self.protocol["families"]
        self.fields = self.protocol["public_components"]
        self.budget, self.done = budget, False
        self.history = [r for r in self.training if r["name"] in ("base", "correlated")]
        self.authority = r.trusted_support(self.history, self.families)
        self.auditor = r.Auditor(self.training, self.families, self.fields)
        self.menu = {(pair.a, pair.b): pair for pair in r.pairs(self.training, self.fields)}
        r.seed(self.auditor, self.menu.values(), self.families, self.fields)
        if blind:
            stimuli = study.load(study.BLIND_PROMPT)
            self.family_alias, self.field_alias = stimuli["effects"], stimuli["keys"]
            self.problem = stimuli["prompt"]
        else:
            self.family_alias = dict(zip(self.families, self.families, strict=True))
            self.field_alias = dict(zip(self.fields, self.fields, strict=True))
            self.problem = study.load(study.PROMPT)["prompt"]
        if routing_shift:
            variants = self.protocol["variants"]
            self.heldout = [dict(row, route={"calc": "hyperformula"})
                            if variants.index(row["name"]) >= len(variants) // 2 else row for row in self.heldout]

    def start(self):
        return dict(budget=self.budget, families=list(self.family_alias), public_components=list(self.field_alias),
                    development_rows=list(self.auditor.public), problem=self.problem,
                    actions={"compare": {"action": "compare", "a": self.history[0]["id"],
                                         "b": self.history[1]["id"]},
                             "commit": {"action": "commit", "rules": {}}})

    def compare(self, a, b):
        if type(a) is not str or type(b) is not str:
            raise ValueError("Comparison requires two published development IDs")
        pair = self.menu.get((a, b), self.menu.get((b, a)))
        if pair is None:
            raise ValueError("Comparison requires distinct development IDs")
        cached = all((pair.a, pair.b, family) in self.auditor.receipts for family in self.families)
        if self.auditor.paid >= self.budget and not cached:
            raise ValueError("The counterfactual exceeds the remaining diagnostic budget")
        result = self.auditor.batch(pair)
        return dict(a=a, b=b, changed=sorted(alias for alias, label in self.field_alias.items() if label in pair.delta),
                    effect={alias: result[f] for alias, f in self.family_alias.items()})

    def commit(self, source):
        if type(source) is not dict or not set(source) <= self.family_alias.keys():
            raise ValueError("Expected dependency declarations keyed by known family IDs")
        declared, providers = {}, {}
        for alias, rule in source.items():
            if type(rule) is not dict or set(rule) != {"keys", "providers"}:
                raise ValueError("A rule needs a dependency list and provider declarations")
            public, names = rule["keys"], rule["providers"]
            if (type(public) is not list or type(names) is not list
                    or any(type(x) is not str for x in public + names)
                    or not set(public) <= self.field_alias.keys() or not set(names) <= set(r.PROVIDERS)):
                raise ValueError("A rule uses an unknown public field or provider")
            family = self.family_alias[alias]
            declared[family] = {self.field_alias[k] for k in public}
            providers[family] = {p: self.authority[family][p] for p in names if p in self.authority[family]}
        outcome, _ = r.replay(self.heldout, self.training, declared, providers, self.families, self.versions)
        self.done = True
        return dict(done=True, metrics=outcome,
                    total_ticks={price: self.auditor.paid + price * outcome["total"]["fresh"]
                                 for price in self.protocol["read_prices"]})

    def step(self, request):
        if type(request) is not dict or self.done:
            raise ValueError("Expected an action within an active session")
        action = request.get("action")
        if action == "compare":
            result = self.compare(request.get("a"), request.get("b"))
        elif action == "commit":
            result = self.commit(request.get("rules"))
        else:
            raise ValueError("Unknown evidence action")
        return dict(result, spent=self.auditor.paid, remaining=self.budget - self.auditor.paid)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", type=int, default=8)
    parser.add_argument("--blind", action="store_true")
    parser.add_argument("--routing-shift", action="store_true")
    args = parser.parse_args()
    if args.budget < 0:
        parser.error("Diagnostic budget must be nonnegative")
    session = Interaction(args.budget, blind=args.blind, routing_shift=args.routing_shift)
    print(json.dumps(session.start(), ensure_ascii=False), flush=True)
    for line in sys.stdin:
        try:
            result = session.step(json.loads(line))
        except (ValueError, TypeError) as error:
            result = dict(error=str(error), spent=session.auditor.paid, remaining=session.budget - session.auditor.paid)
        print(json.dumps(result, ensure_ascii=False), flush=True)
        if session.done:
            break
