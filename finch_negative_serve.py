"""Run a budgeted, multi-view FINCH capability revalidation task over JSONL."""

import argparse
from collections import Counter
import json
import sys

import finch_negative_capability_experiment as study

cap, r = study.cap, study.r


class Interaction:
    def __init__(self, name, limit, budget, product, price):
        spec, epochs, train, streams, keys, eligible, declarations, _, _ = study.preparations()
        if name not in streams:
            raise ValueError("Unknown provider trajectory")
        self.rows, self.catalogue = streams[name][:limit], study.registry(keys, eligible, epochs)
        self.bundled = product == "bundle"
        self.budget, self.price = budget, price
        self.families = tuple(self.catalogue)
        self.provider = cap.Provider(train + self.rows, epochs, self.families, declarations, bundled=self.bundled,
                                     price=spec["pricing"]["catalogue_quote"], lease=32 if name == "lease" else 64,
                                     stop=len(self.rows))
        self.positive = study.baseline(self.provider, self.catalogue, train, self.families, "positive_only").positive
        self.ledger = cap.Ledger()
        self.tasks = [(row, provider) for row in self.rows for provider in r.PROVIDERS]
        self.at = 0
        self.attempted = set()
        self.cached = {}
        self.grade = Counter()

    @property
    def spent(self):
        return self.provider.paid * self.price + self.provider.capability_ticks

    @property
    def done(self):
        return self.at == len(self.tasks)

    def current(self):
        if self.done:
            raise ValueError("The episode has ended")
        row, name = self.tasks[self.at]
        route = self.provider.metadata(row["id"], name)
        return row, name, route

    def available(self):
        row, name, route = self.current()
        values = self.cached.copy()
        for family in self.families:
            if family in values:
                continue
            absence = self.ledger.lookup(route, family)
            if absence is not None:
                values[family] = absence
                continue
            profile = self.provider.epoch(row["id"], name)
            key = r.scope_key(self.catalogue[family], family, name, profile, row["context"])
            if key in self.positive.data:
                # The existing verified Cache checks the receipt against the current scope.
                values[family] = self.positive.run(row["id"], name, family, row["context"])
        return values

    def observation(self):
        if self.done:
            return dict(done=True, spent=self.spent, score=self.grade)
        row, name, route = self.current()
        known = self.available()
        offers = {}
        for family in self.families:
            quote = self.provider.offer(route, family)
            if quote is not None and family not in known:
                offers[family] = dict(price=quote.price, issued=quote.issued, expires_before=quote.expires)
        return dict(done=False, view=row["id"], scope=route.scope, step=route.step, questions=self.families,
                    remaining=self.budget - self.spent, quote_menu=offers, known=known,
                    read_ticks=self.price, product="bundle" if self.bundled else "formula",
                    commands={"buy": {"action": "buy", "family": "sheet_here"},
                              "read": {"action": "read", "family": "sheet_here"} if not self.bundled else {"action": "read"},
                              "commit": {"action": "commit", "answers": {f: "a scalar or error" for f in self.families}}})

    def reserve(self, price):
        if self.spent + price > self.budget:
            raise ValueError("The requested evidence exceeds the remaining budget")

    def read(self, family):
        row, name, route = self.current()
        if not self.bundled and (type(family) is not str or family not in self.families):
            raise ValueError("Expected one published family for formula pricing")
        requested = self.families if self.bundled else (family,)
        if all(f in self.cached for f in requested):
            raise ValueError("The authoritative answer is already held")
        attempt = (row["id"], name, None if self.bundled else family)
        if attempt in self.attempted and (attempt, "retry") in self.attempted:
            raise ValueError("The transient retry allowance is exhausted")
        self.reserve(self.price)
        for target in requested:
            ticket = self.provider.read(row["id"], name, target)
            response, = r.verify(cap.KEYS[name], ticket, "read", name, self.provider.epoch(row["id"], name),
                                 row["id"], target, r.commitment(row["context"]))
            if response == cap.TIMEOUT:
                if attempt in self.attempted:
                    self.attempted.add((attempt, "retry"))
                self.attempted.add(attempt)
                return dict(transient=True, evidence=ticket)
            self.cached[target] = response
            projected = r.scope_key(self.catalogue[target], target, name, self.provider.epoch(row["id"], name),
                                    row["context"])
            if not r.failed(response) and projected is not None:
                self.positive.data[projected] = name, self.provider.epoch(row["id"], name), row["context"].copy(), ticket
        return dict(responses=self.cached.copy(), transient=False)

    @staticmethod
    def equivalent(left, right):
        return left == right and (isinstance(left, bool) == isinstance(right, bool))

    def step(self, request):
        if type(request) is not dict:
            raise ValueError("Expected a JSON tool action")
        row, name, route = self.current()
        action = request.get("action")
        if action == "buy":
            family = request.get("family")
            if type(family) is not str or family not in self.families or family in self.available():
                raise ValueError("Choose one outstanding published capability")
            offer = self.provider.offer(route, family)
            if offer is None:
                raise ValueError("The current adapter offers no negative capability for this formula")
            self.reserve(offer.price)
            evidence = self.provider.buy(offer, route)
            result = dict(outcome=self.ledger.admit(offer, evidence, route), evidence=evidence)
        elif action == "read":
            result = self.read(request.get("family"))
        elif action == "commit":
            answers = request.get("answers")
            if type(answers) is not dict or set(answers) != set(self.families):
                raise ValueError("Submit one answer for each published formula family")
            available = self.available()
            for family, got in answers.items():
                self.grade.update(total=1, correct=self.equivalent(got, r.value_from(row, family, name)),
                                  supported=family in available and self.equivalent(got, available[family]))
            self.at += 1
            self.cached.clear()
            result = {}
        else:
            raise ValueError("Unknown capability action")
        return dict(result, observation=self.observation())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stream", default="natural", choices=("natural", "route_change", "adapter_change", "timeout", "lease"))
    parser.add_argument("--product", default="bundle", choices=("bundle", "formula"))
    parser.add_argument("--limit", type=int, default=4)
    parser.add_argument("--budget", type=int, default=25)
    parser.add_argument("--price", type=int, choices=(1, 4, 16), default=1)
    args = parser.parse_args()
    if args.limit <= 0 or args.budget < 0:
        parser.error("The view limit must be positive and the budget nonnegative")
    game = Interaction(args.stream, args.limit, args.budget, args.product, args.price)
    print(json.dumps(game.observation()), flush=True)
    for line in sys.stdin:
        try:
            reply = game.step(json.loads(line))
        except (TypeError, ValueError) as error:
            reply = dict(error=str(error), observation=game.observation())
        print(json.dumps(reply), flush=True)
        if game.done:
            break
