"""Serve budgeted FINCH evidence tasks as a JSONL agent interaction."""

import argparse
import json
import re
import sys

import finch_release_experiment as experiment

r = experiment.r
CELL = re.compile(r"[A-Z]{1,3}[1-9][0-9]{0,6}")


class Interaction:
    def __init__(self, case, assets, protocol, limit, budget, price):
        self.key, self.case = experiment.FIXTURE_KEY, case
        self.budget, self.price = budget * 4, price * 4
        fees = protocol["credits"]
        self.raw_price = round(4 * fees["raw_cell"])
        before, after = experiment.prepare(assets, protocol["limits"]["provenance_cache_max_cells"])
        self.before = experiment.boot(case, assets, before, protocol)
        self.old_id, self.new_id = [asset["sha256"] for asset in assets]
        self.provider = r.Provider(self.key, case, before[0], self.old_id, self.new_id, after[0], after[1])
        self.outputs = after[1]
        self.questions = {str(i): key for i, key in enumerate(
            sorted(after[2], key=lambda address: r.commitment([case, address]))[:limit], 1)}
        if not self.questions:
            raise ValueError("The selected case has no registered formula queries")
        self.hints = {}
        for query, address in self.questions.items():
            proof = r.dynamic_proof(self.before, address)
            if proof is not None:
                self.hints[query] = dict(value=self.before.nodes[address].value, dependencies=sorted(proof))
        self.scopes = None
        self.quotes = {}
        for channel in protocol["released_channels"]:
            n = len({r.bucket(address, channel) for address in self.provider._changed})
            self.quotes[channel] = round(4 * (fees["manifest_fixed"] + n * fees["manifest_per_scope"]))
        self.raw, self.settled = {}, {}
        self.spent, self.done = 0, False

    def start(self):
        return dict(case=self.case, generation=self.new_id, previous_generation=self.old_id,
                    budget_ticks=self.budget / 4, raw_ticks=self.raw_price / 4, settled_ticks=self.price / 4,
                    manifest_ticks={k: v / 4 for k, v in self.quotes.items()},
                    questions=self.questions, prior=self.hints, commands={
                        "manifest": {"action": "manifest", "channel": "cell"},
                        "raw": {"action": "raw", "address": ["sheet", "A1"]},
                        "settled": {"action": "settled", "query": "1"},
                        "finish": {"action": "finish", "answers": {"1": "a scalar"}}
                    })

    def reserve(self, ticks):
        if self.spent + ticks > self.budget:
            raise ValueError("Action exceeds the remaining evidence budget")
        self.spent += ticks

    def manifest(self, channel):
        if channel not in self.quotes or self.scopes is not None:
            raise ValueError("Choose one published evidence manifest")
        self.reserve(self.quotes[channel])
        envelope = self.provider.manifest(channel)
        scopes, = r.verify(self.key, envelope, "change", self.case, self.old_id, self.new_id, channel)
        self.scopes = channel, frozenset(scopes)
        return dict(changed_scopes=scopes, channel=channel, receipt=envelope)

    def compute(self, address, visiting, memo):
        if address in memo:
            return memo[address]
        if address in self.settled:
            return self.settled[address].content
        if address in visiting:
            raise r.formula.Unsupported("Circular dependency")
        atom = self.raw.get(address)
        if atom is None and self.scopes:
            channel, changes = self.scopes
            if r.bucket(address, channel) not in changes:
                old = self.before.nodes.get(address)
                # Validating the old runtime's direct dependencies permits closed branches to remain unread.
                visiting.add(address)
                try:
                    if old and old.certified:
                        resolved = ((prior, self.compute(dep, visiting, memo)) for dep, prior in old.used)
                        if all(type(prior) is type(current) and prior == current for prior, current in resolved):
                            memo[address] = old.value
                            return old.value
                except r.formula.Unsupported:
                    pass
                finally:
                    visiting.remove(address)
                atom = self.before.atoms.get(address)
        if atom is None:
            raise r.formula.Unsupported("Current input was never acquired")
        if atom.kind in ("n", "s", "b", "blank", "inlineStr"):
            memo[address] = atom.content
            return atom.content
        if atom.kind != "f" or (address in self.before.rejected and atom == self.before.atoms.get(address)):
            raise r.formula.Unsupported("Opaque formula settlement required")
        visiting.add(address)
        try:
            result = r.formula.scalar(r.formula.parse(atom.content), address[0],
                                      lambda a: self.compute((a[0].casefold(), a[1]), visiting, memo),
                                      self.before.maximum)
        finally:
            visiting.remove(address)
        memo[address] = result
        return result

    def finish(self, answers):
        if not isinstance(answers, dict) or set(answers) != set(self.questions):
            raise ValueError("Provide an answer for every query exactly once")
        if any(type(value) not in (str, int, float, bool, type(None)) for value in answers.values()):
            raise ValueError("Query answers must be scalar JSON")
        per_query = {}
        for query, address in self.questions.items():
            answer = answers[query]
            try:
                supported = r.agrees(answer, self.compute(address, set(), {}))
            except (r.formula.Unsupported, RecursionError):
                supported = False
            per_query[query] = dict(correct=r.agrees(answer, self.outputs[address].content), supported=supported)
        self.done = True
        return dict(outcomes=per_query, correct=sum(row["correct"] for row in per_query.values()),
                    supported=sum(row["supported"] for row in per_query.values()), done=True)

    def step(self, request):
        if not isinstance(request, dict) or self.done:
            raise ValueError("Expected an action in an open session")
        action = request.get("action")
        if action == "manifest":
            output = self.manifest(request.get("channel"))
        elif action in ("raw", "settled"):
            if action == "raw":
                key = request.get("address")
                if (type(key) is not list or len(key) != 2 or any(type(x) is not str for x in key)
                        or not CELL.fullmatch(key[1].upper())):
                    raise ValueError("Expected a canonical worksheet and cell coordinate")
                address, target, ticks = (key[0].casefold(), key[1].upper()), self.raw, self.raw_price
            else:
                query = request.get("query")
                if type(query) is not str or query not in self.questions:
                    raise ValueError("Expected a published query identifier")
                address, target, ticks = self.questions[query], self.settled, self.price
            if address in target:
                raise ValueError("This receipt is already held")
            self.reserve(ticks)
            envelope = self.provider.read(address, action)
            kind, content = r.verify(self.key, envelope, action, self.case, self.new_id, address)
            target[address] = r.Atom(kind, content)
            output = dict(address=address, kind=kind, value=content, receipt=envelope)
        elif action == "finish":
            output = self.finish(request.get("answers"))
        else:
            raise ValueError("Unknown evidence action")
        return dict(output, spent_ticks=self.spent / 4, remaining_ticks=(self.budget - self.spent) / 4)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", default="2")
    parser.add_argument("--limit", type=int, default=5, choices=range(1, 21))
    parser.add_argument("--budget", type=int, default=60)
    parser.add_argument("--price", type=int, default=4, choices=(1, 4, 16))
    args = parser.parse_args()
    if args.budget < 0:
        parser.error("Evidence budget must be nonnegative")
    registry = experiment.assets.verify()
    protocol = json.loads(experiment.assets.PROTOCOL.read_text())
    if args.case not in registry["cases"] or args.case in registry["unavailable"]:
        parser.error("Unknown or unavailable FINCH case")
    s = Interaction(args.case, registry["cases"][args.case]["workbooks"], protocol,
                    args.limit, args.budget, args.price)
    print(json.dumps(s.start(), ensure_ascii=False), flush=True)
    for line in sys.stdin:
        try:
            result = s.step(json.loads(line))
        except (TypeError, ValueError) as exc:
            result = dict(error=str(exc), spent_ticks=s.spent / 4, remaining_ticks=(s.budget - s.spent) / 4)
        print(json.dumps(result, ensure_ascii=False), flush=True)
        if s.done:
            break
