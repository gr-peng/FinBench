"""Serve the financial-loss benchmark in an authenticated JSONL decision loop."""

import argparse
from collections import Counter
import json
from secrets import token_hex
import sys

import finch_financial_loss_experiment as study


engine = study.engine


class Session:
    def __init__(self, archive, layout, schedule, price, cap, width, *, assist=False, guarded=True):
        spec, signature, rows, _ = study.inputs()
        if (archive not in rows or layout not in spec["layouts"] or schedule not in spec["schedules"]
                or price not in spec["prices"] or cap not in spec["limits"] or not 1 <= width <= len(rows[archive])):
            raise ValueError("Choose a registered quote schedule and a positive prefix width")
        terms = study.offers(rows[archive], spec["layouts"][layout], spec["invoice_ticks_per_unit"])
        events = [(percent * len(terms) // 100, profile) for percent, profile in spec["schedules"][schedule]]
        actual = study.finch.expand(events, len(terms))[:width]
        self.provider = engine.Provider(token_hex(16), signature, terms[:width], actual, engine.Prices(**spec["prices"][price]))
        policy = engine.Policy("loss" if guarded else "sticky", cap, decision_quote=True, feedback=True)
        self.ledger = engine.Ledger(self.provider, self.provider.open(), policy)
        self.width, self.assist, self.guarded = width, assist, guarded
        self.index, self.spell_regret, self.previous = 0, 0, None
        self.score = Counter(paid_ticks=0, regret_ticks=0, wrong=0, worst_spell_regret=0,
                             unauthorized=0, completed=0)
        self.start()

    @property
    def done(self):
        return self.index == self.width

    def start(self):
        self.provider.start(self.index)
        self.ledger.start(self.index)
        self.used = set()

    def observation(self):
        book = self.ledger
        if self.done:
            evidence = book.metrics["evidence_ticks"]
            score = dict(self.score, evidence_ticks=evidence, avoidable_ticks=evidence + self.score["regret_ticks"])
            return dict(done=True, score=score)
        offer = book.decision.offer
        data = dict(done=False, view=self.index, required=offer.required, skip=offer.skip,
                    claim_if_supported=offer.supported, surcharge_if_unsupported=offer.fee,
                    registry=book.signatures, compatible=book.worlds, nominal=book.nominal, cap=book.policy.limit,
                    exposure={w: book.exposure[w] for w in book.worlds},
                    prices=dict(zip(("point", "full", "decision"), book.prices.body)),
                    spent_evidence=book.metrics["evidence_ticks"], guarded=self.guarded,
                    examined=sorted(self.used), commands=("point", "full", "decision", *engine.ACTIONS))
        if self.assist:
            data["permitted"] = book.admissible(book.worlds)
            data["next_evidence"] = book.next_query()
        return data

    def step(self, message):
        if not isinstance(message, dict) or self.done:
            raise ValueError("Expected a command in a live decision view")
        action = message.get("action")
        if action in ("point", "full", "decision"):
            family = message.get("family") if action == "point" else None
            if action == "point" and (not isinstance(family, str)
                                      or family not in next(iter(self.ledger.signatures.values()))):
                raise ValueError("Choose a registered function")
            query = action, family
            if query in self.used:
                raise ValueError("This diagnostic has already been purchased in the view")
            ticket = self.provider.request(query)
            answer = self.ledger.read(ticket, query)
            self.used.add(query)
            return dict(answer=answer, receipt=ticket, observation=self.observation())
        if action not in engine.ACTIONS:
            raise ValueError("Unknown decision command")
        try:
            self.ledger.authorize(action)
        except ValueError:
            self.score["unauthorized"] += 1
            raise
        ticket = self.provider.settle(action)
        charge = self.ledger.read(ticket, ("settle", action))
        world = self.provider.actual[self.index]
        if self.previous != world:
            self.previous, self.spell_regret = world, 0
        regret = charge - min(self.ledger.decision.costs[world])
        self.spell_regret += regret
        self.score.update(paid_ticks=charge, regret_ticks=regret, wrong=int(regret > 0), completed=1)
        self.score["worst_spell_regret"] = max(self.score["worst_spell_regret"], self.spell_regret)
        self.index += 1
        if not self.done:
            self.start()
        return dict(paid=charge, receipt=ticket, observation=self.observation())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", default="edgar")
    parser.add_argument("--layout", default="mixed")
    parser.add_argument("--schedule", default="interleaved")
    parser.add_argument("--price", default="cheap_action_quote")
    parser.add_argument("--cap", type=int, default=4)
    parser.add_argument("--limit", type=int, default=78)
    parser.add_argument("--assist", action="store_true")
    parser.add_argument("--unguarded", action="store_true")
    args = parser.parse_args()
    session = Session(args.archive, args.layout, args.schedule, args.price, args.cap, args.limit,
                      assist=args.assist, guarded=not args.unguarded)
    print(json.dumps(session.observation()), flush=True)
    for line in sys.stdin:
        try:
            reply = session.step(json.loads(line))
        except (TypeError, ValueError) as error:
            reply = dict(error=str(error), observation=session.observation())
        print(json.dumps(reply), flush=True)
        if session.done:
            break
