"""Evaluate timed evidence procurement on authenticated archived FINCH invoices."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import product

import finch_financial_loss_experiment as study
from financial_choice_release_factorial_bench import billing, commitment, encode, save_or_check

engine = study.engine
OUT = study.REPORT.with_name("finch_financial_loss_verification_timing.json")
SIGNED = OUT.with_name("finch_financial_loss_verification_timing_signed.json")
WIDTH = 8
SLOTS = (0, 1, 2, 3)
MARKETS = {"continuous": ((SLOTS, 1),), "common-opening": (((0, 1, 3), 1), ((0, 2, 3), 1))}
NOTICES = {"within-window": ((0, 1), (1, 1), (2, 2), (3, 1)),
           "delayed": ((2, 1), (4, 2), (5, 1))}
RANK = {"wait": "no-purchase", "first": "first-open", "adaptive": "adaptive"}


class TimingSolver:
    """A public history tree over backend profile, desk availability, and notice date."""

    def __init__(self, signatures, offers, prices, market, timing, feedback):
        self.profiles = tuple(sorted(signatures))
        self.signatures = signatures
        self.quotes = tuple(engine.QuotedDecision(offer, signatures) for offer in offers)
        self.prices, self.feedback = prices, feedback
        self.worlds = tuple((profile, rounds, at, w * mass)
                            for profile, (rounds, w), (at, mass) in product(self.profiles, market, timing))
        self.queries = (("decision", None), ("full", None),
                        *(("point", key) for key in signatures[self.profiles[0]]))
        self.public_cap = max(sum(quote.losses[p][0] for quote in self.quotes) for p in self.profiles)
        self.initial = tuple(range(len(self.worlds))), (0,) * len(self.profiles)
        self.value = lru_cache(maxsize=80_000)(self.value)
        self.choice = lru_cache(maxsize=80_000)(self.choice)

    def groups(self, world_ids, observation):
        groups = defaultdict(list)
        for i in world_ids:
            groups[observation(self.worlds[i])].append(i)
        return tuple(tuple(group) for group in groups.values())

    def public_groups(self, step, world_ids):
        return self.groups(world_ids, lambda w: (step in w[1], w[0] if w[2] == step else None))

    def mass(self, group):
        return sum(self.worlds[i][3] for i in group)

    def book(self, step, group, loss, action):
        live = {self.worlds[i][0] for i in group}
        addition = self.quotes[step].losses
        return tuple(value + addition[p][action] if p in live else value for p, value in zip(self.profiles, loss, strict=True))

    def value(self, step, group, loss, bought, restriction):
        if step == len(self.quotes):
            return 0
        return sum(self.choice(step, public, loss, bought, restriction)[0] for public in self.public_groups(step, group))

    def choice(self, step, group, loss, bought, restriction):
        quote = self.quotes[step]
        best = float("inf"), None
        for i, action in enumerate(engine.ACTIONS):
            updated = self.book(step, group, loss, i)
            if max(updated) > self.public_cap:
                continue
            payment = sum(self.worlds[j][3] * quote.costs[self.worlds[j][0]][i] for j in group)
            branches = self.groups(group, lambda w: quote.costs[w[0]][i]) if self.feedback else (group,)
            total = payment + sum(self.value(step + 1, branch, updated, bought, restriction) for branch in branches)
            if total < best[0]:
                best = total, action

        actual_slots = self.worlds[group[0]][1]
        allowed = restriction == "adaptive" or restriction == step or (restriction == "first-open" and step == actual_slots[0])
        if not bought and step in actual_slots and allowed:
            for query in self.queries:
                children = self.groups(group, lambda w: quote.observe(w[0], query))
                if len(children) < 2:
                    continue
                total = self.mass(group) * self.prices.charge(query) + sum(
                    self.choice(step, child, loss, True, restriction)[0] for child in children)
                if total < best[0]:
                    best = total, query
        return best

    def bounds(self):
        worlds, loss = self.initial
        values = {label: self.value(0, worlds, loss, False, rule) for label, rule in RANK.items()}
        fixed = {str(step): self.value(0, worlds, loss, False, step) for step in SLOTS}
        values["fixed"] = min(fixed.values())
        if not values["adaptive"] <= min(values["first"], values["fixed"]) <= max(fixed.values()) <= values["wait"]:
            raise ValueError("The timing or no-purchase controls escaped the adaptive bound")
        if values["first"] > values["wait"]:
            raise ValueError("The first-opening policy cannot cost more than forbidding purchases")
        return {**values, "fixed_rounds": fixed, "mass": self.mass(worlds), "cap": self.public_cap}

    def replay(self, world_index, restriction):
        """Submit the public policy's decisions to the existing FINCH signed invoice ledger."""
        name, rounds, release, _ = self.worlds[world_index]
        offers = tuple(quote.offer for quote in self.quotes)
        provider = engine.Provider("finch-timing-v1", self.signatures, offers, (name,) * len(offers),
                                   self.prices, key=study.FIXTURE_KEY)
        book = engine.Ledger(provider, provider.open(), engine.Policy("loss", self.public_cap, feedback=self.feedback))
        worlds, loss = self.initial
        bought, payments, events = False, 0, []
        for step, quote in enumerate(self.quotes):
            provider.start(step)
            book.start(step)
            opened = step in rounds
            public_name = None
            if step == release:
                body = ("financial-loss-profile-notice", provider.workflow, step, provider.offer_hash, name)
                public_name, = engine.r.verify(provider.key, (body, engine.r.sign(provider.key, body)), *body[:4])
            worlds = tuple(i for i in worlds if (step in self.worlds[i][1], self.worlds[i][0] if self.worlds[i][2] == step else None)
                           == (opened, public_name))
            if world_index not in worlds:
                raise ValueError("The signed public observation excluded its actual profile")
            book.worlds = tuple(sorted({self.worlds[i][0] for i in worlds}))
            _, action = self.choice(step, worlds, loss, bought, restriction)
            event = {"view": step, "open": opened, "notice": public_name}
            if isinstance(action, tuple):
                if not opened or bought:
                    raise ValueError("The signed provider cannot sell this receipt")
                answer = book.read(provider.request(action), action)
                bought = True
                worlds = tuple(i for i in worlds if quote.observe(self.worlds[i][0], action) == answer)
                event["receipt"] = {"query": action, "answer": answer, "cost": self.prices.charge(action)}
                _, action = self.choice(step, worlds, loss, bought, restriction)
            book.authorize(action)
            actual_cost = book.read(provider.settle(action), ("settle", action))
            loss = self.book(step, worlds, loss, engine.ACTIONS.index(action))
            if self.feedback:
                worlds = tuple(i for i in worlds if quote.observe(self.worlds[i][0], ("settle", action)) == actual_cost)
            event.update(action=action, charged=actual_cost)
            payments += actual_cost
            events.append(event)
        return {"net_cost": payments + book.metrics["evidence_ticks"], "paid": book.metrics["evidence_ticks"],
                "charges": payments, "profile_regret": loss[self.profiles.index(name)], "events": events}


def tasks():
    protocol, signatures, archives, _ = study.inputs()
    for archive in sorted(archives):
        for layout in ("mixed", "metadata"):
            invoices = study.offers(archives[archive], protocol["layouts"][layout], protocol["invoice_ticks_per_unit"])
            for offset in range(0, len(invoices) - WIDTH + 1, WIDTH):
                for price in ("cheap_action_quote", "expensive_action_quote"):
                    yield (archive, layout, offset, price), signatures, invoices[offset:offset + WIDTH], engine.Prices(**protocol["prices"][price])


def solve_batch(job):
    key, signatures, invoices, price = job
    rows = []
    for (market, paths), (notice, dates), feedback in product(MARKETS.items(), NOTICES.items(), (False, True)):
        solver = TimingSolver(signatures, invoices, price, paths, dates, feedback)
        rows.append({"key": key, "market": market, "notice": notice, "feedback": feedback, **solver.bounds()})
    return rows


def evaluate(workers):
    batches = list(tasks())
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = [row for result in pool.map(solve_batch, batches) for row in result]
    totals = defaultdict(Counter)
    for row in rows:
        timing = row["fixed"] - row["adaptive"]
        additional = min(row["fixed"], row["first"]) - row["adaptive"]
        for key in ("all", row["key"][0]):
            group = row["market"], row["notice"], f"feedback-{int(row['feedback'])}", key
            totals["/".join(group)].update(batches=1, mass=row["mass"], purchase=row["wait"] - row["adaptive"],
                                           timing=timing, timing_cases=int(timing > 0),
                                           beyond_both=additional, beyond_both_cases=int(additional > 0))
    seal = commitment([(key, tuple(offer.body for offer in offers), prices.body, signatures)
                       for key, signatures, offers, prices in batches])
    return {"source": seal, "markets": MARKETS, "notices": NOTICES, "width": WIDTH, "summary": totals, "rows": rows}


def verify_signed_bounds(solver, values):
    best_fixed = min(values["fixed_rounds"], key=values["fixed_rounds"].__getitem__)
    modes = {**RANK, "fixed": int(best_fixed)}
    scores, witness, paid_rounds = {}, None, Counter()
    for label, restriction in modes.items():
        cases = [solver.replay(idx, restriction) for idx in range(len(solver.worlds))]
        scores[label] = sum(world[3] * case["net_cost"] for world, case in zip(solver.worlds, cases, strict=True))
        if scores[label] != values[label]:
            raise ValueError("Signed FINCH settlement disagrees with the exact public policy")
        if label == "adaptive":
            witness = next((row for row in cases if row["paid"]), cases[0])
            for world, case in zip(solver.worlds, cases, strict=True):
                for event in case["events"]:
                    if "receipt" in event:
                        paid_rounds[event["view"]] += world[3]
    return {"worlds": len(solver.worlds), "signed_costs": scores, "example": witness, "adaptive_purchase_rounds": paid_rounds}


def feedback_witness(feedback):
    signatures = {"".join(map(str, bits)): {key: engine.OK if bit else "absent"
                                            for key, bit in zip("abc", bits, strict=True)}
                  for bits in product((0, 1), repeat=3)}
    terms = (("ac", 2, 1), ("ab", 9, 10), ("b", 1, 3), ("ac", 7, 11), ("c", 9, 6), ("b", 6, 1))
    offers = [engine.Offer(str(i), tuple(required), 10, paid, fee) for i, (required, paid, fee) in enumerate(terms)]
    return TimingSolver(signatures, offers, engine.Prices(3, 4, 1), MARKETS["continuous"], NOTICES["delayed"], feedback)


def signed(report):
    selected = max(report["rows"], key=lambda row: (min(row["fixed"], row["first"]) - row["adaptive"],
                                                    row["wait"] - row["adaptive"], row["key"]))
    _, signatures, offers, prices = next(job for job in tasks() if job[0] == tuple(selected["key"]))
    solver = TimingSolver(signatures, offers, prices, MARKETS[selected["market"]], NOTICES[selected["notice"]],
                          selected["feedback"])
    bounds = solver.bounds()
    if commitment(bounds) != commitment({k: selected[k] for k in bounds}):
        raise ValueError("The signed witness does not reproduce the frozen oracle")
    example = {}
    for feedback in (False, True):
        controlled = feedback_witness(feedback)
        checks = controlled.bounds()
        example[str(feedback).lower()] = {**checks, **verify_signed_bounds(controlled, checks)}
    return {"report": commitment(report), "case": selected, **verify_signed_bounds(solver, bounds),
            "synthetic_feedback_control": example}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--signed", action="store_true")
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Use at least one worker")
    result = signed(billing.load(OUT)) if args.signed else evaluate(args.workers)
    save_or_check(SIGNED if args.signed else OUT, result, args.record)
    print(encode(result if args.signed else {key: value for key, value in result["summary"].items() if key.endswith("/all")}))
