"""An observation/action interface for verified financial shadow execution."""

from dataclasses import replace
from hashlib import sha256
from secrets import token_hex

import vintage_queue_byproduct_evidence as bp


class InvalidAction(ValueError):
    """The requested capability is absent from the current observation."""


class Session:
    """Advance one validated action at a time. Ground truth stays in the evaluator."""

    def __init__(self, planner, compiler, state, exact, buy, source, cap, ticks, clock, claim_fee,
                 session_key=None):
        self.planner, self.compiler, self.state = planner, compiler, state
        self._exact, self._buy, self._source = exact, buy, source
        self.cap, self.ticks, self.clock, self.claim_fee = cap, ticks, clock, claim_fee
        self._session_key = session_key if session_key is not None else token_hex(16)
        self._proofs, self._mask, self._offers = {}, 0, []
        self._revision, self.turn, self.invalid = 0, 0, 0
        self._events, self._available = [], {}
        self._bound = planner.bounds_for(state)
        self._result = None

    @property
    def done(self):
        return self._result is not None

    def _option(self, kind, key, payload=None, **fields):
        nonce = f"{self._session_key}/{self._revision}/{kind}/{key}"
        identifier = sha256(nonce.encode()).hexdigest()[:20]
        self._available[identifier] = kind, payload
        return dict(id=identifier, kind=kind, **fields)

    def _plan(self, task, *, mask=None, price=0):
        return bp.plan_for(self.compiler, task, self.state, self._mask if mask is None else mask,
                           self.cap - self.state.paid - price, self.ticks, self.clock)

    def _claim_options(self, tasks, remaining):
        fee = self.claim_fee
        if fee > remaining or not tasks:
            return
        focus = min(tasks, key=lambda t: bp.task_key(t, self.state))
        old = self._plan(focus)
        baseline = old.mean if old is not None else focus[0].cost * self.clock
        for offer in self._offers:
            if offer.ready > self.turn:
                continue
            mask = self._mask | bp.bits(self.compiler, offer.job, offer.fields)
            new = self._plan(focus, mask=mask, price=fee / self.clock)
            continuation = new.mean if new is not None else None
            yield self._option("claim", offer.serial, offer, fee=fee, turn_issued=offer.serial,
                               job=offer.job, fields=list(offer.fields), new_proof=mask != self._mask,
                               focus_cost=round(baseline, 6), mean_after=round(continuation, 6)
                               if continuation is not None else None,
                               worst_after=new.worst if new is not None else None)

    def observe(self):
        self._available.clear()
        remaining = round((self.cap - self.state.paid) * self.clock)
        lo, hi = self._bound if self._bound is not None else (None, None)
        public = dict(version=1, revision=self._revision, turn=self.turn, remaining=remaining,
                      spent=round(self.state.paid * self.clock), bounds=[lo, hi], tick_value=1 / self.clock,
                      pending=[dict(job=offer.job, ready_in=offer.ready - self.turn, fields=list(offer.fields))
                               for offer in self._offers if offer.ready > self.turn], done=self.done, actions=[])
        if self.done:
            public["outcome"] = self._result
            return public
        actions = public["actions"]
        actions.append(self._option("keep", 0))
        if lo > self.state.paid + bp.joint.EPS:
            actions.append(self._option("commit", 0))
            return public
        if hi <= self.state.paid + bp.joint.EPS:
            return public
        for i, move in enumerate(self.planner.quotes(self.state)):
            fee = round(move.cost * self.clock)
            if fee <= remaining:
                actions.append(self._option("quote", i, move, fee=fee, delay=list(move.quote.delay)))
        tasks = sorted(self.planner.tasks(self.state), key=lambda t: bp.task_key(t, self.state))
        for task in tasks:
            move, (job, policy), _ = task
            key = f"{move.arm}/{job}"
            fields = dict(arm=move.arm, job=job, policy=policy)
            plan = self._plan(task)
            if plan is not None:
                actions.append(self._option("reconstruct", key, task, worst=plan.worst,
                                            expected=round(plan.mean, 6), **fields))
            if move.cost <= self.cap - self.state.paid + bp.joint.EPS:
                actions.append(self._option("full" if move.cost else "deduce", key, task,
                                            fee=round(move.cost * self.clock), **fields))
        actions.extend(self._claim_options(tasks, remaining))
        return public

    def step(self, identifier):
        """Reject stale, forged, and over-budget actions before acquiring evidence."""
        self.observe()
        if type(identifier) is not str or identifier not in self._available:
            self.invalid += 1
            raise InvalidAction("Action is unavailable in this revision")
        kind, target = self._available[identifier]
        visible_start = len(self._events)
        self._revision += 1
        if kind in ("commit", "keep"):
            self._result = kind
        elif kind == "quote":
            amount = self._buy(target.quote)
            self.state = self.planner.priced(self.state, target, amount)
            self._events.append(dict(kind="binding_quote", charge=target.cost, amount=amount))
        elif kind == "claim":
            self._take(target)
        elif kind == "reconstruct":
            self._rebuild(target)
        else:
            self._advance(target, kind)
        if not self.done:
            self._bound = bp.joint.paired.intersection(self._bound, self.planner.bounds_for(self.state))
        if self.state.paid > self.cap + bp.joint.EPS:
            raise RuntimeError("Admitted action exceeded the budget")
        return dict(receipt=[dict(row) for row in self._events[visible_start:]], observation=self.observe())

    def _take(self, offer):
        charge = self.claim_fee / self.clock
        self.state = replace(self.state, paid=self.state.paid + charge)
        row = dict(kind="byproduct", charge=charge, job=offer.job, fields=offer.fields, issued=offer.serial,
                   turn=self.turn)
        self._events.append(row)
        try:
            acquired = bp.admit(self.compiler, self._proofs, offer, self._source.redeem(offer, self.turn),
                                self._source.scope, self.turn)
        except bp.recon.ScopeMismatch as error:
            row["rejected"] = str(error)
            self._bound, self._result = None, "rejected"
            return
        row["added"] = (acquired & ~self._mask).bit_count()
        self._mask |= acquired
        self._offers.remove(offer)

    def _rebuild(self, task):
        self.turn += 1
        limit = min(self.ticks - 1, round((self.cap - self.state.paid) * self.clock))
        state, rows, self._mask, rejected = bp.anchor.advance(self.planner, self.compiler, self.state, task,
                                                             limit, self.clock, self._source.tools, self._proofs,
                                                             self._mask, ())
        self._events.extend(rows)
        self.state = replace(state, paid=state.paid + sum(r["charge"] for r in rows))
        if rejected:
            self._bound, self._result = None, "rejected"

    def _advance(self, task, kind):
        move, (job, policy), options = task
        self.turn += 1
        if kind == "full":
            signature, offer = self._source.execute(self.planner.pair, task, self._exact, self.turn)
            if offer is not None:
                self._offers.append(offer)
                self._events.append(dict(kind="offer", charge=0., job=offer.job, ready=offer.ready, fields=offer.fields))
        else:
            signature = next(iter(options))
        self.state = self.planner.shadow(self.state, task, signature)
        self._events.append(dict(kind=kind, arm=move.arm, job=job, policy=policy, charge=move.cost,
                                 settled=signature.bill, export=signature.receipts, likelihood=signature.likelihood))

    def result(self):
        if not self.done:
            raise ValueError("The episode has not terminated")
        return dict(accept=self._result == "commit", paid=self.state.paid, steps=self._events, bound=self._bound)


def scripted(observation, variant, assumed_fee=1):
    """Reference controllers use the same serialized observations as external agents."""
    actions = observation["actions"]
    by_kind = {kind: [a for a in actions if a["kind"] == kind] for kind in
               ("keep", "commit", "quote", "deduce", "reconstruct", "full", "claim")}
    if by_kind["commit"]:
        return by_kind["commit"][0]["id"]
    # The reference routes purchase at most one binding quote up front.
    if by_kind["quote"] and not observation["turn"] and not observation["spent"]:
        return by_kind["quote"][0]["id"]
    if variant == "always" and by_kind["claim"]:
        return by_kind["claim"][0]["id"]
    if variant in ("adaptive", "frozen"):
        eligible = [action for action in by_kind["claim"] if action["new_proof"] and action["mean_after"] is not None]
        ranked = [(a["focus_cost"] - a["mean_after"] - (a["fee"] if variant == "adaptive" else assumed_fee),
                   a["turn_issued"], a["id"]) for a in eligible]
        if ranked and max(ranked)[0] > bp.joint.EPS:
            return max(ranked)[2]
    for action in actions:
        if action["kind"] in ("deduce", "reconstruct", "full"):
            return action["id"]
    return by_kind["keep"][0]["id"]
