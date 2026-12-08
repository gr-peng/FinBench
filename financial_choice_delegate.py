"""Certified selection from pre-authorized actions and composable evidence summaries."""

from dataclasses import dataclass
from functools import lru_cache

from financial_choice_demand import Decision, Search
from financial_choice_proof import UNKNOWN, interval_permission

TICKET = "tool-action-set/v1"


def canonical_choices(allowed, preferred):
    if not allowed or preferred not in allowed or len(set(allowed)) != len(allowed):
        raise ValueError("Expected a distinct authorized action set with a preferred member")
    return (preferred, *sorted(action for action in allowed if action != preferred))


@lru_cache(maxsize=128)
def undominated_authority(quote, permitted, *, budget=4096):
    """Contract a pre-approved scope only when a quote action is proved impossible."""
    opaque = [UNKNOWN] * len(quote.required)
    return tuple(action for action in permitted if Search(quote, action, budget=budget).decide(opaque).permitted
                 is not False)


def verdict_from_bounds(action, best, worst):
    rivals = tuple(label for label in best if label != action)
    if worst[action] <= min(best[label] for label in rivals):
        return True
    if best[action] > min(worst[label] for label in rivals):
        return False
    return None


@dataclass(frozen=True)
class Selection:
    permitted: bool | None
    selected: str | None
    pivot: str
    proof: Decision


class ChoiceProofs:
    """Maintain one global-price comparison per authorized candidate."""

    def __init__(self, quote, actions, budget):
        self.quote = quote
        self.actions = tuple(actions)
        self.budget = budget
        self.proofs = {action: Search(quote, action, budget=budget) for action in actions} if budget else {}

    @property
    def visits(self):
        return sum(solver.visited for solver in self.proofs.values())

    @property
    def work(self):
        return {"visits": self.visits, "reused": sum(s.reused for s in self.proofs.values()),
                "exhaustions": sum(s.exhaustions for s in self.proofs.values())}

    def choose(self, observation, summaries=None, *, allowance=64):
        pending = None
        for action in self.actions:
            if summaries is None:
                result = interval_permission(self.quote, action, observation)
            else:
                result = summaries.permission(action, observation)
            proof = Decision(result)
            if result is None and action in self.proofs and self.visits < self.budget:
                solver = self.proofs[action]
                available = self.budget - self.visits
                proof = solver.decide(observation, allowance=min(available, allowance))
                result = proof.permitted
            if result is True:
                return Selection(True, action, action, proof)
            if result is None and pending is None:
                pending = Selection(None, None, action, proof)
        return pending or Selection(False, None, self.actions[0], Decision(False))


def certify_opaque(quote, actions, observation, budget):
    """Prove all actions can lose and at least one can be optimal on this scope."""
    acceptable = False
    remaining = budget
    for action in actions:
        interval = interval_permission(quote, action, observation)
        if interval is False:
            continue
        if interval is True or remaining == 0:
            return False, budget - remaining
        solver = Search(quote, action, budget=remaining)
        proof = solver.decide(observation)
        remaining -= solver.visited
        if proof.permitted is False:
            continue
        if proof.adverse is None:
            return False, budget - remaining
        acceptable |= proof.acceptable is not None
    return acceptable, budget - remaining


class TierSummaries:
    """Combine disjoint per-tier scores and veto failures without retaining source values."""

    def __init__(self, quote):
        self.quote = quote
        self.covered = set()
        self.tiers = tuple(tier for choice in quote.choices for tier in choice.tiers)
        self.scores = [0] * len(self.tiers)
        self.failed = [False] * len(self.tiers)

    def add(self, private):
        if not private or self.covered.intersection(private) or any(bit not in (0, 1) for bit in private.values()):
            raise ValueError("Summary groups must contain fresh disjoint binary observations")
        labelled = []
        for i, tier in enumerate(self.tiers):
            points = sum(tier.weights[j] * bit for j, bit in private.items())
            failure = any(not bit and self.quote.required[j] in tier.mandatory for j, bit in private.items())
            self.scores[i] += points
            self.failed[i] |= failure
            labelled.append((points, failure))
        self.covered.update(private)
        return labelled

    def accept(self, origins, totals):
        if not origins or len(origins) != len(set(origins)) or set(origins) - set(self.quote.required):
            raise ValueError("Invalid source group in a summary receipt")
        index = {role: i for i, role in enumerate(self.quote.required)}
        incoming = {index[role] for role in origins}
        if self.covered & incoming or len(totals) != len(self.tiers):
            raise ValueError("Repeated source or incorrect tier layout in a summary receipt")
        for i, (tier, (score, failed)) in enumerate(zip(self.tiers, totals, strict=True)):
            maximum = sum(tier.weights[j] for j in incoming)
            if (type(score) is not int or not 0 <= score <= maximum or type(failed) is not bool
                    or (failed and not set(origins).intersection(tier.mandatory))):
                raise ValueError("Invalid score or veto claim in a summary receipt")
        for i, (score, failed) in enumerate(totals):
            self.scores[i] += score
            self.failed[i] |= failed
        self.covered.update(incoming)

    def permission(self, action, observation):
        raw = {i: bit for i, bit in enumerate(observation) if bit != UNKNOWN}
        if raw.keys() & self.covered:
            raise ValueError("An origin cannot contribute twice to the same proof")
        unread = set(range(len(observation))) - raw.keys() - self.covered
        live = {self.quote.required[i] for i in unread}
        rejected = {self.quote.required[i] for i, bit in raw.items() if not bit}
        best = {"skip": self.quote.skip}
        worst = best.copy()
        i = 0
        for choice in self.quote.choices:
            best[choice.name] = worst[choice.name] = self.quote.skip + choice.fee
            for tier in choice.tiers:
                veto_failed = self.failed[i] or bool(rejected.intersection(tier.mandatory))
                lower = self.scores[i] + sum(tier.weights[j] * bit for j, bit in raw.items())
                upper = lower + sum(tier.weights[j] for j in unread)
                if not veto_failed and upper >= tier.floor:
                    best[choice.name] = min(best[choice.name], tier.price)
                if not veto_failed and lower >= tier.floor and not live.intersection(tier.mandatory):
                    worst[choice.name] = min(worst[choice.name], tier.price)
                i += 1
        return verdict_from_bounds(action, best, worst)
