"""Share paid observations while certifying the funded fallback to a reference planner."""

from dataclasses import dataclass
from fractions import Fraction
from functools import cache

from financial_choice_exact_policy import ExactReads
from financial_choice_possible_plan import PossibleCertificate
from financial_choice_proof import UNKNOWN
from finch_symbolic_exposure import DiagramCapacity


@dataclass(frozen=True)
class CoverageMenu:
    reference: dict
    live: dict
    status: str

    @classmethod
    def compare(cls, reference, live):
        if reference.keys() - live.keys():
            return cls(live, live, "revoked")
        if any(live[role] > fee for role, fee in reference.items()):
            return cls(live, live, "price_increase")
        return cls(reference, live, "unchanged" if reference == live else "compatible")


def continuation_charge(planner, before, room, shared, live, *, max_steps=48):
    """Upper-bound the physical cost of running the unmodified reference tree."""
    names = planner.certificate.quote.required
    evaluations = 0

    def conservative(state, balance):
        return min(balance, sum(live[names[i]] for i in planner.rates
                                if state[i] == UNKNOWN and names[i] not in shared))

    @cache
    def walk(state, balance):
        nonlocal evaluations
        evaluations += 1
        ceiling = conservative(state, balance)
        if evaluations > max_steps:
            return ceiling
        plan = planner.cheapest(state)
        if plan is None or plan[0] > balance or not plan[1]:
            return 0
        i = plan[1][0]
        role = names[i]
        if role in shared:
            successor = (*state[:i], shared[role], *state[i + 1:])
            cost = walk(successor, balance - planner.rates[i])
        else:
            cost = live[role] + max(walk((*state[:i], bit, *state[i + 1:]), balance - planner.rates[i])
                                    for bit in (0, 1))
        return min(ceiling, cost)

    try:
        return walk(tuple(before), room)
    except DiagramCapacity:
        return conservative(before, room)


def verified_probes(quote, actions, menu, observed, reference_room, cash, buy, *, max_nodes, limit=4, first=None):
    """Prepay up to four active reads, retaining enough cash in either outcome."""
    planner = PossibleCertificate(quote, actions, menu.live, fixed=observed, max_nodes=max_nodes)
    try:
        forecast = PossibleCertificate(quote, actions, menu.reference, fixed=observed, max_nodes=max_nodes)
    except DiagramCapacity:
        forecast = None
    names = quote.required
    before = tuple(observed)
    shared, proofs = {}, []
    try:
        for _ in range(limit):
            plan = planner.cheapest(observed)
            if plan is None or plan[0] > cash():
                break
            if not plan[1]:
                return plan[2], shared, proofs
            retained = False
            candidates = plan[1][:3]
            if not shared and first in menu.live:
                i = names.index(first)
                if observed[i] == UNKNOWN:
                    candidates = tuple(dict.fromkeys((i, *candidates)))
            for i in candidates:
                role = names[i]
                fee = menu.live[role]
                remaining = cash() - fee
                if remaining < 0:
                    continue
                bounds = []
                for bit in (0, 1):
                    trial = (*observed[:i], bit, *observed[i + 1:])
                    completed = planner.cheapest(trial)
                    if completed is not None and not completed[1]:
                        bounds.append(0)
                    else:
                        known = shared | {role: bit}
                        reserve = (continuation_charge(forecast, before, reference_room, known, menu.live)
                                   if forecast is not None else reference_room)
                        bounds.append(reserve)
                if max(bounds) <= remaining:
                    actual = buy(role)
                    proofs.append((role, fee, cash() + fee, tuple(bounds)))
                    shared[role] = observed[i] = actual
                    retained = True
                    if bounds[actual] == 0:
                        action = next((action for action in actions if planner.certificate.permission(action, observed)), None)
                        if action is not None:
                            return action, shared, proofs
                    break
            if not retained:
                break
    except DiagramCapacity:
        pass
    return None, shared, proofs



def capacity_seed(quote, observed, rates, cash):
    """Choose an affordable role that can simplify still-viable price tiers."""
    scores = [0] * len(observed)
    for option in quote.choices:
        for tier in option.tiers:
            mandatory = set(tier.mandatory)
            if any(role in mandatory and bit == 0 for role, bit in zip(quote.required, observed, strict=True)):
                continue
            residual = tier.floor - sum(w for w, bit in zip(tier.weights, observed, strict=True) if bit == 1)
            possible = sum(w for w, bit in zip(tier.weights, observed, strict=True) if bit == UNKNOWN)
            if residual > possible:
                continue
            for i, bit in enumerate(observed):
                if bit == UNKNOWN:
                    weight = min(max(0, residual), tier.weights[i])
                    scores[i] += weight + (tier.floor if quote.required[i] in mandatory else 0)
    ranked = [(Fraction(scores[i], rates[role]), -rates[role], -i, role)
              for i, role in enumerate(quote.required) if scores[i] and role in rates and rates[role] <= cash]
    return max(ranked)[-1] if ranked else None



def exact_menu_policy(quote, actions, menu, observed, reference_room, cash, buy, *, max_nodes):
    """Protect the reference's success set, using only observable choices at execution."""
    policy = ExactReads(quote, actions, menu.live, observed, tuple(sorted(menu.live)))
    required = 0
    for i, world in enumerate(policy.worlds):
        try:
            original = PossibleCertificate(quote, actions, menu.reference, max_nodes=max_nodes, fixed=observed)
            action, _, _ = original.replay(observed, lambda role: world[policy.positions[role]], reference_room)
        except DiagramCapacity:
            continue
        if action is not None:
            required |= 1 << i
    selected, _ = policy.execute(cash, lambda i: buy(quote.required[i]), required=required)
    return selected, len(policy.worlds), required.bit_count()
