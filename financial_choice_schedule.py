"""Supplemental evidence planning that leaves the paid baseline's inputs intact."""

from financial_choice_delegate import ChoiceProofs
from financial_choice_lookahead import CertificateLookahead
from financial_choice_proof import UNKNOWN

SCHEDULES = ("isolate_front", "isolate_late", "isolate_cover")


class ProtectedSchedule:
    """Keep added protected observations separate from the baseline purchase state."""

    def __init__(self, quote, choices, rates, order, strategy, budget):
        if strategy not in (*SCHEDULES, "isolate_branch"):
            raise ValueError("Unknown supplemental read schedule")
        self.strategy = strategy
        self.rates = rates
        self.order = order
        self.index = {role: i for i, role in enumerate(quote.required)}
        self.proof = ChoiceProofs(quote, choices, budget)
        self.lookahead = (CertificateLookahead(quote, choices, rates, self.index) if strategy == "isolate_branch" else None)
        self.observations = {}
        self.trials = 0
        self.incomplete_coverage = 0
        self.budget_blocks = 0
        self.branch_reads = self.branch_stops = 0

    @property
    def fee(self):
        return sum(self.rates[role] for role in self.observations)

    def incorporate(self, state):
        merged = list(state)
        for role, value in self.observations.items():
            i = self.index[role]
            if merged[i] not in (UNKNOWN, value):
                raise ValueError("Inconsistent observations within the effect transaction")
            merged[i] = value
        return merged

    def probe(self, state, read, *, allowance=None):
        """Optional proof on the same snapshot; always leave caller's observations untouched."""
        self.trials += 1
        merged = self.incorporate(state)
        remaining = [role for role in self.order if merged[self.index[role]] == UNKNOWN]
        if self.strategy == "isolate_cover" and merged.count(UNKNOWN) > len(remaining):
            self.incomplete_coverage += 1
            return None
        candidate = self.proof.choose(merged)
        while remaining and candidate.permitted is None:
            affordable = remaining if allowance is None else [role for role in remaining if self.rates[role] <= allowance]
            if not affordable:
                self.budget_blocks += 1
                break
            role = affordable[0]
            pair = candidate.proof
            if pair.adverse is not None and pair.acceptable is not None:
                difference = pair.adverse ^ pair.acceptable
                useful = [entry for entry in affordable if difference & (1 << self.index[entry])]
                if useful:
                    role = min(useful, key=self.rates.__getitem__)
            if self.lookahead is not None:
                first = (role, *(entry for entry in affordable if entry != role))
                planned = self.lookahead.next_read(merged, first, allowance if allowance is not None else sum(
                    self.rates[entry] for entry in affordable
                ))
                if planned is not None:
                    self.branch_reads += 1
                    role = planned
                elif merged.count(UNKNOWN) > len(remaining):
                    self.branch_stops += 1
                    break
            remaining.remove(role)
            value = read(role)
            if value is None:
                raise ValueError("Budget ledger rejected an affordable supplemental read")
            value = int(value)
            self.observations[role] = value
            merged[self.index[role]] = value
            if allowance is not None:
                allowance -= self.rates[role]
            candidate = self.proof.choose(merged)
        return candidate.selected if candidate.permitted else None

    @property
    def work(self):
        result = {"separate_reads": len(self.observations), "separate_fee": self.fee, "supplement_probes": self.trials,
                  "supplement_holes": self.incomplete_coverage, "supplement_visits": self.proof.visits}
        if self.lookahead is not None:
            result.update(branch_evaluations=self.lookahead.evaluations, branch_reads=self.branch_reads,
                          branch_stops=self.branch_stops)
        return result
