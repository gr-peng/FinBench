"""Bounded integer proofs over the clauses of the currently requested quote."""

from dataclasses import dataclass

from financial_choice_proof import SKIP, UNKNOWN

SAT = "sat"
UNSAT = "unsat"
UNDECIDED = "budget"


def indices(bits):
    while bits:
        bit = bits & -bits
        yield bit.bit_length() - 1
        bits ^= bit


@dataclass(frozen=True)
class Gate:
    floor: int
    weights: tuple[int, ...]
    groups: tuple[tuple[int, int], ...]
    mandatory: int

    @classmethod
    def of(cls, roles, tier):
        by_weight = {}
        for i, weight in enumerate(tier.weights):
            if weight:
                by_weight[weight] = by_weight.get(weight, 0) | (1 << i)
        return cls(tier.floor, tier.weights, tuple(sorted(by_weight.items())),
                   sum(1 << i for i, role in enumerate(roles) if role in tier.mandatory))

    def points(self, mask):
        return sum(weight * (mask & roles).bit_count() for weight, roles in self.groups)

    def at_least(self, weight):
        return sum(roles for value, roles in self.groups if value >= weight)


@dataclass(frozen=True)
class Clause:
    positive: Gate | None
    negative: tuple[Gate, ...]


@dataclass(frozen=True)
class Possibility:
    status: str
    witness: int | None = None


@dataclass(frozen=True)
class Decision:
    permitted: bool | None
    adverse: int | None = None
    acceptable: int | None = None


class Search:
    """A query family over one action; prior decisions can be narrowed by new observations."""

    def __init__(self, quote, action, *, budget=4096, limit=0, reuse=True):
        if type(budget) is not int or budget < 1 or type(limit) is not int or limit < 0:
            raise ValueError("Expected a positive search budget and nonnegative loss limit")
        if action not in quote.actions:
            raise ValueError("Action absent from quote")
        self.quote = quote
        self.action = action
        self.total = (1 << len(quote.required)) - 1
        self.budget, self.limit, self.reuse = budget, limit, reuse
        self.cutoff = budget
        self.visited = self.reused = self.exhaustions = 0
        self.prior = {}
        terms = {SKIP: ((quote.skip, None),)}
        for alternative in quote.choices:
            terms[alternative.name] = tuple((tier.price, Gate.of(quote.required, tier))
                                            for tier in alternative.tiers) + ((quote.skip + alternative.fee, None),)
        own = terms[action]
        rivals = tuple(term for name, entries in terms.items() if name != action for term in entries)
        self.adverse = self.clauses(rivals, own, lambda other, selected: selected <= other + limit)
        self.acceptable = self.clauses(own, rivals, lambda selected, other: other < selected - limit)

    @staticmethod
    def clauses(targets, blockers, bound):
        found = []
        for price, positive in targets:
            negative = tuple(dict.fromkeys(tier for cost, tier in blockers if bound(price, cost)))
            if None in negative or positive in negative:
                continue
            clause = Clause(positive, negative)
            if clause not in found:
                found.append(clause)
        # Lower-complexity disjuncts tend to expose counterexamples earlier.
        return tuple(sorted(found, key=lambda c: (len(c.negative), c.positive is not None)))

    def masks(self, state):
        if len(state) != len(self.quote.required) or any(bit not in (0, 1, UNKNOWN) for bit in state):
            raise ValueError("Invalid partial quote evidence")
        return tuple(sum(1 << i for i, bit in enumerate(state) if bit == value) for value in (1, 0))

    def implied_negative(self, positive, negative, ones, zeros):
        """Cheap integer lower bound for the negative tier among positive-tier witnesses."""
        missing = positive.floor - positive.points(ones)
        if missing <= 0 or missing > 128:
            return False
        gap = negative.floor - negative.points(ones)
        if gap <= 0:
            return True
        available = self.total & ~(ones | zeros)
        # Optional roles with no positive weight can be false in a witness. The
        # capped knapsack determines the minimum negative score for the rest.
        points = [0] + [gap] * missing
        for i in indices(available):
            gain = positive.weights[i]
            if gain == 0:
                continue
            cost = negative.weights[i]
            for score in range(missing - 1, -1, -1):
                after = min(missing, score + gain)
                points[after] = min(points[after], points[score] + cost)
        return points[-1] >= gap

    def tighten(self, clause, ones, zeros):
        positive, negatives = clause.positive, clause.negative
        if positive is not None:
            ones |= positive.mandatory
        while not ones & zeros:
            undecided = self.total & ~(ones | zeros)
            if positive is None:
                enough, necessary = True, 0
            else:
                known = positive.points(ones)
                possible = known + positive.points(undecided)
                if possible < positive.floor:
                    return None
                enough = known >= positive.floor
                necessary = positive.at_least(possible - positive.floor + 1) & undecided
            forced_false = 0
            for negative in negatives:
                if negative.mandatory & zeros:
                    continue
                points = negative.points(ones)
                veto = negative.mandatory & undecided
                if not veto:
                    if (points >= negative.floor
                            or (positive is not None and self.implied_negative(positive, negative, ones, zeros))):
                        return None
                    forced_false |= negative.at_least(negative.floor - points) & undecided
                elif points >= negative.floor and veto.bit_count() == 1:
                    forced_false |= veto
            if not (necessary or forced_false):
                return ones, zeros, enough
            ones |= necessary
            zeros |= forced_false
        return None

    def explore(self, clause, ones, zeros):
        if self.visited >= self.cutoff:
            return Possibility(UNDECIDED)
        self.visited += 1
        refined = self.tighten(clause, ones, zeros)
        if refined is None:
            return Possibility(UNSAT)
        ones, zeros, enough = refined
        if enough:
            # Turn every still-free role off. With a positive gate already met,
            # this minimizes the score and mandatory support of every blocker.
            return Possibility(SAT, ones)
        positive = clause.positive
        candidates = positive.at_least(1) & ~(ones | zeros)
        unblocked = [g for g in clause.negative if not g.mandatory & zeros]
        pivot = max(indices(candidates), key=lambda i: (positive.weights[i],
                    -sum(g.weights[i] + int(bool(g.mandatory & (1 << i))) for g in unblocked), -i))
        mask = 1 << pivot
        include = self.explore(clause, ones | mask, zeros)
        if include.status != UNSAT:
            return include
        return self.explore(clause, ones, zeros | mask)

    def query_clause(self, clause, ones, zeros):
        seen = self.prior.get(clause, ())
        for old_ones, old_zeros, outcome in seen:
            if ((outcome.status == SAT and outcome.witness & ones == ones and not outcome.witness & zeros)
                    or (outcome.status == UNSAT and old_ones & ones == old_ones and old_zeros & zeros == old_zeros)):
                self.reused += 1
                return outcome
        outcome = self.explore(clause, ones, zeros)
        if self.reuse and outcome.status != UNDECIDED:
            self.prior.setdefault(clause, []).append((ones, zeros, outcome))
        return outcome

    def query(self, clauses, ones, zeros):
        undecided = False
        for clause in clauses:
            result = self.query_clause(clause, ones, zeros)
            if result.status == SAT:
                return result
            undecided |= result.status == UNDECIDED
        return Possibility(UNDECIDED if undecided else UNSAT)

    def decide(self, state, *, allowance=None):
        self.cutoff = self.budget if allowance is None else min(self.budget, self.visited + allowance)
        ones, zeros = self.masks(state)
        adverse = self.query(self.adverse, ones, zeros)
        if adverse.status == UNSAT:
            return Decision(True)
        acceptable = self.query(self.acceptable, ones, zeros)
        if acceptable.status == UNSAT:
            return Decision(False)
        self.exhaustions += int(adverse.status == UNDECIDED or acceptable.status == UNDECIDED)
        # Validate counterexamples against the independent direct price evaluator.
        for result, expected in ((adverse, True), (acceptable, False)):
            if result.witness is not None:
                world = tuple((result.witness >> i) & 1 for i in range(len(state)))
                prices = self.quote.prices(world)
                if (prices[self.action] - min(prices.values()) > self.limit) != expected:
                    raise ValueError("A search witness disagrees with the quote's actual prices")
        return Decision(None, adverse.witness, acceptable.witness)

    def no_value(self, state, readable, pair, *, allowance=12):
        """Check two opaque completions that would disagree after any remaining read."""
        if pair.adverse is None or pair.acceptable is None or not readable:
            return False
        visible = set(readable)
        for expected, witness in ((False, pair.adverse), (True, pair.acceptable)):
            constrained = tuple((witness >> i) & 1 if bit == UNKNOWN and role not in visible else bit
                                for i, (role, bit) in enumerate(zip(self.quote.required, state, strict=True)))
            if self.decide(constrained, allowance=allowance).permitted is not expected:
                return False
        return True
