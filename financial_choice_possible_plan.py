"""Plan and prove affordable signed actions over compatible quote outcomes."""

from functools import cache

from financial_choice_proof import UNKNOWN, Certificate


class PossibleCertificate:
    """Minimize fees over compatible outcomes and subsets of licensed observations."""

    def __init__(self, quote, actions, rates, *, max_nodes=50_000, fixed=None):
        self.certificate = Certificate(quote, max_nodes=max_nodes, fixed=fixed)
        self.actions = tuple(actions)
        self.rates = {i: rates[role] for i, role in enumerate(quote.required) if role in rates}

    def cheapest(self, observed):
        diagram = self.certificate.diagram

        @cache
        def solve(root):
            if root == 0:
                return 0, ()
            if root == 1:
                return None
            i, low, high = diagram.nodes[root]
            if observed[i] != UNKNOWN:
                return solve(high if observed[i] else low)
            omit = solve(diagram.unite(low, high))
            if i not in self.rates:
                return omit
            candidates = [omit] if omit is not None else []
            for child in (low, high):
                plan = solve(child)
                if plan is not None:
                    cost, reads = plan
                    candidates.append((cost + self.rates[i], (i, *reads)))
            return min(candidates, key=lambda arm: (arm[0], len(arm[1]), arm[1]), default=None)

        plans = []
        for action in self.actions:
            plan = solve(self.certificate.bad[action])
            if plan is not None:
                cost, reads = plan
                plans.append((cost, reads, action))
        return min(plans, key=lambda arm: (arm[0], len(arm[1]), arm[1], arm[2]), default=None)

    def replay(self, before, read, balance):
        seen = list(before)
        paid = []
        fee = 0
        names = self.certificate.quote.required
        while (plan := self.cheapest(seen)) is not None:
            needed, roles, action = plan
            if needed > balance - fee:
                break
            if not roles:
                if self.certificate.permission(action, seen) is not True:
                    raise ValueError("The symbolic plan stopped without proving its proposed action")
                return action, fee, paid
            i = roles[0]
            seen[i] = read(names[i])
            fee += self.rates[i]
            paid.append(names[i])
        return None, fee, paid
