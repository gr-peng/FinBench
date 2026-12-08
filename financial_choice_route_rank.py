"""Public features for ranking evidence orders before reading their outcomes."""

from financial_choice_proof import UNKNOWN

FEATURES = ("fresh", "pivotal_weight", "mandatory", "complete_tier", "unlicensed", "fee", "first_weight", "repeat")


class RouteFeatures:
    def __init__(self, quote, state, rates, caps):
        known = dict(zip(quote.required, state, strict=True))
        self.unknown = frozenset(role for role, value in known.items() if value == UNKNOWN)
        self.unlicensed = self.unknown - rates.keys()
        self.cap = max(1, min(caps))
        self.weight = dict.fromkeys(self.unknown, 0.0)
        self.mandatory = set()
        self.tiers = []
        for option in quote.choices:
            best_fixed = quote.skip
            for tier in sorted(option.tiers, key=lambda t: t.price):
                if tier.price >= best_fixed or any(known[r] == 0 for r in tier.mandatory):
                    continue
                undecided = set(tier.mandatory) & self.unknown
                fixed = sum(w for w, bit in zip(tier.weights, state, strict=True) if bit == 1)
                points = {r: w for r, w in zip(quote.required, tier.weights, strict=True) if r in self.unknown and w}
                need = tier.floor - fixed
                if sum(points.values()) < need:
                    continue
                if not undecided and need <= 0:
                    best_fixed = tier.price
                    continue
                active = undecided | (points.keys() if need > 0 else set())
                self.tiers.append(active)
                self.mandatory.update(undecided)
                for role in active:
                    self.weight[role] += min(1.0, points.get(role, 0) / max(1, need)) if need > 0 else 0.0
        self.weight_total = max(1.0, sum(self.weight.values()))

    def __call__(self, route):
        scopes = [set(p.roles) & self.unknown for p in route]
        union = set().union(*scopes)
        first = scopes[0] if scopes else ()
        values = (
            len(union) / max(1, len(self.unknown)),
            sum(self.weight[r] for r in sorted(union)) / self.weight_total,
            len(union & self.mandatory) / max(1, len(self.mandatory)),
            sum(t <= union for t in self.tiers) / max(1, len(self.tiers)),
            len(union & self.unlicensed) / max(1, len(self.unlicensed)),
            sum(p.fee for p in route) / self.cap,
            sum(self.weight[r] for r in sorted(first)) / self.weight_total,
            (sum(map(len, scopes)) - len(union)) / max(1, len(self.unknown)),
        )
        return tuple(round(v, 6) for v in values)


def weight_vector(rule):
    if not isinstance(rule, dict) or rule.keys() != set(FEATURES):
        raise ValueError("A route rule must assign one coefficient to every public feature")
    if any(type(rule[k]) is not int or not -8 <= rule[k] <= 8 for k in FEATURES):
        raise ValueError("Expected bounded integer route coefficients")
    return tuple(rule[k] for k in FEATURES)


def route_rank(features, weights):
    def key(route):
        score = round(sum(v * w for v, w in zip(features(route), weights, strict=True)), 8)
        return -score, tuple(p.name for p in route)
    return key
