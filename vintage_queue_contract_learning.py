"""Choose a dispatch and an observation under a changing settlement contract."""

from dataclasses import dataclass


def bucket(delay, width):
    return delay // width


def predict(prior, hazard):
    return hazard + (1 - 2 * hazard) * prior


def reconcile(prior, delays, observed_bucket, width):
    """The observed trace supplies both hypothetical fees for this executed arm."""
    support = tuple(bucket(x, width) == observed_bucket for x in delays)
    if all(support):
        return prior
    if not any(support):
        raise ValueError("Settlement summary is outside both registered contracts")
    return float(support[1])


@dataclass(frozen=True)
class Arm:
    base: float
    distribution: tuple

    def statistics(self, rate, width):
        intake, exports, reveals = 0.0, 0.0, 0.0
        for (a, b), mass in self.distribution:
            intake += mass * a
            exports += mass * b
            reveals += mass * (bucket(a, width) != bucket(b, width))
        return self.base + rate * intake, self.base + rate * exports, reveals


@dataclass(frozen=True)
class Offer:
    tool: str
    actions: tuple
    score: float


def mixture(p, a, b):
    return (1 - p) * a + p * b


def dispatch_plan(p, q, responses, hazard, lookahead, tools, stamp_fee, registry_fee):
    """One future invocation of the same public queue, with fresh independent receipts."""
    arms = tuple(tuple(mixture(q, normal, stale) for normal, stale in zip(match, missed, strict=True))
                 for match, missed in zip(*responses, strict=True))

    def risk(probability):
        return min(mixture(probability, a, b) for a, b, _ in arms)

    def optimal(probability, choices):
        undetected = risk(predict(probability, hazard))
        detected = mixture(probability, risk(hazard), risk(1 - hazard))
        scores = [mixture(probability, a, b) + lookahead * mixture(reveals, undetected, detected)
                  for a, b, reveals in choices]
        index = min(range(len(scores)), key=scores.__getitem__)
        return index, scores[index]

    action, score = optimal(p, arms)
    plans = [Offer("none", (action, action), score)]
    if "stamp" in tools and 0 < q < 1:
        (match, a), (missed, b) = (optimal(p, x) for x in responses)
        plans.append(Offer("stamp", (match, missed), mixture(q, a, b) + stamp_fee))
    if "registry" in tools and 0 < p < 1:
        (intake, a), (exports, b) = (optimal(contract, arms) for contract in (0, 1))
        plans.append(Offer("registry", (intake, exports), mixture(p, a, b) + registry_fee))
    return min(plans, key=lambda x: x.score), dict((item.tool, item.score) for item in plans)
