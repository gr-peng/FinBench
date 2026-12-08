"""Trade immediate evidence cost for the information in the ordinary execution bill."""

from dataclasses import dataclass

import numpy as np

import vintage_queue_interactive_claim_pairs as paired
import vintage_queue_interactive_path_likelihood as likelihood

cal = likelihood.cal


@dataclass
class Budget:
    remaining: int
    per_action: int


def bucket(cost, width):
    return (int(cost) // width) * width


def buckets(cells, probability, side, width):
    codes = (cells[:, 8 + side] // width) * width
    return [(codes == code, float(probability[codes == code].sum())) for code in np.unique(codes)]


def information(rows, theta, width, fees, reference=()):
    cells, p = likelihood.distribution(rows, theta)
    benefit = cells[:, 8] - cells[:, 9]
    gain = float(p @ benefit)
    original = np.maximum(gain - np.asarray(fees), 0.).sum()
    features = cells[:, :8]
    prior = p @ features
    destinations = []
    for other_rows, fee in reference:
        current = likelihood.estimate(other_rows, theta) - fee
        destinations.append((np.asarray(other_rows), fee, current > 0.))
    local, entropy, transfer = [], [], []
    for action in (0, 1):
        value, uncert, continuation = 0., 0., 0.
        for seen, mass in buckets(cells, p, action, width):
            if mass <= 0:
                continue
            probability = p[seen] / mass
            posterior = float(probability @ benefit[seen])
            value += mass * np.maximum(posterior - np.asarray(fees), 0.).sum()
            uncert -= mass * np.log(mass)
            if destinations:
                # One likelihood-gradient step previews downstream threshold crossings.
                updated = theta + .25 * (probability @ features[seen] - prior)
                gains = []
                for other_rows, fee, take in destinations:
                    t = likelihood.estimate(other_rows, updated) - fee
                    gains.append(max(0., t) - (t if take else 0.))
                continuation += mass * sum(gains) / len(gains)
        local.append(max(0., float((value - original) / len(fees))))
        entropy.append(float(uncert))
        transfer.append(continuation)
    return gain, dict(local=local, entropy=entropy, transfer=transfer)


def decide(rows, theta, fee, width, fees, policy, budget, reference=()):
    gain, info = information(rows, theta, width, fees, reference if policy == "transfer" else ())
    net = gain - fee
    best = int(net > cal.bp.joint.EPS)
    alternate = 1 - best
    if policy == "greedy":
        return best, best, 0, info
    values = info[policy]
    extra = [row[9] + fee - row[8] for row in rows]
    worst = max(0, max(extra) if best == 0 else -min(extra))
    if (values[alternate] - values[best] > abs(net) + cal.bp.joint.EPS
            and worst <= budget.remaining and worst <= budget.per_action):
        return alternate, best, worst, info
    return best, best, 0, info


def resolve(rows, invoice, fees):
    cells = np.asarray(rows)
    observed = likelihood.compatible(cells, invoice)
    if not observed.any():
        raise ValueError("The observed shadow invoice has no legal explanation")
    all_savings = cells[:, 8] - cells[:, 9]
    return sum(len(set(all_savings > fee)) > 1 and len(set(all_savings[observed] > fee)) == 1 for fee in fees)


def candidate(session, public, task, theta):
    before = cal.world_costs(session, task, session.state, session._mask)
    viable = []
    for offer in (row for row in public["actions"] if row["kind"] == "claim"):
        if session.state.paid + offer["fee"] / session.clock >= public["bounds"][1] - cal.bp.joint.EPS:
            continue
        rows = likelihood.cells(session, task, offer, before)
        if rows is not None:
            projected = likelihood.estimate(rows, theta) - offer["fee"]
            viable.append((projected, offer["turn_issued"], offer, rows))
    return max(viable, key=lambda x: (x[0], x[1])) if viable else None


def rollout(session, theta, group, width, fees, policy, budget, reference):
    """Log only the bill produced by the authorized action."""
    examples, data, designs = [], [], []
    while not session.done:
        obs = session.observe()
        default, task = cal.first_paid(session, obs)
        planned = candidate(session, obs, task, theta) if task else None
        if planned is None:
            session.step(default)
            continue
        _, _, offer, rows = planned
        action, greedy, cap, info = decide(rows, theta, offer["fee"], width, fees, policy, budget, reference)
        target = next(a for a in obs["actions"] if a["id"] == default)
        starting = session.state.paid
        # The held verifier can measure a switch counterfactual. The model sees only its own bill.
        comparison = paired.run_paired(session, target, offer) if action != greedy else None
        if comparison is not None and not comparison["matched"]:
            raise ValueError("An explored action did not keep its shadow task")
        if action:
            new = session.step(offer["id"])["observation"]
            take = paired.find(new["actions"], target)
            if take is None:
                raise ValueError("Claim made the registered shadow unavailable")
            session.step(take["id"])
        else:
            session.step(default)
        factual = round((session.state.paid - starting) * session.clock) - action * offer["fee"]
        low = bucket(factual, width)
        invoice = [None, None]
        invoice[action] = (low, low + width - 1)
        label = dict(group=group, cells=rows, invoice=invoice)
        budget.remaining -= cap
        exact = [None, None]
        exact[action] = factual
        if not likelihood.compatible(np.asarray(rows), exact).any():
            raise ValueError("The observed bill does not match its purchased query tree")
        extra = 0.
        if comparison is not None:
            gross = comparison["saving"] * session.clock
            extra = gross if action == 0 else -gross
            if extra > cap + cal.bp.joint.EPS:
                raise ValueError("Exploration exceeded its at-prefix worst-case cost cap")
        data.append(dict(action=action, greedy=greedy, cap=cap, extra=extra, invoice=invoice,
                         resolved=resolve(rows, invoice, fees), local=info["local"][action],
                         transfer=info["transfer"][action]))
        examples.append(label)
        designs.append((rows, offer["fee"]))
    return examples, data, designs
