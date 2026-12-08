"""Learn probabilities of legal query paths from both sides of actual paired invoices."""

from collections import Counter
from dataclasses import replace

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

import vintage_queue_interactive_calibration as cal


def cells(session, task, offer, before=None):
    if offer["mean_after"] is None or not offer["new_proof"]:
        return None
    if before is None:
        before = cal.world_costs(session, task, session.state, session._mask)
    if before is None:
        return None
    mask = session._mask | cal.bp.bits(session.compiler, offer["job"], offer["fields"])
    state = replace(session.state, paid=session.state.paid + offer["fee"] / session.clock)
    after = cal.world_costs(session, task, state, mask)
    if after is None:
        return None
    if before.keys() != after.keys():
        raise ValueError("Path likelihood requires the same feasible worlds in both plans")
    _, (job, _), _ = task
    pair = session.planner.pair
    risks = pair.slots[job].task.risk
    cache = pair.slots[job].task.cached
    counts = Counter()
    for world, skip_cost in before.items():
        coordinate = [0] * 8
        for code, risk, cached in zip(pair.worlds[job][world], risks, cache, strict=True):
            if code == cal.bp.codec.MATCH:
                continue
            i = 2 * bool(risk) + bool(cached)
            coordinate[i] += 1
            coordinate[4 + i] += code == cal.bp.codec.YES
        counts[(*coordinate, skip_cost, after[world])] += 1
    return tuple((*feature, count) for feature, count in sorted(counts.items()))


def distribution(rows, theta):
    matrix = np.asarray(rows)
    log_mass = matrix[:, :8] @ theta + np.log(matrix[:, 10])
    probability = np.exp(log_mass - logsumexp(log_mass))
    return matrix, probability


def estimate(rows, theta):
    matrix, probability = distribution(rows, theta)
    return float(probability @ (matrix[:, 8] - matrix[:, 9]))


def fit(examples, shrink=3.):
    data = []
    groups = Counter()
    for row in examples:
        mat = np.asarray(row["cells"])
        destination = compatible(mat, row["invoice"])
        if not destination.any():
            raise ValueError("Observed invoice has no compatible path")
        if not destination.all():
            groups[row["group"]] += 1
            data.append((mat[:, :8], np.log(mat[:, 10]), destination, row["group"]))
    if not data:
        return np.zeros(8)

    def objective(theta):
        value = shrink * float(theta @ theta) / 2
        gradient = shrink * theta
        for x, prior, target, group in data:
            weight = 1 / groups[group]
            logits = x @ theta + prior
            all_z = logsumexp(logits)
            target_z = logsumexp(logits[target])
            value += weight * (all_z - target_z)
            both = np.exp(logits - all_z) @ x - np.exp(logits[target] - target_z) @ x[target]
            gradient += weight * both
        return value, gradient

    optimize = minimize(objective, np.zeros(8), jac=True, method="L-BFGS-B")
    if not optimize.success:
        raise ValueError(f"Invoice likelihood fitting failed: {optimize.message}")
    return optimize.x


def compatible(matrix, invoice):
    mask = np.ones(len(matrix), dtype=bool)
    for column, observed in enumerate(invoice, 8):
        if isinstance(observed, (tuple, list)):
            low, high = observed
            mask &= (matrix[:, column] >= low) & (matrix[:, column] <= high)
        elif observed is not None:
            mask &= matrix[:, column] == observed
    return mask


def choose(session, public, theta, mode):
    fallback, task = cal.first_paid(session, public)
    if task is None:
        return fallback
    offers = [row for row in public["actions"] if row["kind"] == "claim" and row["new_proof"]]
    if not offers:
        return fallback
    before = cal.world_costs(session, task, session.state, session._mask)
    choices = []
    for offer in offers:
        paths = cells(session, task, offer, before)
        if paths is None:
            continue
        if mode == "minimax":
            diff = [row[8] - row[9] for row in paths]
            value = (min(diff) + max(diff)) / 2
        else:
            value = estimate(paths, theta)
        choices.append((value - offer["fee"], offer["turn_issued"], offer["id"]))
    return max(choices)[2] if choices and max(choices)[0] > cal.bp.joint.EPS else fallback
