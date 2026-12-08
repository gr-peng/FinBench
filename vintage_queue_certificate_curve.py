"""Forecast certifiable deployment returns and paid depth from older execution paths."""

from dataclasses import dataclass

import numpy as np

import vintage_queue_joint_evidence as evidence
import vintage_queue_joint_evidence_experiment as prior

EPS = evidence.EPS


@dataclass(frozen=True)
class Estimate:
    probability: float
    benefit: float
    depth: float

    def net(self, price):
        return self.benefit - price * self.depth


def finish_at(bounds, gain, horizon, price, spent):
    """Reprice a realized path under an acquisition cap without altering the proof rule."""
    end = min(horizon, len(bounds) - 1)
    for depth in range(end + 1):
        lo, hi = bounds[depth]
        liability = spent + depth * price
        if lo > liability + EPS:
            return True, gain, depth
        if hi <= liability + EPS:
            break
    return False, 0.0, depth


def advance_one(planner, state, read, paid_limit):
    """Use a stable interleaving and process logically determined steps without a charge."""
    actions = []
    while True:
        tasks = planner.tasks(state)
        available = [task for task in tasks if task[0].cost == 0 or paid_limit]
        if not available:
            return state, actions, None
        item = min(available, key=lambda t: (t[0].cost, len(state.cursors[t[0].arm].order), t[0].arm))
        move, action, replies = item
        output = planner.pair.observe(action, read) if move.cost else next(iter(replies))
        updated = planner.shadow(state, item, output)
        row = dict(arm=move.arm, task=action, cost=move.cost, task_cost=output.bill[0])
        if move.cost:
            return state, actions, (updated, row)
        actions.append(row)
        state = updated


def free_prefix(planner, state):
    updated, actions, more = advance_one(planner, state, None, False)
    if more is not None:
        raise ValueError("Free preprocessing attempted a paid operation")
    return updated, actions


def features(case, planner, state):
    tables = np.array([prior.prior.prior.previous.language.semantic_vector(f) for f in state.tariffs])
    costs = prior.prior.prior.previous.sets.action_costs(case.public, tables)
    forecast = costs[0] - costs[1]
    conditional = [first.base - second.base for first, second in case.public.arms]
    settled = []
    for cursor in state.cursors:
        settled.append(sum(float(planner.pair.costs[j][p][state.support[j][0]])
                           for j, p in zip(cursor.order, cursor.policies, strict=True)))
    lo, hi = planner.bounds_for(state)
    upcoming = [planner.pair.action(i, c) for i, c in enumerate(state.cursors)]
    revealed = sum(np.log(len(worlds)) - np.log(len(kept)) for worlds, kept in
                   zip(planner.pair.worlds, state.support, strict=True))
    return [float(forecast.mean()), float(forecast.min()), float(forecast.max()),
            float(case.public.q), *conditional, float(lo), float(hi), *settled,
            *(len(c.order) for c in state.cursors), float(upcoming[0] == upcoming[1]), float(revealed)]


def observed_path(case, planner, state, read):
    """Log each attainable proof before a further paid task, including failures."""
    rows, bounds = [], []
    while True:
        state, _, _ = advance_one(planner, state, None, False)
        interval = planner.bounds_for(state)
        if bounds:
            interval = evidence.paired.intersection(bounds[-1], interval)
        rows.append(features(case, planner, state))
        bounds.append(interval)
        if not any(c.mask for c in state.cursors):
            return rows, bounds
        _, _, next_step = advance_one(planner, state, read, True)
        if next_step is None:
            raise ValueError("An incomplete shadow did not produce a next action")
        state, _ = next_step


class PathBank:
    def __init__(self, trajectories, neighbors):
        self.paths = trajectories
        self.neighbors = neighbors
        anchors = sorted({t["origin"] for t in trajectories})
        origin_index = {o: i for i, o in enumerate(anchors)}
        self.origins = np.array([origin_index[t["origin"]] for t in trajectories])
        self.root = np.array([t["features"][0] for t in trajectories])
        self.scale = np.maximum(np.std(self.root, axis=0), .5)
        self.scale[np.std(self.root, axis=0) < EPS] = 2
        self._prefixes = {}
        self._targets = {}

    def samples(self, prefix):
        if prefix not in self._prefixes:
            ids = [i for i, trial in enumerate(self.paths) if prefix < len(trial["features"])]
            self._prefixes[prefix] = np.array(ids), np.array([self.paths[i]["features"][prefix] for i in ids])
        return self._prefixes[prefix]

    def targets(self, prefix, price, spent, horizon):
        key = prefix, price, spent, horizon
        if key not in self._targets:
            ids, _ = self.samples(prefix)
            values = [[finish_at(self.paths[i]["bounds"][prefix:], self.paths[i]["gain"], depth, price, spent)
                       for depth in range(horizon + 1)] for i in ids]
            self._targets[key] = np.array(values, dtype=float)
        return self._targets[key]

    def estimate(self, feature, prefix, price, spent, horizon, residual=False):
        ids, vectors = self.samples(prefix)
        if not len(ids):
            return (Estimate(0, 0, 0),)
        distance = (((vectors - feature) / self.scale) ** 2).mean(axis=1)
        # Give each archived release one weight while retaining all of its matched outcomes.
        origins = self.origins[ids]
        ordered = np.argsort(distance, kind="stable")
        _, first = np.unique(origins[ordered], return_index=True)
        representatives = ordered[np.sort(first)[:self.neighbors]]
        closest = ordered[np.isin(origins[ordered], origins[representatives])]
        groups = origins[closest]
        local = 1 / (.15 + distance[closest])
        group_mass = np.bincount(groups, weights=local, minlength=int(origins.max()) + 1)
        group_weight = np.zeros_like(group_mass)
        group_weight[origins[representatives]] = 1 / (.15 + distance[representatives])
        weight = local * group_weight[groups] / group_mass[groups]
        labels = self.targets(prefix, price, spent, horizon)[closest]
        average = np.average(labels, axis=0, weights=weight)
        result = []
        for h, (probability, benefit, depth) in enumerate(average):
            if residual and benefit and probability:
                seen = labels[:, h, 0].astype(bool)
                offset = np.average((labels[:, h, 1] - vectors[closest, 0])[seen], weights=weight[seen])
                high = max(0, feature[7])
                conditional = min(high, max(0, feature[0] + offset))
                benefit = probability * conditional
            result.append(Estimate(float(probability), float(benefit), float(depth)))
        return tuple(result)


def best_depth(curve, price, fixed=False):
    if fixed:
        return len(curve) - 1, curve[-1].net(price)
    depth = max(range(len(curve)), key=lambda h: (curve[h].net(price), -h))
    return depth, curve[depth].net(price)



def break_even_price(bounds, spent):
    """A positive price can unlock a proof iff it lies below this path's frontier."""
    if bounds[0][0] > spent + EPS:
        return float("inf")
    return max((lo - spent) / depth for depth, (lo, _) in enumerate(bounds[1:], 1)) if len(bounds) > 1 else 0
