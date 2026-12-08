"""Calibrate paired execution savings and keep the quoted fee outside the model."""

from dataclasses import dataclass, replace
from math import sqrt

import numpy as np

import vintage_queue_interactive as env

bp = env.bp
FEATURES = ("planned", "minimum", "maximum", "spread", "positive_mass", "before")


def workflow(date, authority):
    """Group simulated variants and fee counterfactuals by source release."""
    return f"{date}/{authority}"


def first_paid(session, public):
    identifier = env.scripted(public, "never")
    target = next(row for row in public["actions"] if row["id"] == identifier)
    if target["kind"] not in ("reconstruct", "full"):
        return identifier, None
    task = next(t for t in session.planner.tasks(session.state)
                if (t[0].arm, *t[1]) == (target["arm"], target["job"], target["policy"]))
    return identifier, task


def world_costs(session, task, state, mask):
    compiler, clock = session.compiler, session.clock
    move, (job, policy), _ = task
    limit = min(session.ticks - 1, round((session.cap - state.paid) * clock))
    support = state.support[job]
    plan = compiler.plan(job, policy, support, limit, mask) if limit > 0 else None
    if plan is None:
        if state.paid + move.cost > session.cap + bp.joint.EPS:
            return None
        return {world: round(move.cost * clock) for world in support}
    leaves = bp.micro_leaves(compiler, job, policy, support, limit, mask)
    return {world: fee for covered, _, fee in leaves for world in covered}


def context(session, task, offer, before=None):
    if not offer["new_proof"] or offer["mean_after"] is None:
        return None
    if before is None:
        before = world_costs(session, task, session.state, session._mask)
    if before is None:
        return None
    mask = session._mask | bp.bits(session.compiler, offer["job"], offer["fields"])
    paid = replace(session.state, paid=session.state.paid + offer["fee"] / session.clock)
    after = world_costs(session, task, paid, mask)
    if after is None:
        return None
    if before.keys() != after.keys():
        raise ValueError("Marginal fee comparisons require identical world support")
    deltas = [before[w] - after[w] for w in before]
    planned = sum(deltas) / len(deltas)
    return dict(planned=planned, minimum=min(deltas), maximum=max(deltas),
                spread=sqrt(sum((x - planned) ** 2 for x in deltas) / len(deltas)),
                positive_mass=sum(x > 0 for x in deltas) / len(deltas),
                before=sum(before.values()) / len(before))


def clip(value, feature):
    return float(min(feature["maximum"], max(feature["minimum"], value)))


@dataclass(frozen=True)
class Calibration:
    center: tuple
    scale: tuple
    coefficients: tuple
    mode: str
    training_groups: int
    training_rows: int

    def estimate(self, feature, fee, training_fee=1):
        if self.mode == "raw":
            return feature["planned"]
        if self.mode == "guaranteed":
            return feature["minimum"]
        # Fixed-cost signatures need no statistical adjustment.
        if feature["minimum"] == feature["maximum"]:
            return feature["planned"] + (fee - training_fee if self.mode == "frozen" else 0.)
        x = [(feature[field] - c) / s for field, c, s in zip(FEATURES, self.center, self.scale, strict=True)]
        change = self.coefficients[0] + sum(a * b for a, b in zip(x, self.coefficients[1:], strict=True))
        gross = clip(feature["planned"] + change, feature)
        return gross + fee - training_fee if self.mode == "frozen" else gross


def fit(rows, strength=2.):
    """Each release has unit weight, regardless of how many counterfactuals it supplies."""
    flexible = [row for row in rows if row["feature"]["minimum"] != row["feature"]["maximum"]]
    if not flexible:
        return Calibration((), (), (), "raw", 0, 0)
    counts = {}
    for row in flexible:
        key = row["group"]
        counts[key] = counts.get(key, 0) + 1
    x = np.array([[row["feature"][field] for field in FEATURES] for row in flexible], dtype=float)
    weights = np.array([1 / counts[row["group"]] for row in flexible])
    center = np.average(x, axis=0, weights=weights)
    scale = np.sqrt(np.average((x - center) ** 2, axis=0, weights=weights))
    scale[scale < 1e-12] = 1.
    x = np.column_stack((np.ones(len(x)), (x - center) / scale))
    residual = np.array([row["gross"] - row["feature"]["planned"] for row in flexible])
    precision = x.T @ (weights[:, None] * x) + strength * np.eye(x.shape[1])
    coefficients = np.linalg.solve(precision, x.T @ (weights * residual))
    return Calibration(tuple(center), tuple(scale), tuple(coefficients), "gross", len(counts), len(flexible))


def choose(session, public, calibration):
    fallback, task = first_paid(session, public)
    if task is None:
        return fallback
    offers = [row for row in public["actions"] if row["kind"] == "claim" and row["new_proof"]]
    if not offers:
        return fallback
    before = world_costs(session, task, session.state, session._mask)
    ranked = []
    for offer in offers:
        feature = context(session, task, offer, before)
        if feature is None:
            continue
        fee = offer["fee"]
        value = calibration.estimate(feature, fee) - fee
        ranked.append((value, offer["turn_issued"], offer["id"]))
    return max(ranked)[2] if ranked and max(ranked)[0] > bp.joint.EPS else fallback
