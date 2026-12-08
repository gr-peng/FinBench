"""Learn from each policy's own paid receipt history before the next edition."""

from collections import Counter
from dataclasses import dataclass
from math import log

from vintage_active_action_calibration import fit
import vintage_active_action_evidence as sim


WINDOWS = (0, 8, 16, 32)
AUDITS = ("none", "before_quote", "after_quote", "after_stamp")
CADENCES = (0, 4, 8)


@dataclass(frozen=True)
class Rule:
    window: int
    include_failures: bool
    audit: str
    every: int


@dataclass(frozen=True)
class Job:
    cached: tuple
    risk: tuple
    threshold: int
    budget: int
    world: tuple


@dataclass(frozen=True)
class Log:
    cached: tuple
    risk: tuple
    state: tuple
    verified: bool


def parse(rule):
    if not isinstance(rule, dict) or set(rule) != {"window", "include_failures", "audit", "every"}:
        raise ValueError("Expected a calibration window, log filter and audit schedule")
    r = Rule(**rule)
    if (type(r.window) is not int or r.window not in WINDOWS or type(r.include_failures) is not bool or r.audit not in AUDITS
            or type(r.every) is not int or r.every not in CADENCES or (r.audit == "none") != (r.every == 0)):
        raise ValueError("A calibration control is outside the registered policy space")
    return r


def eligible(history, rule):
    logs = history[-rule.window:] if rule.window else history
    return tuple(row for row in logs if rule.include_failures or row.verified)


def coverage(history):
    return Counter((risk, old) for row in history for risk, old, report in zip(row.risk, row.cached, row.state, strict=True)
                   if report in sim.REPORTS)


def audit_choice(job, state, seen, audit):
    options = (i for i, value in enumerate(state) if value == sim.UNKNOWN or value == sim.STALE and audit != "after_stamp")
    return min(options, key=lambda i: (seen[job.risk[i], job.cached[i]], i), default=None)


def settle_job(job, plan, strategy, seen, ordinal):
    visit = (strategy.every != 0 and (ordinal + 1) % strategy.every == 0)
    first = audit_choice(job, (sim.UNKNOWN,) * len(job.world), seen, strategy.audit) if visit and strategy.audit == "before_quote" else None

    def choose(state, budget):
        if first is not None and all(x == sim.UNKNOWN for x in state) and (first, "quote") in plan.options(state, budget):
            return first, "quote"
        return plan.exact(state, budget)

    result = sim.execute(plan, job.world, job.budget, choose)
    history = result.pop("history")
    reports = [sim.UNKNOWN] * len(job.cached)
    for row in history:
        reports[row["i"]] = row["observed"]

    extra, audited = 0, None
    if visit and strategy.audit in ("after_quote", "after_stamp"):
        i = audit_choice(job, reports, seen, strategy.audit)
        if i is not None:
            tool = "quote" if strategy.audit == "after_quote" else "stamp"
            reports = list(sim.observe(tuple(reports), (i, tool), job.world[i]))
            extra = plan.fees[tool]
            audited = dict(i=i, tool=tool, observed=reports[i])
    first_paid = int(first is not None and bool(history) and history[0]["i"] == first and history[0]["tool"] == "quote")
    result.update(jobs=1, fees=result["fees"] + extra, objective=result["objective"] + extra,
                  audits=int(audited is not None) + first_paid, post_decision_fees=extra,
                  exposed_votes=sum(x in sim.REPORTS for x in reports), unavailable_votes=sum(x in (sim.UNKNOWN, sim.STALE) for x in reports),
                  evidence_mask=sum(1 << i for i, x in enumerate(reports) if x in sim.REPORTS))
    return result, Log(job.cached, job.risk, tuple(reports), bool(result["verified"])), history, audited


def stream(blocks, cfg, rule, *, fixed=False, external=None):
    """Evaluate a release before adding any of its observations to the learner."""
    seed, fees = cfg["common_events"], cfg["fees"]
    history, releases, frames = [], [], []
    ordinal = 0
    for edition, jobs in enumerate(blocks):
        source = history if external is None else [row for edition_logs in external[:edition] for row in edition_logs]
        sample = eligible(source, rule)
        seen = coverage(sample)
        prior = seed if fixed or not sample else fit([(r.cached, r.risk, r.state) for r in sample], seed, epochs=cfg["em_steps"])
        plans, entries, emitted = {}, [], []
        for job in jobs:
            key = job.cached, job.risk, job.threshold
            if key not in plans:
                plans[key] = sim.Planner(job.cached, job.risk, job.threshold, fees, prior, correlated=True)
            plan = plans[key]
            result, log_row, purchases, audit = settle_job(job, plan, rule, seen, ordinal)
            ordinal += 1
            result["negative_log_probability"] = -log(plan.prior[job.world])
            entries.append(dict(result=result, purchases=purchases, audit=audit, state=list(log_row.state)))
            emitted.append(log_row)
        history.extend(emitted)
        releases.append(emitted)
        frames.append(dict(prior=prior, training_jobs=len(sample), jobs=entries))
    return frames, releases
