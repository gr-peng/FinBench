"""Plan receipt acquisition with the evidence routine operations will return."""

from collections import Counter, defaultdict, deque
from dataclasses import asdict, dataclass
from functools import lru_cache

import numpy as np

import vintage_receipt_audit_value as base

evidence = base.evidence


@dataclass(frozen=True)
class Case:
    task: base.Task
    world: tuple
    exported: bool
    probe_cache: bool
    probe_risk: int
    probe_world: int


@dataclass(frozen=True)
class Rule:
    mode: str
    horizon: int
    margin: float = 0


def evidence_state(history, width):
    state = [evidence.UNKNOWN] * width
    for receipt in history:
        state[receipt["i"]] = receipt["observed"]
    return tuple(state)


def belief_branches(p, laws):
    normal, stress = laws
    weights = (1 - p) * normal + p * stress
    posterior = np.divide(p * stress, weights, out=np.zeros_like(weights), where=weights > 0)
    return weights, posterior


class Planner(base.Controller):
    """An ordinary policy yields both an immediate bill and a receipt-log likelihood."""

    def __init__(self, fees, events, palette, stationary, retention, grid_size):
        super().__init__(fees, events, palette, stationary)
        self.retention = retention
        self.grid = np.linspace(0, 1, grid_size)
        self.kernel = lru_cache(maxsize=512)(self._kernel)
        self.grid_actions = lru_cache(maxsize=512)(self._grid_actions)
        self.surface = lru_cache(maxsize=2048)(self._surface)

    def _kernel(self, task):
        policies, modes = self.planners(task)
        result = []
        for policy in policies:
            costs = [0.0, 0.0]
            table = defaultdict(lambda: [0.0, 0.0])
            for world in modes[0].prior:
                replay = evidence.execute(policy, world, task.cap, policy.exact)
                log = evidence_state(replay["history"], len(task.cached))
                for i, mode in enumerate(modes):
                    chance = mode.prior[world]
                    table[log][i] += chance
                    costs[i] += chance * replay["objective"]
            result.append((tuple(costs), np.array(list(table.values())).T))
        return tuple(result)

    def _grid_actions(self, task):
        priors = self.forecast(self.grid)[:, None]
        return tuple(((1 - priors[:, 0]) * costs[0] + priors[:, 0] * costs[1], *belief_branches(priors, signal))
                     for costs, signal in self.kernel(task))

    def forecast(self, p):
        return base.forecast(p, self.stationary, self.retention, 1)

    def _surface(self, templates, steps, visibility):
        if not templates or steps == 0:
            return np.zeros_like(self.grid)
        workloads = Counter(templates)
        result = np.zeros_like(self.grid)
        if not visibility:
            for h in range(1, steps + 1):
                p = base.forecast(self.grid, self.stationary, self.retention, h)
                for task, count in workloads.items():
                    result += count * np.minimum.reduce([base.mixture(p, *cost) for cost, _ in self.kernel(task)])
            return result / len(templates)

        future = self.surface(templates, steps - 1, visibility)
        missing = np.interp(self.forecast(self.grid), self.grid, future)
        for task, count in workloads.items():
            immediate = np.minimum.reduce([
                cost + visibility * (weights * np.interp(posterior, self.grid, future)).sum(axis=1)
                for cost, weights, posterior in self.grid_actions(task)
            ])
            result += count * immediate
        return result / len(templates) + (1 - visibility) * missing

    def ordinary_policy(self, task, p, templates, rule, visibility):
        if rule.mode not in ("joint", "no_audit", "silent") or not templates or not visibility:
            return self.choose(task, p)[1]
        continuation = self.surface(templates, rule.horizon - 1, visibility)
        scores = []
        for cost, signal in self.kernel(task):
            weights, posterior = belief_branches(p, signal)
            later = weights @ np.interp(posterior, self.grid, continuation)
            scores.append(base.mixture(p, *cost) + visibility * later)
        return int(np.argmin(scores))

    def audit(self, cached, risk, p, templates, rule, visibility, balance, time):
        if not templates or rule.mode in ("passive", "no_audit"):
            return (), None
        laws = tuple(evidence.likelihoods((cached,), (risk,), mode)[0] for mode in self.events)
        signal = {"stamp": np.array([(x[0], x[1] + x[2]) for x in laws]), "quote": np.array(laws)}
        active_visibility = 0 if rule.mode == "silent" else visibility
        surface = self.surface(templates, rule.horizon, active_visibility)
        current_loss = np.interp(p, self.grid, surface)
        offers = []
        for tool, rates in signal.items():
            price = self.fees[tool]
            if price > balance:
                continue
            weights, posterior = belief_branches(p, rates)
            improvement = current_loss - weights @ np.interp(posterior, self.grid, surface)
            offers.append(dict(tool=tool, value=float(max(0, improvement)), fee=price,
                               net=float(max(0, improvement) - price), posterior=posterior.tolist()))
        if rule.mode == "periodic":
            best = next((x for x in offers if x["tool"] == "stamp"), None) if time % 4 == 3 else None
        else:
            best = max(offers, key=lambda x: x["net"], default=None)
            if best is not None and best["net"] <= rule.margin + 1e-9:
                best = None
        return tuple(offers), best

    def stream(self, blocks, rule, *, visibility, spend_per_release, memory):
        p, past, time = self.stationary, deque(maxlen=memory), 0
        frames = []
        for block in blocks:
            balance, frame = spend_per_release, []
            for case in block:
                task = case.task
                prior = self.forecast(p)
                policy = self.ordinary_policy(task, prior, tuple(past), rule, visibility)
                engine = self.planners(task)[0][policy]
                result = evidence.execute(engine, case.world, task.cap, engine.exact)
                p = prior
                if case.exported:
                    state = evidence_state(result["history"], len(task.cached))
                    likelihood = tuple(base.state_likelihood(evidence.likelihoods(task.cached, task.risk, mode), state)
                                       for mode in self.events)
                    p = base.posterior(prior, *likelihood)
                before_audit = p
                past.append(task)
                offers, bought = self.audit(case.probe_cache, case.probe_risk, p, tuple(past), rule,
                                            visibility, balance, time)
                result.update(audits=0, audit_fees=0)
                if bought is not None:
                    tool, fee = bought["tool"], bought["fee"]
                    report = case.probe_world
                    index = int(report != evidence.MATCH) if tool == "stamp" else report
                    p = bought["posterior"][index]
                    observed = evidence.STALE if tool == "stamp" and report != evidence.MATCH else report
                    bought = dict(bought, received=observed)
                    balance -= fee
                    result.update(audits=1, audit_fees=fee, fees=result["fees"] + fee,
                                  objective=result["objective"] + fee)
                frame.append(dict(task=asdict(task), policy=self.palette[policy], exported=case.exported,
                                  prior=prior, after_task=before_audit, after_audit=p,
                                  offers=offers, purchase=bought, result=result))
                time += 1
            frames.append(frame)
        return frames
