"""Decision-theoretic replay under asymmetric error costs and imperfect diagnostics."""

import functools
import itertools
import json
import math
import random
from dataclasses import dataclass

from benchmark import stable
from scope_bench import OUT, build, matched
from scope_experiment import candidates, hypotheses, prediction


@dataclass(frozen=True)
class Setting:
    miss: float
    regression: float
    call: float
    execution: float
    noise: float = 0.0
    scope_prior: tuple = (0.25, 0.50, 0.25)

    def probe_cost(self, action):
        return self.call + self.execution * len(action["adapters"])

    def loss(self, decision, world):
        return self.miss * len(world - decision) + self.regression * len(decision - world)

    def belief(self, states):
        return tuple(
            self.scope_prior[len(scope)] / math.comb(len(self.scope_prior) - 1, len(scope))
            for scope in states
        )


def likelihood(candidate, state, noise):
    result = prediction(candidate, state)
    n = len(candidate["adapters"]) + 1
    return tuple((1 - noise) if i == result else noise / (n - 1) for i in range(n))


class Planner:
    def __init__(self, public, setting, assumed_noise):
        self.states = hypotheses(public)
        self.probes = tuple(candidates(public).values())
        self.costs = tuple(setting.probe_cost(p) for p in self.probes)
        self.losses = tuple(tuple(setting.loss(a, s) for s in self.states) for a in self.states)
        self.model = tuple(
            tuple(likelihood(p, s, assumed_noise) for s in self.states) for p in self.probes
        )
        self.cache = functools.lru_cache(maxsize=None)(self.optimal)

    def terminal(self, belief):
        return min(
            (sum(prob * loss for prob, loss in zip(belief, losses)), i)
            for i, losses in enumerate(self.losses)
        )

    def observe(self, belief, i, result):
        weights = tuple(p * self.model[i][j][result] for j, p in enumerate(belief))
        chance = sum(weights)
        return chance, tuple(round(x / chance, 12) for x in weights) if chance else belief

    def optimal(self, belief, options, budget):
        value, index = self.terminal(belief)
        best = (value, "repair", index)
        if not budget:
            return best
        for index in options:
            leftovers = tuple(j for j in options if j != index)
            loss = self.costs[index]
            for outcome in range(len(self.probes[index]["adapters"]) + 1):
                chance, posterior = self.observe(belief, index, outcome)
                if chance:
                    loss += chance * self.cache(posterior, leftovers, budget - 1)[0]
            if loss < best[0] - 1e-10:
                best = (loss, "probe", index)
        return best

    def entropy(self, belief, index):
        def h(prob):
            return -sum(p * math.log2(p) for p in prob if p)

        outcomes = [
            self.observe(belief, index, j) for j in range(len(self.probes[index]["adapters"]) + 1)
        ]
        return h(belief) - sum(chance * h(posterior) for chance, posterior in outcomes if chance)


def selected(case, planner, setting, method, budget, seed):
    belief = (
        (1 / len(planner.states),) * len(planner.states)
        if method == "uniform_prior"
        else setting.belief(planner.states)
    )
    options = tuple(range(len(planner.probes)))
    used = []
    incident = case.family.labels["A"]
    hidden = {case.family.labels[a] for a in case.affected if a != "A"}
    cost = 0
    for remaining in range(budget, -1, -1):
        if not remaining or method == "stop":
            break
        if method in {"utility", "ignore_noise", "uniform_prior"}:
            _, action, i = planner.cache(belief, options, remaining)
            if action == "repair":
                break
        else:
            ranking = [
                (
                    planner.entropy(belief, i)
                    / (planner.costs[i] if method == "gain_per_cost" else 1),
                    i,
                )
                for i in options
                if method != "singleton" or len(planner.probes[i]["adapters"]) == 1
            ]
            if not ranking or max(ranking)[0] < 1e-9:
                break
            _, i = max(ranking)
        probe = planner.probes[i]
        actual = case.replay(probe["id"])["mismatches"]
        # Match draws across policies when the same world and diagnostic are replayed.
        rng = random.Random(int(stable(seed, case.id, probe["id"]), 16))
        if rng.random() < setting.noise:
            actual = rng.choice([k for k in range(len(probe["adapters"]) + 1) if k != actual])
        chance, posterior = planner.observe(belief, i, actual)
        if chance:
            belief = posterior
        options = tuple(j for j in options if j != i)
        cost += setting.probe_cost(probe)
        used.append(probe)
    _, index = planner.terminal(belief)
    action = planner.states[index]
    artifact = {"clock_repairs": sorted({incident, *action})}
    stats = case.score(artifact)
    loss = setting.loss(action, hidden)
    assert stats["regressed"] == 2 * len(action - hidden)
    assert stats["baseline_errors"] - stats["repaired"] == 2 * len(hidden - action)
    return dict(
        exact=stats["exact"],
        repaired=stats["repaired"],
        regressed=stats["regressed"],
        loss=loss,
        probe_cost=cost,
        total_loss=loss + cost,
        calls=len(used),
        executions=sum(len(p["adapters"]) for p in used),
    )


def run():
    scenarios = {
        "batch_api": Setting(1, 1, 0.18, 0.03),
        "expensive_backend": Setting(1, 1, 0.02, 0.29),
        "regression_sensitive": Setting(1, 4, 0.08, 0.12),
        "noisy": Setting(1, 4, 0.08, 0.12, 0.14),
        "mostly_local": Setting(1, 4, 0.08, 0.12, 0.14, (0.80, 0.15, 0.05)),
        "mostly_shared": Setting(1, 4, 0.08, 0.12, 0.14, (0.15, 0.25, 0.60)),
    }
    families = build("holdout", 10)
    results = {}
    for name, setting in scenarios.items():
        methods = ("stop", "singleton", "entropy", "gain_per_cost", "utility")
        if setting.noise:
            methods = (*methods, "ignore_noise")
        if setting.scope_prior != Setting(0, 0, 0, 0).scope_prior:
            methods = (*methods, "uniform_prior")
        for method, budget in itertools.product(methods, (1, 2, 3)):
            values = []
            for family in families:
                planner = Planner(
                    family.public(), setting, 0 if method == "ignore_noise" else setting.noise
                )
                for case in matched(family):
                    draws = range(5) if setting.noise else range(1)
                    weight = setting.scope_prior[len(case.affected) - 1] / math.comb(
                        2, len(case.affected) - 1
                    )
                    values.extend(
                        (selected(case, planner, setting, method, budget, f"frontier/{i}"), weight)
                        for i in draws
                    )
            total = sum(w for _, w in values)
            means = {key: sum(v[key] * w for v, w in values) / total for key in values[0][0]}
            results[f"{name}/{method}/{budget}"] = {"n": len(values), **means}
    (OUT / "decision_frontier.json").write_text(
        json.dumps(results, sort_keys=True, indent=2) + "\n"
    )
    for key, row in results.items():
        if key.endswith("/2"):
            print(
                key,
                f"loss={row['total_loss']:.3f}",
                f"exact={row['exact']:.3f}",
                f"calls={row['calls']:.3f}",
                f"executions={row['executions']:.3f}",
            )


if __name__ == "__main__":
    run()
