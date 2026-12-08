"""Screen deployment with evidence attached to the policies' first nominal disagreement."""

import argparse
from collections import Counter
from functools import lru_cache
from random import Random

import vintage_queue_decision_gate_diagnostic as reference
import vintage_queue_decision_gate_experiment as study

OUT = study.SUMMARY.with_name("vintage_queue_decision_gate_direct_receipt.json")
queue = study.parent.queue_study.sim
gate = study.gate
contrast = study.parent.contrast.sim


class Projection:
    """Conditional cost of the unchanged executor under a purchased task-receipt outcome."""

    def __init__(self, receiver, i):
        self.receiver = receiver
        self.engine = receiver.engine
        self.compiler = receiver.compiled
        self.slots = study.parent.queue_study.slots(receiver.batches[i], receiver.layout)
        self.plans = [queue.Queue(self.engine, self.slots, None, receiver.policies[k]) for k in ("fifo", "reorder")]
        self.rng = Random(0)
        self.dispatch = lru_cache(maxsize=None)(self._dispatch)
        self.position, self.receipt, self.disagreed = self.site()
        self.transitions = lru_cache(maxsize=None)(self._transitions)
        self.suffix = lru_cache(maxsize=None)(self._suffix)

    def _dispatch(self, arm, mask, p):
        _, i, policy = self.plans[arm].choose(mask, p, False, self.rng)
        return i, policy

    def site(self):
        mask, p = self.plans[0].all, self.engine.stationary
        while mask:
            factual, candidate = (self.dispatch(arm, mask, p) for arm in (0, 1))
            i, policy = candidate
            slot = self.slots[i]
            if factual != candidate:
                planner = self.engine.planners(slot.task)[0][policy]
                proposed = planner.exact((gate.evidence.UNKNOWN,) * len(slot.task.cached), slot.task.cap)
                return i, proposed[0] if proposed else 0, True
            if slot.exports:
                exemplar = (gate.evidence.MATCH,) * len(slot.task.cached)
                likelihood = self.compiler.trials(slot.task, policy)[exemplar].likelihood
                p = gate.base.posterior(p, *likelihood)
            mask ^= 1 << i
        return next((i for i, s in enumerate(self.slots) if s.exports), 0), 0, False

    def _transitions(self, i, policy, mode, reading):
        slot = self.slots[i]
        trials = self.compiler.trials(slot.task, policy)
        law = self.engine.planners(slot.task)[1][mode].prior
        if reading is not None:
            tool, seen = reading
            law = {w: p for w, p in law.items() if contrast.observation(w[self.receipt], tool) == seen}
        mass = sum(law.values())
        if mass <= 0:
            return ()
        groups = {}
        for world, chance in law.items():
            effect = trials[world]
            signal = effect.likelihood if slot.exports else ()
            weight, bill = groups.get(signal, (0.0, 0.0))
            groups[signal] = weight + chance / mass, bill + chance * effect.bill[0] / mass
        return tuple((likelihood, weight, expense) for likelihood, (weight, expense) in groups.items() if weight > 0)

    def _suffix(self, arm, mask, p, mode, reading):
        if mask == 0:
            return 0.0
        i, policy = self.dispatch(arm, mask, p)
        rest = mask ^ (1 << i)
        active = reading if rest & (1 << self.position) else None
        transitions = self.transitions(i, policy, mode, reading if i == self.position else None)
        return sum(cost + weight * self.suffix(
            arm, rest, gate.base.posterior(p, *likelihood) if likelihood else p, mode, active
        ) for likelihood, weight, cost in transitions)

    def expectation(self, tool, seen, posterior):
        sums = []
        for arm in (0, 1):
            modes = [self.suffix(arm, self.plans[arm].all, self.engine.stationary, mode, (tool, seen))
                     for mode in (0, 1)]
            sums.append(gate.base.mixture(posterior, *modes))
        return sums[0] - sums[1]

    def price(self, tool, score, cutoff):
        cached, age = self.slots[self.position].task.cached[self.receipt], self.slots[self.position].task.risk[self.receipt]
        prior = self.engine.stationary
        reports = {}
        for seen, calm, stale in gate.report_law(self.engine.events, cached, age, tool):
            probability = gate.base.mixture(prior, calm, stale)
            posterior = gate.base.posterior(prior, calm, stale)
            reports[seen] = (probability, self.expectation(tool, seen, posterior))
        expected = sum(p * value for p, value in reports.values())
        if abs(expected - score) > 1e-6:
            raise ValueError("The conditioned trace does not average back to the registered pre-read contrast")
        fee = self.engine.fees[tool]
        evsi = sum(p * max(value - cutoff, 0) for p, value in reports.values()) - max(score - cutoff, 0)
        return dict(fee=fee, evsi=evsi, net=evsi - fee, reports=reports)

    def close(self):
        for plan in self.plans:
            plan.close()
        for cache in (self.dispatch, self.transitions, self.suffix):
            cache.cache_clear()


def diagnose():
    for path, checksum in study.files.load(study.SEAL).items():
        if study.files.sha((study.ROOT / path).read_bytes()) != checksum:
            raise ValueError(f"A frozen action calibration artifact has changed: {path}")
    cfg = study.files.load(study.PROTOCOL)
    pconf = study.files.load(study.parent.PROTOCOL) | {"seed": cfg["seed"]}
    cconf = study.files.load(study.parent.contrast.PROTOCOL)
    qconf = study.files.load(study.parent.queue_study.PROTOCOL) | {"seed": cfg["seed"]}
    base = study.files.load(study.parent.queue_study.prior.PARENT.PROTOCOL)
    vintages = study.files.load(study.parent.queue_study.prior.PARENT.parent.prior.prior.PROTOCOL)["receiver_vintages"]
    assets = study.files.load(study.MANIFEST)["assets"]
    archives = study.archive.editions(assets, vintages)
    data = {p: tuple(study.parent.queue_study.archived_batches(qconf, base, archives, vintages, p))
            for p in qconf["macro_profiles"]}
    data["edgar"] = tuple(sorted(study.parent.queue_study.sec_batches(qconf, base), key=lambda b: b.authority.split("/")[1]))
    layouts = {"late": qconf["layouts"]["elastic"], "early": pconf["early_layout"]}
    traces = study.files.load(study.TRACE)
    paired = study.files.load(reference.OUT)
    output = {}
    for panel, experiments in traces.items():
        name, layout = panel.split("/")
        batches = data[name]
        receiver = study.parent.Receiver(pconf, cconf, qconf, base, layouts[layout], batches, ("panel",) * len(batches))
        totals, evidence = Counter(), []
        for i, (case, row) in enumerate(zip(batches, experiments["decision"], strict=True)):
            if case.authority != row["authority"]:
                raise ValueError("A receipt projection has the wrong publication time")
            if not isinstance(row["cutoff"], (float, int)):
                continue
            contrast_probe = Projection(receiver, i)
            options = {tool: contrast_probe.price(tool, row["score"], row["cutoff"]) for tool in ("stamp", "quote")}
            best = max(options, key=lambda k: options[k]["net"])
            offer = options[best]
            selected = None
            totals["eligible"] += 1
            totals["nominal_disagreement"] += contrast_probe.disagreed
            if offer["net"] > 1e-9:
                actual = case.worlds[contrast_probe.position][contrast_probe.receipt]
                report = contrast.observation(actual, best)
                _, projected = offer["reports"][report]
                chosen = gate.action(projected, row["cutoff"])
                gross = row["true_gain"] * (int(chosen == "reorder") - int(row["action"] == "reorder"))
                fee = offer["fee"]
                totals.update(dict(purchased=1, changed=int(chosen != row["action"]), gross=gross,
                                   paid=fee, net=gross - fee, profitable=int(gross > fee)))
                selected = dict(tool=best, report=report, action=chosen, gross=gross, fee=fee)
            evidence.append(dict(authority=case.authority, position=contrast_probe.position,
                                 receipt=contrast_probe.receipt, nominal_disagreement=contrast_probe.disagreed,
                                 options=options, purchase=selected))
            contrast_probe.close()
        output[panel] = dict(targeted=dict(totals), side_receipt=paired["profiles"][panel]["methods"]["value"], rows=evidence)
    return dict(source=study.files.sha(study.SEAL.read_bytes()), side_comparison=study.files.sha(reference.OUT.read_bytes()),
                profiles=output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    result = study.json.loads(study.json.dumps(diagnose()))
    if args.record:
        study.record(OUT, result)
    elif result != study.files.load(OUT):
        raise ValueError("The first-disagreement receipt comparison did not reproduce")
    print(f"Verified {sum(v['targeted']['eligible'] for v in result['profiles'].values())} direct receipt comparisons")
