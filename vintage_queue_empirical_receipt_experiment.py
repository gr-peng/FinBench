"""Compare modeled receipt prices to estimates from randomized paid probes."""

import argparse
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import groupby
import json
from math import isfinite
from random import Random

from campus_api import Campus, FLASH, cost
import vintage_queue_decision_gate_experiment as previous
import vintage_queue_decision_gate_direct as direct
import vintage_queue_empirical_receipt as learn

transport = previous.parent
queue_study = transport.queue_study
gate = previous.gate
ROOT, files, record, archive = previous.ROOT, previous.files, previous.record, previous.archive
NAME = "vintage_queue_empirical_receipt"
PROTOCOL = previous.PROTOCOL.with_name(f"{NAME}_protocol.json")
FIT = previous.FIT.with_name(f"{NAME}_fit.json")
RESPONSES = previous.RESPONSES.with_name(f"{NAME}_responses.json")
MANIFEST = previous.MANIFEST.with_name(f"{NAME}_sources.json")
SUMMARY = previous.SUMMARY.with_name(f"{NAME}_summary.json")
TRACE = previous.TRACE.with_name(f"{NAME}_traces.json.gz")
SEAL = previous.SEAL.with_name(f"{NAME}_sha256.json")


@dataclass(frozen=True)
class Rule:
    strategy: str
    exploration: float
    audit_budget: int = 0


def registration():
    paths = (PROTOCOL, previous.SEAL, ROOT / f"{NAME}.py", ROOT / f"{NAME}_experiment.py", direct.OUT)
    return {str(p.relative_to(ROOT)): files.sha(p.read_bytes()) for p in paths}


def choices(cfg):
    e = cfg["explore"]
    return {
        "A": Rule("model", 0),
        "B": Rule("model", e),
        "C": Rule("ipw", e),
        "D": Rule("augmented", e),
        "E": Rule("lower", e),
        "F": Rule("lower", e, 2),
    }


def controls(cfg):
    configs = choices(cfg)
    return {
        "no_receipt": Rule("none", 0),
        "uniform_receipt": Rule("none", 1),
        "model": configs["A"],
        "model_with_canary": configs["B"],
        "ipw": configs["C"],
        "augmented": configs["D"],
        "augmented_lower": configs["E"],
        "augmented_lower_audit": configs["F"],
    }


class Receiver(transport.Receiver):
    def __init__(self, pconf, cconf, qconf, base, layout, batches, origins):
        super().__init__(pconf, cconf, qconf, base, layout, batches, origins)
        self.readings = {}

    def hypothetical(self, i):
        if i not in self.readings:
            response = self.fingerprint(i).response[:2]
            prior = self.engine.stationary
            s0 = gate.gain(response, prior)
            cached, age = self.batches[i].probe[:2]
            stamp = self.engine.fees["stamp"]
            side = []
            for report, calm, stale in gate.report_law(self.engine.events, cached, age, "stamp"):
                mass = gate.base.mixture(prior, calm, stale)
                posterior = gate.base.posterior(prior, calm, stale)
                side.append((report, mass, gate.gain(response, posterior)))
            projected = direct.Projection(self, i)
            options = projected.price("stamp", s0, 0)
            target = [(y, p, x) for y, (p, x) in options["reports"].items()]
            site = projected.position, projected.receipt
            projected.close()
            self.readings[i] = s0, ((None, side, stamp), (site, target, stamp))
        return self.readings[i]

    def buy(self, i, site):
        case = self.batches[i]
        result = case.probe[2] if site is None else case.worlds[site[0]][site[1]]
        return transport.contrast.sim.observation(result, "stamp")


def prequential(receiver, cfg, gate_cfg, rule, calendar):
    history = deque(maxlen=cfg["window"])
    cutoff_history = deque(maxlen=gate_cfg["window"])
    rng = Random(cfg["seed"])
    output = []
    for _, same_day in groupby(enumerate(calendar), key=lambda r: r[1]):
        pending = []
        for i, day in same_day:
            cutoff = gate.fit(cutoff_history, "decision", gate_cfg["min_history"])
            initial_score = gate.gain(receiver.fingerprint(i).response[:2], receiver.engine.stationary)
            before = gate.action(initial_score, cutoff)
            offers = {}
            if isfinite(cutoff):
                _, projections = receiver.hypothetical(i)
                for name, (site, results, price) in zip(("side", "direct"), projections, strict=True):
                    proposed = learn.offer(site, results, price, cutoff, initial_score)
                    if proposed.switch_probability > 1e-9:
                        offers[name] = proposed
            preferred, scores, support = learn.choose(offers, before, history, rule.strategy, cfg["min_selected"])
            weights = learn.propensities(offers, preferred, rule.exploration)
            chosen = learn.assign(weights, rng.random())
            after, report, fee = before, None, 0
            if chosen != "none":
                offered = offers[chosen]
                report = receiver.buy(i, offered.site)
                _, _, posterior_gain = next(r for r in offered.reports if r[0] == report)
                after = gate.action(posterior_gain, cutoff)
                fee = offered.fee
            factual = receiver.run(i, after)
            audit = receiver.audit(i, after, rule.audit_budget, "targeted")
            interval = audit["bounds"]
            bounds = learn.reward_bounds(before, after, interval, fee)
            pending.append((learn.Observation(before, offers, weights, chosen, bounds),
                            gate.Outcome(initial_score, interval)))

            objective = factual["objective"]
            fifo = receiver.run(i, "fifo")["objective"]
            reorder = receiver.run(i, "reorder")["objective"]
            truth = fifo - reorder
            actual = truth * (int(after == "reorder") - int(before == "reorder")) - fee
            if not (interval[0] <= truth <= interval[1] and bounds[0] <= actual <= bounds[1]):
                raise ValueError("The acquired evidence does not contain the realized intervention effect")
            output.append(dict(
                authority=factual["authority"], day=day, default=before, mode=after,
                cutoff=cutoff if isfinite(cutoff) else ("always" if cutoff < 0 else "never"),
                preferred=preferred, purchased=chosen, report=report, fee=fee, probabilities=weights,
                offers={k: dict(model=v.model, flips=v.switch_probability, site=v.site) for k, v in offers.items()},
                score=scores, support=support, reward=bounds, prior_examples=len(history), audit=audit,
                true_reward=actual, truth=truth, execution=objective,
                verified=sum(row["result"]["verified"] for row in factual["tasks"]),
            ))
        for observed, label in pending:
            if observed.offers:
                history.append(observed)
            cutoff_history.append(label)
    return output


def summarize(rows):
    total = Counter()
    for r in rows:
        total["batches"] += 1
        total["eligible"] += bool(r["offers"])
        total["purchases"] += r["purchased"] != "none"
        total["side_reads"] += r["purchased"] == "side"
        total["direct_reads"] += r["purchased"] == "direct"
        total["switched"] += r["default"] != r["mode"]
        total["verified"] += r["verified"]
        total["wrong_reorders"] += r["mode"] == "reorder" and r["truth"] < 0
        total["extra_probe_cost"] += r["fee"]
        total["after_audit_cost"] += r["audit"]["fee"]
        total["execution_cost"] += r["execution"]
        total["cost"] += r["execution"] + r["fee"] + r["audit"]["fee"]
        total["actual_probe_payoff"] += r["true_reward"]
        total["nontrivial_receipt_labels"] += r["purchased"] != "none" and r["default"] != r["mode"]
        total["estimated_offers"] += bool(r["score"])
    return dict(total)


def configs():
    return (files.load(transport.PROTOCOL), files.load(transport.contrast.PROTOCOL),
            files.load(queue_study.PROTOCOL), files.load(previous.PROTOCOL), files.load(queue_study.prior.PARENT.PROTOCOL))


def develop(cfg):
    pconf, cconf, qconf, gconf, base = configs()
    n = cfg["synthetic_batches"]
    environments = {k: tuple(queue_study.synthetic(qconf, base, k))[:n] for k in ("shared", "broken")}
    results = {}
    for label, cases in (("shared", environments["shared"]), ("broken", environments["broken"]),
                         ("shift", environments["shared"][:n // 2] + environments["broken"][n // 2:])):
        receiver = Receiver(pconf, cconf, qconf, base, qconf["layouts"]["elastic"], cases, ("synthetic",) * len(cases))
        results[label] = {}
        for key, spec in choices(cfg).items():
            total = summarize(prequential(receiver, cfg, gconf, spec, tuple(range(len(cases)))))
            results[label][key] = [total[v] for v in ("cost", "purchases", "switched", "actual_probe_payoff")]
    return results


def ask(client, saved, stage, prompt):
    if stage not in saved:
        if client is None:
            raise ValueError(f"Missing archived empirical acquisition reply {stage}")
        answer = client.complete(prompt, f"vintage-queue-empirical-receipt/{stage}", limit=20)
        saved[stage] = dict(prompt=prompt, response=answer)
        files.save(RESPONSES, saved)
        print(f"Archived empirical acquisition response {stage}", flush=True)
    if saved[stage]["prompt"] != prompt:
        raise ValueError("Response belongs to another acquisition problem")
    reply = (saved[stage]["response"]["text"] or "").strip()
    return reply if reply in ("A", "B", "C", "D", "E", "F") else None


def freeze(cfg, client=None):
    saved = files.load(RESPONSES) if RESPONSES.exists() else {}
    prompt = (
        "Select a policy for buying one receipt before a queue's reordering decision. A trusts model net "
        "value and does not explore. B adds randomized paid reads at rate 0.4 among admissible arms including no read. "
        "C has B's exploration and prioritizes empirical inverse-propensity payoff. D uses model-centered "
        "propensity-adjusted midpoint. E uses the model-centered lower endpoint from partially observed expenses. "
        "F adds up to two cost units of after-deployment auditing to E. Every paid read is billed. "
        "A read is admissible only if some possible report switches the action. Reply with one letter A to F."
    )
    first = ask(client, saved, "initial", prompt)
    board = develop(cfg)
    repair = ask(client, saved, "repair", prompt + " Synthetic development only: entries are [all-in cost, "
                 "paid reads, actual action switches, net payoff of the reads]. Minimize total cost. "
                 + json.dumps(board, separators=(",", ":"), sort_keys=True))
    best = min(choices(cfg), key=lambda k: (sum(v[k][0] for v in board.values()),
                                           sum(v[k][1] for v in board.values()), k))
    out = dict(registration=registration(), development=board,
               chosen=dict(initial=first or "A", repaired=repair or first or "A", selected=best),
               parsed=dict(initial=first is not None, repair=repair is not None),
               transcript=files.sha(RESPONSES.read_bytes()))
    record(FIT, out)
    return out


def download(cfg):
    if files.load(FIT)["registration"] != registration():
        raise ValueError("Freeze the paid-read policies before acquiring held workbooks")
    with ThreadPoolExecutor(max_workers=2) as workers:
        assets = dict(workers.map(archive.philly.acquire, cfg["receivers"].items()))
    record(MANIFEST, dict(fit=files.sha(FIT.read_bytes()), assets=assets))
    print(f"Pinned {len(assets)} held empirical acquisition workbooks", flush=True)


def panel(cfg, fit):
    manifest = files.load(MANIFEST)
    if manifest["fit"] != files.sha(FIT.read_bytes()) or set(manifest["assets"]) != set(cfg["receivers"]):
        raise ValueError("The held archives do not match the acquisition gate")
    pconf, cconf, qconf, gconf, base = configs()
    qconf = qconf | {"seed": cfg["seed"]}
    releases = files.load(queue_study.prior.PARENT.parent.prior.prior.PROTOCOL)["receiver_vintages"]
    books = archive.editions(manifest["assets"], releases)
    data = {name: tuple(queue_study.archived_batches(qconf, base, books, releases, name))
            for name in qconf["macro_profiles"]}
    data["edgar"] = tuple(sorted(queue_study.sec_batches(qconf, base), key=lambda b: b.authority.split("/")[1]))
    history, profiles = {}, {}
    rules = controls(cfg) | {k: choices(cfg)[v] for k, v in fit["chosen"].items()}
    for contract, settings in (("late", qconf["layouts"]["elastic"]), ("early", pconf["early_layout"])):
        for name, cases in data.items():
            sec = name == "edgar"
            origins = tuple(b.authority.split("/")[0] if sec else "macro" for b in cases)
            dates = tuple(b.authority.split("/")[1] if sec else b.authority for b in cases)
            receiver = Receiver(pconf, cconf, qconf, base, settings, cases, origins)
            tag = f"{name}/{contract}"
            history[tag], profiles[tag] = {}, {}
            for policy, spec in rules.items():
                rows = prequential(receiver, cfg, gconf, spec, dates)
                history[tag][policy], profiles[tag][policy] = rows, summarize(rows)
    spending = {k: cost(r["response"]["usage"]["prompt_tokens"], r["response"]["usage"]["completion_tokens"], FLASH)
                for k, r in files.load(RESPONSES).items()}
    return dict(profiles=profiles, fit=fit, api_rmb=spending), history


def run(args):
    cfg = files.load(PROTOCOL)
    if args.live or args.fit:
        freeze(cfg, Campus(FLASH) if args.live else None)
    elif args.download:
        download(cfg)
    else:
        result, traces = panel(cfg, freeze(cfg))
        record(SUMMARY, json.loads(json.dumps(result)))
        record(TRACE, json.loads(json.dumps(traces)))
        workbooks = tuple(archive.philly.archive.RAW / row["file"] for row in files.load(MANIFEST)["assets"].values())
        paths = (FIT, RESPONSES, MANIFEST, SUMMARY, TRACE, *workbooks, *(ROOT / p for p in registration()))
        seals = {str(p.relative_to(ROOT)): files.sha(p.read_bytes()) for p in paths}
        if args.record:
            record(SEAL, seals)
        elif seals != files.load(SEAL):
            raise ValueError("The empirical acquisition benchmark does not reproduce")
        print(f"Verified {sum(p['no_receipt']['batches'] for p in result['profiles'].values())} empirical receipt batches",
              flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    flags = parser.add_mutually_exclusive_group()
    for name in ("live", "fit", "download", "record"):
        flags.add_argument(f"--{name}", action="store_true")
    run(parser.parse_args())
