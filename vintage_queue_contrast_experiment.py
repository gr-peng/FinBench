"""Freeze and replay outcome-calibrated rollout of a queue scheduling change."""

import argparse
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from itertools import groupby, product
import json
from random import Random

from campus_api import Campus, FLASH, cost
import vintage_feedback_queue_experiment as parent
import vintage_queue_contrast as sim

ROOT, files, record, archive = parent.ROOT, parent.files, parent.record, parent.archive
NAME = "vintage_queue_contrast"
PROTOCOL = parent.PROTOCOL.with_name(f"{NAME}_protocol.json")
FIT = parent.FIT.with_name(f"{NAME}_fit.json")
RESPONSES = parent.RESPONSES.with_name(f"{NAME}_responses.json")
MANIFEST = parent.MANIFEST.with_name(f"{NAME}_sources.json")
SUMMARY = parent.SUMMARY.with_name(f"{NAME}_summary.json")
TRACE = parent.TRACE.with_name(f"{NAME}_traces.json.gz")
SEAL = parent.SEAL.with_name(f"{NAME}_sha256.json")


@dataclass(frozen=True)
class Config:
    statistic: str
    budget: int = 0
    method: str = "targeted"


def registration():
    paths = (PROTOCOL, parent.SEAL, ROOT / f"{NAME}.py", ROOT / f"{NAME}_experiment.py")
    return {str(p.relative_to(ROOT)): files.sha(p.read_bytes()) for p in paths}


def engine(cfg, base):
    return parent.prior.controller(cfg | {"stationary_stress": 0.42, "mode_retention": 1.0,
                                          "palette": [0.02, 0.25, 0.5, 0.75, 0.98]}, base)


def choices(cfg):
    cap = cfg["audit_cap"]
    return {
        "A": Config("lower"),
        "B": Config("middle"),
        "C": Config("lower", cap),
        "D": Config("middle", cap),
        "E": Config("residual", cap),
        "F": Config("residual"),
    }


def controls(cfg):
    cap = cfg["audit_cap"]
    return {
        "fifo": Config("fifo"),
        "reorder": Config("reorder"),
        "shared_fault_gate": Config("shared"),
        "randomized_canary": Config("canary"),
        "oracle_history": Config("oracle"),
        "lower_no_audit": Config("lower"),
        "lower_targeted": Config("lower", cap),
        "lower_random": Config("lower", cap, "random"),
        "midpoint_no_audit": Config("middle"),
        "midpoint_targeted": Config("middle", cap),
        "residual_no_audit": Config("residual"),
        "residual_targeted": Config("residual", cap),
    }


class Receiver:
    def __init__(self, cfg, queue_cfg, base, layout, batches):
        self.cfg = cfg
        self.queue_cfg = queue_cfg
        self.layout = layout
        self.batches = batches
        self.engine = engine(queue_cfg, base)
        self.compiled = sim.Compiler(self.engine)
        candidate = parent.parse(cfg["candidate"], queue_cfg)
        self.policies = {"reorder": candidate, "fifo": replace(candidate, advance=0)}
        self.executed, self.audited, self.forecast = {}, {}, {}

    def run(self, i, chosen):
        key = i, chosen
        if key not in self.executed:
            row = parent.run_batch(self.engine, self.batches[i], self.layout, self.policies[chosen], self.cfg["seed"] + i)
            self.executed[key] = row
        return self.executed[key]

    def gain(self, i):
        if i not in self.forecast:
            slots = parent.slots(self.batches[i], self.layout)
            self.forecast[i] = sim.forecast_gain(self.engine, slots, self.policies["fifo"], self.policies["reorder"])
        return self.forecast[i]

    def audit(self, i, chosen, budget, method, use_bills=True):
        key = i, chosen, budget, method, use_bills
        if key in self.audited:
            return self.audited[key]
        case = self.batches[i]
        factual = self.run(i, chosen)
        slots = parent.slots(case, self.layout)
        other = "reorder" if chosen == "fifo" else "fifo"
        replay = sim.Contrast(self.compiled, slots, factual, chosen, self.policies[other])
        support = self.compiled.support(slots, factual, use_bills=use_bills)

        def read(job, index, tool):
            return sim.observation(case.worlds[job][index], tool)

        checked = replay.buy(support, budget, read, method, self.cfg["seed"] + i)
        replay.close()
        self.audited[key] = checked
        return checked


def decide(rule, past, gain, lo, cfg, rng):
    if rule.statistic in ("fifo", "reorder"):
        return rule.statistic, None, None
    if rule.statistic == "shared":
        return ("reorder" if lo >= 0 else "fifo"), lo, None
    score = None
    if len(past) >= cfg["min_past"]:
        if rule.statistic == "lower":
            score = sum(estimate[0] for _, estimate in past) / len(past)
        else:
            centers = [sum(estimate) / 2 for _, estimate in past]
            if rule.statistic == "residual":
                centers = [y - x for (x, _), y in zip(past, centers, strict=True)]
                score = gain + sum(centers) / len(centers)
            else:
                score = sum(centers) / len(centers)
    prefer = score is not None and score > 1e-9
    if rule.statistic == "canary":
        probability = 1 - cfg["logging_probability"] if prefer else cfg["logging_probability"]
        return ("reorder" if rng.random() < probability else "fifo"), score, probability
    return ("reorder" if prefer else "fifo"), score, None


def prequential(receiver, rule, days):
    cfg = receiver.cfg
    past = deque(maxlen=cfg["window"])
    log_odds, rows, rng = 0.0, [], Random(cfg["seed"])
    for _, same_day in groupby(enumerate(days), key=lambda x: x[1]):
        pending = []
        for i, day in same_day:
            gain = receiver.gain(i)
            chosen, score, propensity = decide(rule, past, gain, log_odds, cfg, rng)
            factual = receiver.run(i, chosen)
            verified = sum(t["result"]["verified"] for t in factual["tasks"])
            cost_now = factual["objective"]
            if rule.statistic in ("fifo", "reorder", "shared", "canary", "oracle"):
                checked = None
            else:
                checked = receiver.audit(i, chosen, rule.budget, rule.method)
            actual = receiver.run(i, "fifo")["objective"] - receiver.run(i, "reorder")["objective"]
            if checked is not None:
                low, high = checked["bounds"]
                if not low <= actual <= high:
                    raise ValueError("A true counterfactual contradicted its feasible-cost interval")
                learned = checked["bounds"]
            elif rule.statistic == "oracle":
                learned = (actual, actual)
            elif rule.statistic == "canary":
                centered = cost_now - cfg["centered_outcome"]
                estimate = -centered / propensity if chosen == "reorder" else centered / (1 - propensity)
                learned = (estimate, estimate)
            else:
                learned = None
            llr = parent.sim.shared_log_evidence(factual, receiver.engine.stationary)
            pending.append((gain, learned, llr))
            rows.append(dict(day=day, authority=factual["authority"], mode=chosen, score=score, model_gain=gain,
                             propensity=propensity, history=len(past), verified=verified,
                             cost=cost_now, audit=checked, realized_savings=actual))
        for gain, learned, llr in pending:
            if learned is not None:
                past.append((gain, learned))
            log_odds = receiver.queue_cfg["gate"]["history_weight"] * log_odds + llr
    return rows


def summarize(rows):
    totals = Counter()
    for row in rows:
        check = row["audit"]
        fee = check["fee"] if check else 0
        totals["batches"] += 1
        totals["reorders"] += row["mode"] == "reorder"
        totals["harmful_reorders"] += row["mode"] == "reorder" and row["realized_savings"] < 0
        totals["cost"] += row["cost"]
        totals["net_cost"] += row["cost"] + fee
        totals["verified"] += row["verified"]
        totals["audit_fees"] += fee
        if check is not None:
            totals["queries"] += len(check["reads"])
            totals["resolved_without_audit"] += sim.resolved(check["start"])
            totals["resolved_with_audit"] += sim.resolved(check["bounds"])
            totals["exact_bounds"] += check["bounds"][0] == check["bounds"][1]
            totals["total_width"] += check["bounds"][1] - check["bounds"][0]
            totals["start_width"] += check["start"][1] - check["start"][0]
    return dict(totals)


def develop(cfg, queue_cfg, base):
    sample = cfg["synthetic_queues"]
    worlds = {p: tuple(parent.synthetic(queue_cfg, base, p)) for p in ("shared", "broken")}
    results = {}
    for name, schedule in (
        ("shared", worlds["shared"][:sample]),
        ("broken", worlds["broken"][:sample]),
        ("switch", worlds["shared"][:sample // 2] + worlds["broken"][sample // 2:sample]),
    ):
        receiver = Receiver(cfg, queue_cfg, base, queue_cfg["layouts"]["elastic"], schedule)
        rows = results[name] = {}
        for letter, rule in choices(cfg).items():
            aggregate = summarize(prequential(receiver, rule, tuple(range(len(schedule)))))
            rows[letter] = [aggregate[k] for k in ("net_cost", "audit_fees", "reorders", "harmful_reorders")]
    return results


def choose_model(client, archived, label, prompt):
    if label not in archived:
        if client is None:
            raise ValueError(f"Missing archived Flash response {label}")
        reply = client.complete(prompt, f"vintage-queue-contrast/{label}", limit=20)
        archived[label] = dict(prompt=prompt, response=reply)
        files.save(RESPONSES, archived)
        print(f"Archived queue contrast response {label}", flush=True)
    if archived[label]["prompt"] != prompt:
        raise ValueError("The saved response belongs to a different decision menu")
    answer = (archived[label]["response"]["text"] or "").strip()
    return answer if answer in ("A", "B", "C", "D", "E", "F") else None


def freeze(cfg, client=None):
    queue_cfg = files.load(parent.PROTOCOL)
    saved = files.load(RESPONSES) if RESPONSES.exists() else {}
    prompt = (
        "Choose a release gate for a frozen financial task reordering policy. Run FIFO unless the selected "
        "estimate of savings is positive. The deployed arm gives an actual bill and exported receipts; "
        "a deterministic replay bounds the unobserved arm's cost. Audits can purchase missing receipts and "
        "are charged even if no later promotion occurs. Gates use only past data. Reply with exactly one letter. "
        "A uses lower bound and no audit. B uses midpoint and no audit. C uses lower bound and audit cap 4. "
        "D uses midpoint and audit cap 4. E calibrates current model forecast with past midpoint residuals and "
        "audit cap 4. F uses forecast residuals with no audit. The model forecast may transfer poorly."
    )
    first = choose_model(client, saved, "initial", prompt)
    development = develop(cfg, queue_cfg, files.load(parent.prior.PARENT.PROTOCOL))
    revised = choose_model(client, saved, "repair", prompt + " Synthetic development outcomes only, for each "
                           "candidate [net cost, fees for audits, reorders, harmful reorders]. Minimize total "
                           "net cost, preferring fewer harmful reorders to break a tie. "
                           + json.dumps(development, separators=(",", ":"), sort_keys=True))
    best = min(choices(cfg), key=lambda k: (sum(a[k][0] for a in development.values()),
                                           sum(a[k][3] for a in development.values()), k))
    results = dict(registration=registration(), development=development,
                   chosen=dict(initial=first or "A", repaired=revised or first or "A", selected=best),
                   parsed=dict(initial=first is not None, repair=revised is not None),
                   transcript=files.sha(RESPONSES.read_bytes()))
    record(FIT, results)
    return results


def download(cfg):
    if files.load(FIT)["registration"] != registration():
        raise ValueError("Freeze the rollout gates before acquiring new workbooks")
    with ThreadPoolExecutor(max_workers=2) as pool:
        assets = dict(pool.map(archive.philly.acquire, cfg["receivers"].items()))
    record(MANIFEST, dict(fit=files.sha(FIT.read_bytes()), assets=assets))
    print(f"Pinned {len(assets)} held contrast workbooks", flush=True)


def panel(cfg, fit):
    manifest = files.load(MANIFEST)
    if manifest["fit"] != files.sha(FIT.read_bytes()) or set(manifest["assets"]) != set(cfg["receivers"]):
        raise ValueError("The new archives do not match the frozen study")
    queue_cfg, base = files.load(parent.PROTOCOL), files.load(parent.prior.PARENT.PROTOCOL)
    vintages = files.load(parent.prior.PARENT.parent.prior.prior.PROTOCOL)["receiver_vintages"]
    books = archive.editions(manifest["assets"], vintages)
    queue_cfg = queue_cfg | {"seed": cfg["seed"]}
    samples = {name: tuple(parent.archived_batches(queue_cfg, base, books, vintages, name))
               for name in queue_cfg["macro_profiles"]}
    sec = sorted(parent.sec_batches(queue_cfg, base), key=lambda case: case.authority.split("/")[1])
    samples["edgar"] = tuple(sec)
    rules = controls(cfg)
    rules.update({k: choices(cfg)[v] for k, v in fit["chosen"].items()})
    profiles, traces, coverage = {}, {}, {}
    for (name, batches), layout in product(samples.items(), cfg["clock_layouts"]):
        label = f"{name}/{layout}"
        receiver = Receiver(cfg, queue_cfg, base, queue_cfg["layouts"][layout], batches)
        calendar = tuple(case.authority.split("/")[1] if name == "edgar" else i for i, case in enumerate(batches))
        profiles[label], traces[label], coverage[label] = {}, {}, {}
        for arm, rule in rules.items():
            rows = prequential(receiver, rule, calendar)
            profiles[label][arm], traces[label][arm] = summarize(rows), rows
        for i, case in enumerate(batches):
            exact = receiver.run(i, "fifo")["objective"] - receiver.run(i, "reorder")["objective"]
            accounts = receiver.audit(i, "fifo", 0, "targeted")["bounds"]
            receipts = receiver.audit(i, "fifo", 0, "targeted", use_bills=False)["bounds"]
            if not receipts[0] <= accounts[0] <= exact <= accounts[1] <= receipts[1]:
                raise ValueError("Factual operational bills did not refine the possible policy costs")
            coverage[label][case.authority] = dict(exact=exact, accounts=accounts, receipts=receipts)
    spend = {k: cost(row["response"]["usage"]["prompt_tokens"], row["response"]["usage"]["completion_tokens"], FLASH)
             for k, row in files.load(RESPONSES).items()}
    return dict(profiles=profiles, accounting=coverage, fit=fit, api_rmb=spend), traces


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
        assets = tuple(archive.philly.archive.RAW / row["file"] for row in files.load(MANIFEST)["assets"].values())
        paths = (FIT, RESPONSES, MANIFEST, SUMMARY, TRACE, *assets, *(ROOT / name for name in registration()))
        signatures = {str(p.relative_to(ROOT)): files.sha(p.read_bytes()) for p in paths}
        if args.record:
            record(SEAL, signatures)
        elif signatures != files.load(SEAL):
            raise ValueError("The evidence-aware change gate did not reproduce")
        print(f"Verified {sum(r['fifo']['batches'] for r in result['profiles'].values())} queue contrast batches",
              flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    switches = parser.add_mutually_exclusive_group()
    for opt in ("live", "fit", "download", "record"):
        switches.add_argument(f"--{opt}", action="store_true")
    run(parser.parse_args())
