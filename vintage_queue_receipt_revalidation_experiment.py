"""Score repair of a receipt-conditioned execution rule under changing payoffs."""

import argparse
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import groupby
import json
from random import Random

from campus_api import Campus, FLASH, cost
import vintage_queue_receipt_policy_experiment as prior
import vintage_queue_receipt_revalidation as watch
import vintage_queue_growth_window as growth

ROOT, files, record, archive = prior.ROOT, prior.files, prior.record, prior.archive
gate, queue, learn = prior.gate, prior.queue, prior.learn
NAME = "vintage_queue_receipt_revalidation"
PROTOCOL = prior.PROTOCOL.with_name(f"{NAME}_protocol.json")
FIT = prior.FIT.with_name(f"{NAME}_fit_windowed.json")
RESPONSES = prior.RESPONSES.with_name(f"{NAME}_responses.json")
MANIFEST = prior.MANIFEST.with_name(f"{NAME}_sources_windowed.json")
SUMMARY = prior.SUMMARY.with_name(f"{NAME}_summary.json")
TRACE = prior.TRACE.with_name(f"{NAME}_traces.json.gz")
SEAL = prior.SEAL.with_name(f"{NAME}_sha256.json")


@dataclass(frozen=True)
class Policy:
    method: str
    sample: str = "sentinel_rate"


def choices():
    return {
        "A": Policy("none", "zero"),
        "B": Policy("fixed", "zero"),
        "C": Policy("long"),
        "D": Policy("frequency"),
        "E": Policy("witness"),
        "F": Policy("witness", "sparse_rate"),
    }


def controls():
    m = choices()
    return {
        "no_read": m["A"], "fixed": m["B"], "fixed_monitored": Policy("fixed"),
        "short": Policy("short"), "long": m["C"], "frequency": m["D"],
        "witness": m["E"], "witness_sparse": m["F"],
    }


def registration():
    paths = (
        PROTOCOL, prior.SEAL, ROOT / f"{NAME}.py", ROOT / f"{NAME}_experiment.py",
        ROOT / "vintage_queue_growth_window.py",
    )
    return {str(p.relative_to(ROOT)): files.sha(p.read_bytes()) for p in paths}


def sample_report(receiver, i, law, factual, earlier, sampled):
    if not sampled:
        return None, None, 0
    if earlier is not None:
        return earlier, "before", 0
    ordinary = prior.visible_stamp(factual, law.site)
    if ordinary is not None:
        return prior.stamp_bit(ordinary), "ordinary", 0
    return prior.stamp_bit(receiver.buy(i, law.site)), "after", law.fee


def prequential(receiver, cfg, gate_cfg, policy, calendar):
    defaults = deque(maxlen=gate_cfg["window"])
    cells = {k: watch.Cell(k, cfg) for k in (-1, 1)}
    rng = Random(cfg["seed"])
    baseline = prior.Policy("none")
    trace = []
    for _, date_rows in groupby(enumerate(calendar), key=lambda p: p[1]):
        pending = []
        for i, day in date_rows:
            score, projections = receiver.hypothetical(i)
            law = prior.laws(projections)["direct"]
            cell = cells[1 if law.slope >= 0 else -1]
            mu = prior.margin(score, defaults, gate_cfg, baseline)
            default = mode = gate.action(mu, 0)
            slope, support = cell.limits(law, policy.method, cfg)
            option = learn.price(mu, law, slope, support, robust=True)
            sampled = rng.random() < cfg.get(policy.sample, 0)
            reading, before_fee = None, 0
            if policy.method != "none" and option.net > 1e-9:
                reading = prior.stamp_bit(receiver.buy(i, law.site))
                mode = "reorder" if option.actions[reading] else "fifo"
                before_fee = law.fee
            factual = receiver.run(i, mode)
            limits = receiver.audit(i, mode, 0, "targeted")["bounds"]
            report, source, after_fee = sample_report(receiver, i, law, factual, reading, sampled)
            actual = receiver.run(i, "fifo")["objective"] - receiver.run(i, "reorder")["objective"]
            if not limits[0] <= actual <= limits[1]:
                raise ValueError("Invalid bounds for a settled execution")
            net = actual * ((mode == "reorder") - (default == "reorder")) - before_fee
            row = dict(
                authority=factual["authority"], day=day, default=default, mode=mode,
                executed_cost=factual["objective"], before_fee=before_fee, after_fee=after_fee,
                payoff=net, truth=actual, sample=sampled, sampled_report=report, source=source,
                direction=cell.direction, paused=cell.paused, slopes=slope, actions=option.actions,
                pair=None, update=None,
            )
            trace.append(row)
            evidence = None if not sampled else watch.Evidence(i, report, law.q, law.slope, score, limits)
            pending.append((gate.Outcome(score, limits), cell, evidence, law.fee, row))
        for label, cell, evidence, fee, row in pending:
            defaults.append(label)
            if evidence is not None:
                pair, event = cell.register(evidence, fee, cfg, policy.method)
                row["pair"] = None if pair is None else [pair.dates, pair.limits]
                row["update"] = event
    return trace


def totals(trace):
    stats = Counter({k: 0 for k in ("batches", "cost", "payoff", "execution", "before", "after", "samples",
                                   "ordinary", "reused_before", "pairs", "pause", "install", "alarm",
                                   "negative_payoff", "changed")})
    for row in trace:
        stats["batches"] += 1
        stats["cost"] += row["executed_cost"] + row["before_fee"] + row["after_fee"]
        stats["execution"] += row["executed_cost"]
        stats["payoff"] += row["payoff"]
        stats["before"] += row["before_fee"]
        stats["after"] += row["after_fee"]
        stats["negative_payoff"] += min(0, row["payoff"])
        stats["samples"] += row["sample"]
        stats["ordinary"] += row["source"] == "ordinary"
        stats["reused_before"] += row["source"] == "before"
        stats["pairs"] += row["pair"] is not None
        stats["changed"] += row["default"] != row["mode"]
        if row["update"] is not None:
            stats[row["update"]] += 1
    return dict(stats)


class KnownStream:
    def __init__(self, seed, scenario, size):
        self.half = size // 2
        rng = Random(seed)
        tape = [rng.random() for _ in range(size)]
        prevalence = (
            [0.2] * self.half + [0.8] * (size - self.half) if scenario == "marginal" else [0.5] * size
        )
        self.reports = [int(u < q) for u, q in zip(tape, prevalence, strict=True)]
        self.gaps = []
        for i, z in enumerate(self.reports):
            if scenario == "irrelevant":
                z = rng.randrange(2)
            direction = -1 if scenario == "conditional" and i >= self.half else 1
            self.gaps.append(direction * 8 * (2 * z - 1))

    def hypothetical(self, _):
        match, stale = gate.evidence.MATCH, gate.evidence.STALE
        return 0, (
            (None, ((match, 0.5, 0), (stale, 0.5, 0)), 1),
            ((0, 0), ((match, 0.5, -6), (stale, 0.5, 6)), 1),
        )

    def buy(self, i, site):
        return (gate.evidence.MATCH, gate.evidence.STALE)[self.reports[i]]

    def run(self, i, mode):
        available = mode == "reorder" or self.reports[i] == 1
        log = [{"i": 0, "observed": self.buy(i, (0, 0))}] if available else []
        task = dict(index=0, slot={"exports": True}, result={"history": log})
        return dict(authority=f"control/{i}", objective=25 - int(mode == "reorder") * self.gaps[i], tasks=[task])

    def audit(self, i, mode, budget, method):
        g = self.gaps[i]
        slack = 2 if i % 3 else 0
        return {"bounds": (g - slack, g + slack)}


def simulation(cfg, gate_cfg, *, development):
    output = {}
    n = 8 if development else cfg["simulated_runs"]
    size = cfg["simulated_batches"]
    base_seed = 61025 if development else 850071
    rules = choices() if development else controls()
    for scenario in ("stable", "conditional", "marginal", "irrelevant"):
        by_rule = {rule: Counter() for rule in rules}
        delays = {rule: [] for rule in rules}
        for rep in range(n):
            env = KnownStream(base_seed + rep, scenario, size)
            options = cfg | {"seed": cfg["seed"] + rep}
            for name, rule in rules.items():
                rows = prequential(env, options, gate_cfg, rule, range(size))
                counts = by_rule[name]
                counts.update(totals(rows))
                after = rows[env.half:]
                counts.update({f"after_shift_{k}": v for k, v in totals(after).items()})
                if scenario == "conditional":
                    delay = next((j for j, row in enumerate(after) if row["actions"] == (True, False)
                                  and row["before_fee"] > 0), None)
                    delays[name].append(delay)
        output[scenario] = {rule: dict(counts, reactivation=delays[rule]) for rule, counts in by_rule.items()}
    return dict(seed=base_seed, repetitions=n, horizon=size, panels=output)


def ask(client, saved, stage, prompt):
    if stage not in saved:
        if client is None:
            raise ValueError(f"No archived revalidation reply at {stage}")
        response = client.complete(prompt, f"vintage-queue-receipt-revalidation/{stage}", limit=48)
        saved[stage] = dict(prompt=prompt, response=response)
        files.save(RESPONSES, saved)
    if saved[stage]["prompt"] != prompt:
        raise ValueError("Archived revalidation prompt differs")
    option = (saved[stage]["response"]["text"] or "").strip()
    return option if option in choices() else None


def freeze(cfg, client=None):
    saved = files.load(RESPONSES) if RESPONSES.exists() else {}
    prompt = (
        "A queue chooses FIFO or reorder, and can buy a stamp that changes that decision. "
        "Every acquisition costs one. Past settled bills only partially identify FIFO cost minus reorder cost. "
        "A never reads. B uses mechanical reply-conditioned forecasts. C relearns from up to 12 matched "
        "opposite-reply pairs of old bills. D resets that history on a change in the marginal receipt "
        "frequency. E pauses a receipt rule when a matched cost interval excludes its benefit and requires "
        "two confirmations before enabling a direction. F does E with half as many validation samples. "
        "C through F use fixed random validation samples, reusing any reports already paid for, "
        "and otherwise paying for the missing report after settlement to inform later tasks. "
        "Minimize total fees and execution costs across mixed stable and drifting streams."
    )
    first = ask(client, saved, "initial", prompt + " Respond with one capital letter from A through F.")
    board = simulation(cfg, prior.prior.configs()[3], development=True)["panels"]
    scores = {case: {k: [v["cost"], v["after"], v["pause"], v["install"]] for k, v in rows.items()}
              for case, rows in board.items()}
    repaired = ask(client, saved, "repair", prompt + " Synthetic development only. Cells are "
                   "[cost, audit fees, paused, installed]. " + json.dumps(scores, separators=(",", ":"), sort_keys=True)
                   + " Respond with one capital letter from A through F.")
    selected = min(choices(), key=lambda k: (sum(p[k][0] for p in scores.values()), k))
    result = dict(registration=registration(), development=scores,
                  chosen=dict(initial=first or "A", repaired=repaired or first or "A", selected=selected),
                  parsed=dict(initial=first is not None, repair=repaired is not None),
                  transcript=files.sha(RESPONSES.read_bytes()))
    record(FIT, result)
    return result


def download(cfg):
    if files.load(FIT)["registration"] != registration():
        raise ValueError("Freeze revalidation before acquiring held workbooks")
    with ThreadPoolExecutor(max_workers=2) as workers:
        assets = dict(workers.map(archive.philly.acquire, cfg["receivers"].items()))
    record(MANIFEST, dict(fit=files.sha(FIT.read_bytes()), assets=assets))
    print(f"Pinned {len(assets)} revalidation workbooks", flush=True)


def panel(cfg, fit, extra=None):
    manifest = files.load(MANIFEST)
    if manifest["fit"] != files.sha(FIT.read_bytes()) or set(manifest["assets"]) != set(cfg["receivers"]):
        raise ValueError("Held workbooks differ from the registered acquisition")
    pconf, cconf, qconf, gconf, base = prior.prior.configs()
    qconf |= {"seed": cfg["seed"]}
    releases = files.load(queue.prior.PARENT.parent.prior.prior.PROTOCOL)["receiver_vintages"]
    books = {code: tuple(growth.editions(archive.philly.archive, code, row, releases))
             for code, row in manifest["assets"].items()}
    data = {k: tuple(queue.archived_batches(qconf, base, books, releases, k)) for k in qconf["macro_profiles"]}
    data["edgar"] = tuple(sorted(queue.sec_batches(qconf, base), key=lambda b: b.authority.split("/")[1]))
    rules = controls() | {k: choices()[v] for k, v in fit["chosen"].items()} | (extra or {})
    history = {}
    for tag, settings in (("late", qconf["layouts"]["elastic"]), ("early", pconf["early_layout"])):
        for name, cases in data.items():
            sec = name == "edgar"
            origins = tuple(b.authority.split("/")[0] if sec else "macro" for b in cases)
            days = tuple(b.authority.split("/")[1] if sec else b.authority for b in cases)
            receiver = prior.prior.Receiver(pconf, cconf, qconf, base, settings, cases, origins)
            history[f"{name}/{tag}"] = {k: prequential(receiver, cfg, gconf, v, days) for k, v in rules.items()}
    profiles = {p: {k: totals(rows) for k, rows in arms.items()} for p, arms in history.items()}
    spending = {k: cost(r["response"]["usage"]["prompt_tokens"], r["response"]["usage"]["completion_tokens"], FLASH)
                for k, r in files.load(RESPONSES).items()}
    return dict(profiles=profiles, fit=fit, api_rmb=spending), history


def run(args):
    cfg = files.load(PROTOCOL)
    if args.live or args.fit:
        freeze(cfg, Campus(FLASH) if args.live else None)
        return
    if args.download:
        download(cfg)
        return
    result, history = panel(cfg, freeze(cfg))
    result["synthetic"] = simulation(cfg, prior.prior.configs()[3], development=False)
    record(SUMMARY, json.loads(json.dumps(result)))
    record(TRACE, json.loads(json.dumps(history)))
    books = tuple(archive.philly.archive.RAW / row["file"] for row in files.load(MANIFEST)["assets"].values())
    paths = (FIT, RESPONSES, MANIFEST, SUMMARY, TRACE, *books, *(ROOT / p for p in registration()))
    seals = {str(path.relative_to(ROOT)): files.sha(path.read_bytes()) for path in paths}
    if args.record:
        record(SEAL, seals)
    elif seals != files.load(SEAL):
        raise ValueError("Receipt revalidation did not reproduce")
    print(f"Verified {sum(p['no_read']['batches'] for p in result['profiles'].values())} revalidation batches")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    flags = parser.add_mutually_exclusive_group()
    for flag in ("live", "fit", "download", "record"):
        flags.add_argument(f"--{flag}", action="store_true")
    run(parser.parse_args())
