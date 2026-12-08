"""Test action-dependent contract discovery on chronological paired queue executions."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import groupby, product
import json
from random import Random

from campus_api import Campus, FLASH, cost
import vintage_queue_contract_learning as learn
from vintage_queue_contract_projection import ContractProjection, Forecast
from vintage_queue_contract_shift_feasibility import bill_delay
import vintage_queue_growth_window as growth
import vintage_queue_receipt_revalidation_experiment as prior

ROOT, files, record, archive = prior.ROOT, prior.files, prior.record, prior.archive
gate, queue = prior.gate, prior.queue
NAME = "vintage_queue_contract_learning"
PROTOCOL = prior.PROTOCOL.with_name(f"{NAME}_protocol.json")
FIT = prior.FIT.with_name(f"{NAME}_fit.json")
RESPONSES = prior.RESPONSES.with_name(f"{NAME}_responses.json")
MANIFEST = prior.MANIFEST.with_name(f"{NAME}_sources.json")
SUMMARY = prior.SUMMARY.with_name(f"{NAME}_summary.json")
TRACE = prior.TRACE.with_name(f"{NAME}_traces.json.gz")
SEAL = prior.SEAL.with_name(f"{NAME}_sha256.json")


@dataclass(frozen=True)
class Policy:
    knowledge: str = "bill"
    tools: tuple = ()
    forward: bool = False


@dataclass(frozen=True)
class Batch:
    authority: str
    day: str | int
    public: Forecast
    receipt: int
    base: tuple
    delays: tuple


def choices():
    return {
        "A": Policy("constant", ("stamp",)),
        "B": Policy(),
        "C": Policy(tools=("stamp",)),
        "D": Policy(tools=("stamp", "registry")),
        "E": Policy(tools=("stamp", "registry"), forward=True),
        "F": Policy(forward=True),
    }


def controls():
    m = choices()
    return {
        "fixed": Policy("constant"),
        "fixed_stamp": m["A"],
        "bill": m["B"],
        "bill_stamp": m["C"],
        "bill_registry": Policy(tools=("registry",)),
        "bill_tools": m["D"],
        "bill_tools_lookahead": m["E"],
        "bill_lookahead": m["F"],
        "published": Policy("published"),
        "published_stamp": Policy("published", ("stamp",)),
    }


def registration():
    paths = (PROTOCOL, prior.SEAL, ROOT / f"{NAME}.py", ROOT / f"{NAME}_experiment.py",
             ROOT / "vintage_queue_contract_projection.py", ROOT / "vintage_queue_growth_window.py",
             ROOT / "vintage_queue_contract_shift_feasibility.py",
             ROOT / "vintage_queue_decision_gate_direct.py")
    return {str(path.relative_to(ROOT)): files.sha(path.read_bytes()) for path in paths}


def calendar_path(cases, path):
    dates = tuple(dict.fromkeys(row.day for row in cases))
    count = len(dates)
    return {day: (int(count // 3 <= j < 2 * count // 3) if path == "slow"
                  else 1 - j // 4 % 2 if path == "frequent" else 0)
            for j, day in enumerate(dates)}


def rollout(cases, forecasts, cfg, rate, width, active, rule):
    saved, trace = 0.5, []
    haz = cfg["hazard"]
    forward = cfg["lookahead"] if rule.forward else 0
    for index, (day, group) in enumerate(groupby(zip(cases, forecasts, strict=True), key=lambda p: p[0].day)):
        previous = learn.predict(saved, haz) if index else saved
        real = active[day]
        p = float(real) if rule.knowledge == "published" else previous if rule.knowledge == "bill" else 0.5
        daily = p
        for row, model in group:
            q, fee = row.public.q, row.public.fee
            official = cfg["registry_fee"]
            choice, scores = learn.dispatch_plan(p, q, model, haz, forward, rule.tools, fee, official)
            reference, _ = learn.dispatch_plan(p, q, model, haz, 0, (), fee, official)
            observed = row.receipt if choice.tool == "stamp" else real if choice.tool == "registry" else 0
            arm = choice.actions[observed]
            if choice.tool == "registry":
                daily = float(real)
            delays = row.delays[arm]
            settled = learn.bucket(delays[real], width)
            distinguishing = learn.bucket(delays[0], width) != learn.bucket(delays[1], width)
            if rule.knowledge == "bill":
                daily = learn.reconcile(daily, delays, settled, width)
            expense = row.base[arm] + rate * delays[real]
            optimum = min(row.base[j] + rate * row.delays[j][real] for j in (0, 1))
            trace.append(dict(
                authority=row.authority, day=day, contract=real, prior=p, reported_contract=real if choice.tool == "registry" else None,
                action=arm, tool=choice.tool, execution=expense, surcharge=rate * delays[real],
                observation_fee=fee if choice.tool == "stamp" else official if choice.tool == "registry" else 0,
                distinguishing=distinguishing, deliberate=choice.tool == "none" and arm != reference.actions[0],
                bucket=settled, operational_regret=expense - optimum, scores=scores,
            ))
        saved = daily
    return trace


def totals(trace):
    stats = Counter({x: 0 for x in (
        "batches", "cost", "execution", "fee", "regret", "stamp", "registry", "distinguishing",
        "deliberate", "deliberate_distinguishing", "correct_mode", "switches",
    )})
    last = None
    for row in trace:
        stats["batches"] += 1
        stats["execution"] += row["execution"]
        stats["fee"] += row["observation_fee"]
        stats["cost"] += row["execution"] + row["observation_fee"]
        stats["regret"] += row["operational_regret"]
        stats["stamp"] += row["tool"] == "stamp"
        stats["registry"] += row["tool"] == "registry"
        stats["distinguishing"] += row["distinguishing"]
        stats["deliberate"] += row["deliberate"]
        stats["deliberate_distinguishing"] += row["deliberate"] and row["distinguishing"]
        stats["correct_mode"] += (row["prior"] > 0.5) == bool(row["contract"])
        stats["switches"] += last is not None and row["contract"] != last
        last = row["contract"]
    return dict(stats)


def collect(receiver, dates, cohorts):
    cases = []
    for i, day in enumerate(dates):
        numerical = ContractProjection(receiver, i, cohorts)
        score = gate.gain(receiver.fingerprint(i).response[:2], receiver.engine.stationary)
        try:
            public = numerical.forecast(score)
        finally:
            numerical.close()
        settled = tuple(receiver.run(i, k) for k in ("fifo", "reorder"))
        delays = tuple(tuple(bill_delay(result, group) for group in cohorts) for result in settled)
        receipt = prior.prior.stamp_bit(receiver.buy(i, public.site))
        cases.append(Batch(settled[0]["authority"], day, public, receipt,
                           tuple(result["objective"] for result in settled), delays))
    return cases


def analytic(seed, size=72):
    """An action that is slightly costly at p=.5 can disclose the contract through its bill."""
    rng = Random(seed)
    forecast = Forecast((0, 0), 0.5, 1.0, (
        (learn.Arm(5, (((0, 0), 1),)), learn.Arm(5, (((3, 0), 1),))),
        (learn.Arm(5, (((0, 0), 1),)), learn.Arm(2.4, (((3, 0), 1),))),
    ))
    rows = []
    for i in range(size):
        report = rng.randrange(2)
        rows.append(Batch(f"analytic/{i}", i, forecast, report, (5, 5 if report == 0 else 2.4),
                          ((0, 0), (3, 0))))
    return rows


def simulation(cfg, development=False):
    board = {}
    count = 8 if development else 32
    seed = 46002 if development else 305701
    rules = choices() if development else controls()
    for path, width in product(cfg["paths"], cfg["bucket_widths"]):
        results = {k: Counter() for k in rules}
        for rep in range(count):
            cases = analytic(seed + rep)
            features = [row.public.statistics(1, width) for row in cases]
            active = calendar_path(cases, path)
            for key, policy in rules.items():
                results[key].update(totals(rollout(cases, features, cfg, 1, width, active, policy)))
        board[f"{path}/band{width}"] = results
    return dict(repetitions=count, seed=seed, panels=board)


def ask(client, saved, stage, prompt):
    if stage not in saved:
        if client is None:
            raise ValueError(f"No archived contract learning response at {stage}")
        answer = client.complete(prompt, f"vintage-queue-contract-learning/{stage}", limit=48)
        saved[stage] = dict(prompt=prompt, response=answer)
        files.save(RESPONSES, saved)
    if saved[stage]["prompt"] != prompt:
        raise ValueError("Archived model prompt differs")
    option = (saved[stage]["response"]["text"] or "").strip()
    return option if option in choices() else None


def freeze(cfg, client=None):
    saved = files.load(RESPONSES) if RESPONSES.exists() else {}
    prompt = (
        "Select a policy for a queue with a hidden changing settlement contract. It can buy a factual "
        "receipt stamp that reveals the current file's validation outcome, or pay a separate registry "
        "to learn the current service tariff, or run without either. The chosen schedule sometimes "
        "reveals the contract through its settlement bill. A uses a fixed mix of contracts and can buy "
        "stamps. B updates from the bill and chooses the cheapest predicted action myopically, no buys. "
        "C adds stamps to B. D allows either purchase. E adds one-step planning for what the chosen "
        "schedule will reveal, without seeing any future jobs. F uses E's planning with no paid tools. "
        "Optimize full cost, including execution, settlement, and observation."
    )
    first = ask(client, saved, "initial", prompt + " Reply with exactly one letter A to F.")
    synthetic = simulation(cfg, development=True)["panels"]
    board = {scenario: {k: [v["cost"], v["fee"], v["deliberate_distinguishing"]] for k, v in results.items()}
             for scenario, results in synthetic.items()}
    repaired = ask(client, saved, "repair", prompt + " Synthetic cost table, cells show "
                   "[full cost, paid fees, deliberately revealing schedules]. "
                   + json.dumps(board, separators=(",", ":"), sort_keys=True)
                   + " Reply with exactly one letter A to F.")
    selected = min(choices(), key=lambda k: (sum(p[k][0] for p in board.values()), k))
    result = dict(registration=registration(), development=board,
                  chosen=dict(initial=first or "B", repaired=repaired or first or "B", selected=selected),
                  parsed=dict(initial=first is not None, repair=repaired is not None),
                  transcript=files.sha(RESPONSES.read_bytes()))
    record(FIT, result)
    return result


def download(cfg):
    if files.load(FIT)["registration"] != registration():
        raise ValueError("Freeze the learning policies before acquiring held workbooks")
    with ThreadPoolExecutor(max_workers=2) as workers:
        assets = dict(workers.map(archive.philly.acquire, cfg["receivers"].items()))
    record(MANIFEST, dict(fit=files.sha(FIT.read_bytes()), assets=assets))
    print(f"Pinned {len(assets)} contract-learning workbooks", flush=True)


def panel(cfg, fit, extra=None, retain=True):
    manifest = files.load(MANIFEST)
    if manifest["fit"] != files.sha(FIT.read_bytes()) or set(manifest["assets"]) != set(cfg["receivers"]):
        raise ValueError("Held archives differ from the registered acquisition")
    pconf, cconf, qconf, _, base = prior.prior.prior.configs()
    qconf |= {"seed": cfg["seed"]}
    releases = files.load(queue.prior.PARENT.parent.prior.prior.PROTOCOL)["receiver_vintages"]
    books = {c: tuple(growth.editions(archive.philly.archive, c, item, releases))
             for c, item in manifest["assets"].items()}
    data = {k: tuple(queue.archived_batches(qconf, base, books, releases, k)) for k in qconf["macro_profiles"]}
    data["edgar"] = tuple(sorted(queue.sec_batches(qconf, base), key=lambda b: b.authority.split("/")[1]))
    rules = controls() | {k: choices()[v] for k, v in fit["chosen"].items()} | (extra or {})
    profiles, traces = {}, {}
    for term, layout in (("early", pconf["early_layout"]), ("late", qconf["layouts"]["elastic"])):
        for name, cases in data.items():
            sec = name == "edgar"
            days = tuple(b.authority.split("/")[1] if sec else b.authority for b in cases)
            origins = tuple(b.authority.split("/")[0] if sec else "macro" for b in cases)
            receiver = prior.prior.prior.Receiver(pconf, cconf, qconf, base, layout, cases, origins)
            market = collect(receiver, days, ((0, 1), tuple(layout["exports"])))
            for rate, width in product(cfg["rates"], cfg["bucket_widths"]):
                expectations = [row.public.statistics(rate, width) for row in market]
                for path in cfg["paths"]:
                    active = calendar_path(market, path)
                    tag = f"{name}/{term}/rate{rate}/band{width}/{path}"
                    runs = {k: rollout(market, expectations, cfg, rate, width, active, rule) for k, rule in rules.items()}
                    profiles[tag] = {k: totals(rows) for k, rows in runs.items()}
                    if retain:
                        traces[tag] = runs
    spending = {k: cost(row["response"]["usage"]["prompt_tokens"], row["response"]["usage"]["completion_tokens"], FLASH)
                for k, row in files.load(RESPONSES).items()}
    return dict(profiles=profiles, fit=fit, api_rmb=spending), traces


def run(args):
    cfg = files.load(PROTOCOL)
    if args.live or args.fit:
        freeze(cfg, Campus(FLASH) if args.live else None)
        return
    if args.download:
        download(cfg)
        return
    result, traces = panel(cfg, freeze(cfg))
    result["synthetic"] = simulation(cfg)
    record(SUMMARY, json.loads(json.dumps(result)))
    record(TRACE, json.loads(json.dumps(traces)))
    books = tuple(archive.philly.archive.RAW / row["file"] for row in files.load(MANIFEST)["assets"].values())
    paths = (FIT, RESPONSES, MANIFEST, SUMMARY, TRACE, *books, *(ROOT / p for p in registration()))
    sealed = {str(path.relative_to(ROOT)): files.sha(path.read_bytes()) for path in paths}
    if args.record:
        record(SEAL, sealed)
    elif sealed != files.load(SEAL):
        raise ValueError("Chronological contract learning did not reproduce")
    print(f"Verified {sum(p['bill']['batches'] for p in result['profiles'].values())} scored contract conditions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    flags = parser.add_mutually_exclusive_group()
    for flag in ("live", "fit", "download", "record"):
        flags.add_argument(f"--{flag}", action="store_true")
    run(parser.parse_args())
