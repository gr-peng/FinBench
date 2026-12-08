"""Test synthesis and deployment of tariffs that were absent from the old contract menu."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from itertools import groupby
import json
from random import Random

import numpy as np

from campus_api import Campus, FLASH, cost
import vintage_queue_contract_learning_experiment as prior
from vintage_queue_contract_learning import Arm
from vintage_queue_contract_projection import Forecast
import vintage_queue_growth_window as growth
import vintage_queue_tariff_synthesis as synth

ROOT, files, record, archive = prior.ROOT, prior.files, prior.record, prior.archive
queue = prior.queue
NAME = "vintage_queue_tariff_synthesis"
PROTOCOL = prior.PROTOCOL.with_name(f"{NAME}_protocol.json")
FIT = prior.FIT.with_name(f"{NAME}_fit.json")
RESPONSES = prior.RESPONSES.with_name(f"{NAME}_responses.json")
MANIFEST = prior.MANIFEST.with_name(f"{NAME}_sources.json")
SUMMARY = prior.SUMMARY.with_name(f"{NAME}_summary.json")
TRACE = prior.TRACE.with_name(f"{NAME}_traces.json.gz")
SEAL = prior.SEAL.with_name(f"{NAME}_sha256.json")

HISTORIC = synth.Tariff(0, 0, 2)
BLEND = synth.Tariff(1, 2, 1)
TIER = synth.Tariff(2, 1, 1, "total_excess4", 2)
JOINT = synth.Tariff(1, 1, 2, "joint_delay", 2)
OUTSIDE = synth.Tariff(1, 0, 2, "outside", 2)


@dataclass(frozen=True)
class Policy:
    method: str
    family: str = "full"
    terms: tuple[str, ...] = synth.TERMS


def controls():
    return {
        "historical": Policy("greedy", "legacy", ()),
        "linear": Policy("greedy", terms=()),
        "greedy": Policy("greedy"),
        "robust": Policy("robust"),
        "entropy": Policy("entropy"),
        "decision": Policy("decision"),
        "published": Policy("published"),
    }


def registration():
    paths = (PROTOCOL, prior.SEAL, ROOT / f"{NAME}.py", ROOT / f"{NAME}_experiment.py",
             ROOT / "vintage_queue_contract_projection.py", ROOT / "vintage_queue_growth_window.py")
    return {str(p.relative_to(ROOT)): files.sha(p.read_bytes()) for p in paths}


def active_path(cases, path):
    days = tuple(dict.fromkeys(row.day for row in cases))
    n = len(days)
    f = {"blend": BLEND, "tier": TIER, "unsupported": OUTSIDE, "joint": JOINT}
    if path != "revises":
        return dict.fromkeys(days, f[path])
    return {day: HISTORIC if j < n // 3 else JOINT if j < 2 * n // 3 else TIER for j, day in enumerate(days)}


def expected_under(forecast, formula):
    scores = [0.0, 0.0]
    for weight, conditional in zip((1 - forecast.q, forecast.q), forecast.arms, strict=True):
        for a, arm in enumerate(conditional):
            scores[a] += weight * (arm.base + sum(formula.fee(x) * mass for x, mass in arm.distribution))
    return int(np.argmin(scores))


def rollout(cases, profiles, grammar, active, width, policy, cfg):
    initial = grammar.candidates(policy.family, policy.terms)
    possible = initial
    trace = []
    for day, rows in groupby(zip(cases, profiles, strict=True), key=lambda p: p[0].day):
        actual = active[day]
        active_index = grammar.indices.get(actual)
        observed = []
        at_date = []
        for row, model in rows:
            candidates = possible if len(possible) else initial
            # An empty space is an explicit alarm. Use the safest available axis until a receipt reopens it.
            method = policy.method if len(possible) else "robust"
            horizon = cfg["entropy_weight"] if method == "entropy" else cfg["lookahead"]
            current = synth.schedule(model, candidates, "greedy", horizon)
            arm = (expected_under(row.public, actual) if policy.method == "published"
                   else synth.schedule(model, candidates, method, horizon))
            receipt = actual.fee(row.delays[arm]) // width
            observed.append((row.delays[arm], receipt))

            bills = tuple(actual.fee(x) for x in row.delays)
            costs = tuple(base + fee for base, fee in zip(row.base, bills, strict=True))
            alternate = grammar.fees(row.delays[1 - arm])[possible]
            span = [int(alternate.min()), int(alternate.max())] if len(alternate) else None
            exact = span is not None and span[0] == span[1]
            truth_present = active_index is not None and bool(active_index in possible)
            row_trace = dict(
                authority=row.authority, day=day, action=arm, default=current, cost=costs[arm],
                regret=costs[arm] - min(costs), observed_delay=row.delays[arm], bucket=receipt,
                support=len(possible), truth_present=truth_present,
                formula_exact=len(possible) == 1 and truth_present,
                has_decision=synth.action_certificate(model, possible), alternative_interval=span,
                alternative_truth=bills[1 - arm], alternative_exact=exact,
                alternative_covered=span is not None and span[0] <= bills[1 - arm] <= span[1],
                unsupported=False, restart=False,
            )
            at_date.append(row_trace)
        possible, restart = grammar.update(possible, initial, observed, width)
        at_date[-1]["restart"] = restart
        at_date[-1]["unsupported"] = not len(possible)
        trace.extend(at_date)
    return trace


def totals(rows):
    summary = Counter(dict.fromkeys((
        "batches", "cost", "regret", "active", "restarts", "unsupported_dates", "preceded_by_conflict",
        "formula_exact", "has_decision", "alternative_exact", "alternative_covered", "truth_present",
        "wrong_exact_bill", "certified_with_multiple_formulas", "support_sum",
    ), 0))
    for row in rows:
        summary["batches"] += 1
        summary["cost"] += row["cost"]
        summary["regret"] += row["regret"]
        summary["active"] += row["action"] != row["default"]
        summary["restarts"] += row["restart"]
        summary["unsupported_dates"] += row["unsupported"]
        summary["preceded_by_conflict"] += row["support"] == 0
        for name in ("formula_exact", "has_decision", "alternative_exact", "alternative_covered", "truth_present"):
            summary[name] += row[name]
        summary["wrong_exact_bill"] += row["alternative_exact"] and not row["alternative_covered"]
        summary["certified_with_multiple_formulas"] += row["has_decision"] and row["support"] > 1
        summary["support_sum"] += row["support"]
    return dict(summary)


def analytic(seed, count):
    rng = Random(seed)
    options = (((0, 3), (1, 3)), ((0, 6), (3, 1)), ((0, 6), (2, 2)), ((0, 5), (4, 0)))
    market = []
    for i in range(count):
        realization = rng.randrange(2)
        possibilities = tuple(rng.choice(options) for _ in range(2))
        expenses = tuple((8, rng.choice((5.5, 6.5, 7.5, 8.5, 9.0))) for _ in range(2))
        arms = tuple(tuple(Arm(c, ((x, 1),)) for c, x in zip(credit, delays, strict=True))
                     for credit, delays in zip(expenses, possibilities, strict=True))
        public = Forecast((0, 0), 0.5, 1, arms)
        market.append(prior.Batch(f"analytic/{i}", i, public, realization,
                                  expenses[realization], possibilities[realization]))
    return market


def simulation(cfg, grammar, menu, count=12):
    results = {}
    for path in ("blend", "joint", "tier", "revises", "unsupported"):
        for width in cfg["bucket_widths"]:
            report = {k: Counter() for k in menu}
            for rep in range(count):
                scenes = analytic(411891 + rep, 36)
                projected = [synth.projected(row.public, grammar, width) for row in scenes]
                active = active_path(scenes, path)
                for name, policy in menu.items():
                    report[name].update(totals(rollout(scenes, projected, grammar, active, width, policy, cfg)))
            results[f"{path}/band{width}"] = report
    return dict(repetitions=count, profiles=results)


def parse_sketch(value):
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    if stripped.startswith("```json") and stripped.endswith("```"):
        stripped = stripped[7:-3].strip()
    try:
        rule = json.loads(stripped)
    except (ValueError, TypeError):
        return None
    if type(rule) is not dict or set(rule) != {"terms", "method"}:
        return None
    if rule["method"] not in ("greedy", "decision", "entropy"):
        return None
    terms = rule["terms"]
    if (type(terms) is not list or not all(type(t) is str and t in synth.TERMS for t in terms)
            or len(set(terms)) != len(terms)):
        return None
    return Policy(rule["method"], terms=tuple(terms))


def ask(client, saved, stage, prompt):
    if stage not in saved:
        if client is None:
            raise ValueError(f"No archived invoice model response at {stage}")
        answer = client.complete(prompt, f"vintage-queue-tariff-synthesis/{stage}", limit=160)
        saved[stage] = dict(prompt=prompt, response=answer)
        files.save(RESPONSES, saved)
    if saved[stage]["prompt"] != prompt:
        raise ValueError("Archived tariff draft prompt differs")
    return parse_sketch(saved[stage]["response"]["text"])


def freeze(cfg, client=None):
    saved = files.load(RESPONSES) if RESPONSES.exists() else {}
    prefix = (
        "Synthesize a template for an executable delay surcharge. All templates fit a+b*x+c*y "
        "with nonnegative bounded integer coefficients and at most one extra term at any time. The "
        "permitted extras are joint_delay=min(x,y), total_excess4=max(0,x+y-4), "
        "export_excess2=max(0,y-2). Choose which terms the exact fitter may use. "
        "The harness may change the order of work to acquire more informative invoices. Plan via greedy "
        "current cost, entropy reduction or decision regret reduction. Output only a JSON object with keys "
        "'terms' (array of permitted extra names, possibly empty) and 'method' (greedy, entropy or decision). "
        "Each invoice below is [intake delay, exports delay, observed surcharge], with exact charges. "
    )
    first_examples = (((0, 2), 5), ((0, 4), 9), ((1, 0), 2))
    exposed = [[*x, v] for x, v in first_examples]
    initial = ask(client, saved, "initial", prefix + "Training invoices: " + json.dumps(exposed))
    first = initial or Policy("greedy", terms=())
    g = synth.Grammar(synth.library())
    fit = g.compatible(g.candidates(first.family, first.terms), first_examples, 1)
    challenges = ((2, 3), (3, 2), (3, 1), (1, 4))
    contradictions = []
    for x in challenges:
        predictions = sorted({g.formulas[i].fee(x) for i in fit})
        contradictions.append(dict(delay=x, expected=predictions, correct=JOINT.fee(x)))
    prompt = prefix + "Training invoices: " + json.dumps(exposed) + " Verify your initial template: " + (
        json.dumps(contradictions, separators=(",", ":")) + " Each item gives private synthetic ground truth "
        "called 'correct' and the possible charges predicted by your prior sketch. Your revised grammar "
        "will be tested on new formula variants that may use additional allowed features."
    )
    repaired = ask(client, saved, "repair", prompt)
    model = dict(initial=asdict(first), repaired=asdict(repaired or first))
    result = dict(registration=registration(), chosen=model, parsed=dict(initial=initial is not None,
                  repair=repaired is not None), examples=exposed, challenges=contradictions,
                  transcript=files.sha(RESPONSES.read_bytes()))
    record(FIT, json.loads(json.dumps(result)))
    return files.load(FIT)


def download(cfg):
    if files.load(FIT)["registration"] != registration():
        raise ValueError("Freeze the syntactic sketches and learning policies before downloading")
    with ThreadPoolExecutor(max_workers=2) as workers:
        assets = dict(workers.map(archive.philly.acquire, cfg["receivers"].items()))
    record(MANIFEST, dict(fit=files.sha(FIT.read_bytes()), assets=assets))
    print(f"Pinned {len(assets)} synthesis workbooks", flush=True)


def panel(cfg, fit, extra=None, retain=True):
    manifest = files.load(MANIFEST)
    if manifest["fit"] != files.sha(FIT.read_bytes()) or set(manifest["assets"]) != set(cfg["receivers"]):
        raise ValueError("Held workbooks differ from the registered acquisition")
    pconf, cconf, qconf, _, base = prior.prior.prior.prior.configs()
    qconf |= {"seed": cfg["seed"]}
    releases = files.load(queue.prior.PARENT.parent.prior.prior.PROTOCOL)["receiver_vintages"]
    books = {c: tuple(growth.editions(archive.philly.archive, c, row, releases))
             for c, row in manifest["assets"].items()}
    data = {k: tuple(queue.archived_batches(qconf, base, books, releases, k)) for k in qconf["macro_profiles"]}
    data["edgar"] = tuple(sorted(queue.sec_batches(qconf, base), key=lambda b: b.authority.split("/")[1]))
    menu = controls() | {k: Policy(**v) for k, v in fit["chosen"].items()} | (extra or {})
    grammar = synth.Grammar(synth.library())
    profiles, traces = {}, {}
    for term, layout in (("early", pconf["early_layout"]), ("late", qconf["layouts"]["elastic"])):
        for name, cases in data.items():
            sec = name == "edgar"
            origins = tuple(b.authority.split("/")[0] if sec else "macro" for b in cases)
            days = tuple(b.authority.split("/")[1] if sec else b.authority for b in cases)
            receiver = prior.prior.prior.prior.Receiver(pconf, cconf, qconf, base, layout, cases, origins)
            market = prior.collect(receiver, days, ((0, 1), tuple(layout["exports"])))
            for width in cfg["bucket_widths"]:
                projected = [synth.projected(row.public, grammar, width) for row in market]
                for path in cfg["paths"]:
                    active = active_path(market, path)
                    tag = f"{name}/{term}/band{width}/{path}"
                    trials = {k: rollout(market, projected, grammar, active, width, rule, cfg) for k, rule in menu.items()}
                    profiles[tag] = {k: totals(rows) for k, rows in trials.items()}
                    if retain:
                        traces[tag] = trials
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
    fit = freeze(cfg)
    result, traces = panel(cfg, fit)
    rules = controls() | {k: Policy(**v) for k, v in fit["chosen"].items()}
    result["synthetic"] = simulation(cfg, synth.Grammar(synth.library()), rules)
    record(SUMMARY, json.loads(json.dumps(result)))
    record(TRACE, json.loads(json.dumps(traces)))
    books = tuple(archive.philly.archive.RAW / row["file"] for row in files.load(MANIFEST)["assets"].values())
    paths = (FIT, RESPONSES, MANIFEST, SUMMARY, TRACE, *books, *(ROOT / p for p in registration()))
    sealed = {str(path.relative_to(ROOT)): files.sha(path.read_bytes()) for path in paths}
    if args.record:
        record(SEAL, sealed)
    elif sealed != files.load(SEAL):
        raise ValueError("Sequential formula synthesis did not reproduce")
    print(f"Verified {sum(p['decision']['batches'] for p in result['profiles'].values())} scored synthesis cases")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    flags = parser.add_mutually_exclusive_group()
    for flag in ("live", "fit", "download", "record"):
        flags.add_argument(f"--{flag}", action="store_true")
    run(parser.parse_args())
