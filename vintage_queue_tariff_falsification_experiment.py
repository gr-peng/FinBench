"""Collect chronologically selected falsifying invoices and check model-proposed repairs."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import groupby
import json

from campus_api import Campus, FLASH, cost
import vintage_queue_growth_window as growth
import vintage_queue_tariff_falsification as audit
import vintage_queue_tariff_open_grammar as language
import vintage_queue_tariff_synthesis as synth
import vintage_queue_tariff_synthesis_experiment as prior

ROOT, files, record, archive = prior.ROOT, prior.files, prior.record, prior.archive
NAME = "vintage_queue_tariff_falsification"
PROTOCOL = prior.PROTOCOL.with_name(f"{NAME}_protocol.json")
MANIFEST = prior.MANIFEST.with_name(f"{NAME}_sources.json")
REQUESTS = prior.RESPONSES.with_name(f"{NAME}_requests.json")
RESPONSES = prior.RESPONSES.with_name(f"{NAME}_responses.json")
SUMMARY = prior.SUMMARY.with_name(f"{NAME}_summary.json")
TRACE = prior.TRACE.with_name(f"{NAME}_traces.json.gz")
SEAL = prior.SEAL.with_name(f"{NAME}_sha256.json")
SCHEDULES = ("passive", "periodic", "geometry", "novelty")
TRUTH = {
    "supported": prior.JOINT,
    "product": language.ExtendedTariff(1, 0, 1, 2, ("multiply", "x", "y")),
    "square": language.ExtendedTariff(1, 1, 1, 1, ("multiply", "y", "y")),
}


def registration():
    paths = (PROTOCOL, prior.SEAL, ROOT / f"{NAME}.py", ROOT / f"{NAME}_experiment.py",
             ROOT / "vintage_queue_tariff_open_grammar.py", ROOT / "vintage_queue_growth_window.py")
    return {str(x.relative_to(ROOT)): files.sha(x.read_bytes()) for x in paths}


def acquire(cfg):
    inputs = registration()
    with ThreadPoolExecutor(max_workers=2) as workers:
        assets = dict(workers.map(archive.philly.acquire, cfg["receivers"].items()))
    record(MANIFEST, dict(registration=inputs, assets=assets))
    print(f"Pinned {len(assets)} falsification workbooks", flush=True)


def minimal_conflict(grammar, actual, width):
    pool = list(dict.fromkeys(actual))
    if len(audit.supported(grammar, pool, width)):
        raise ValueError("Cannot report a conflict for a consistent invoice history")
    i = 0
    while i < len(pool):
        rest = pool[:i] + pool[i + 1:]
        if len(rest) and not len(audit.supported(grammar, rest, width)):
            pool = rest
        else:
            i += 1
    return pool


def invoice_prompt(grammar, bills, width):
    witness = minimal_conflict(grammar, bills, width)
    examples = list(dict.fromkeys(witness + list(reversed(bills))))[:12]
    evidence = [[*item.delay, width * item.bucket, width * (item.bucket + 1) - 1] for item in examples]
    return (
        "Fit one previously missing surcharge term t in d+a*x+b*y+c*t. "
        "The settlement examples are [x,y,inclusive fee low,inclusive fee high]. x and y are "
        "two workflow delays. d is 0 to 2, a and b are 0 to 3, c is 1 or 2. An exact verifier "
        "already eliminated the additive model and its allowed extensions min(x,y), max(0,x+y-4), "
        "and max(0,y-2). Infer a feature from the actual evidence, with leaves x, y, or integers 0 to 8, "
        "and binary operations add, subtract, multiply, min, max. Use [operation,left,right] and no more "
        "than nine nodes. t must be between 0 and 256 for x,y in 0..8. "
        "Provide only one JSON object with the key term. Invoices: " + json.dumps(evidence, separators=(",", ":"))
    )


def parse(response):
    t = (response["text"] or "").strip()
    fence = chr(96) * 3
    if t.startswith(f"{fence}json") and t.endswith(fence):
        t = t[7:-3].strip()
    try:
        return language.validate(json.loads(t))
    except (ValueError, TypeError):
        return None


def ready(bills, cfg):
    return len({row.delay for row in bills}) >= cfg["minimum_inputs"]


def rollout(cases, original, models, actual, width, cfg, schedule, repair):
    grammar = original
    possible = grammar.candidates("full")
    bills, steps = [], []
    alerts, attempted, used = None, False, 0
    accepted_at = None
    expression = None
    charged_prompt = None
    extra_models = None
    for _, day in groupby(enumerate(cases), key=lambda item: item[1].day):
        today = []
        for i, row in day:
            profile = models[i] if extra_models is None else extra_models[i]
            inside = len(possible) > 0
            if not inside:
                baseline = synth.schedule(profile, grammar.candidates("full"), "robust", cfg["lookahead"])
                action, gap, score = baseline, 0.0, None
            else:
                strategy = schedule if alerts is None else "passive"
                action, baseline, gap, score = audit.choose(
                    row.public, profile, grammar, possible, bills, width, cfg, strategy, i, used,
                )
            probe = action != baseline
            used += probe
            fees = tuple(actual.fee(x) for x in row.delays)
            outcomes = tuple(c + f for c, f in zip(row.base, fees, strict=True))
            bill = audit.Invoice(row.delays[action], fees[action] // width)
            today.append(bill)

            alt = grammar.fees(row.delays[1 - action])[possible]
            span = [int(alt.min()), int(alt.max())] if inside else None
            covered = span is not None and span[0] <= fees[1 - action] <= span[1]
            steps.append(dict(
                day=row.day, authority=row.authority, action=action, probe=probe,
                cost=outcomes[action], regret=outcomes[action] - min(outcomes),
                probe_extra=outcomes[action] - outcomes[baseline] if probe else 0,
                predicted_upper=gap if probe else None, score=score, delay=bill.delay, invoice=bill.bucket,
                before_support=len(possible), verified_alt=covered,
                wrong_exact=span is not None and span[0] == span[1] and not covered,
            ))
        bills.extend(today)
        possible = grammar.compatible(possible, [(row.delay, row.bucket) for row in today], width)
        if not len(possible) and alerts is None:
            alerts = len(steps)
        if not len(possible) and not attempted and repair is not None and ready(bills, cfg):
            attempted = True
            expression, charged_prompt = repair(bills, width)
            if expression is not None:
                candidate = audit.extension(expression, original)
                remaining = audit.supported(candidate, bills, width)
                if len(remaining):
                    grammar, possible = candidate, remaining
                    accepted_at = len(steps)
                    extra_models = [synth.projected(row.public, grammar, width) for row in cases]
    metrics = dict(
        batches=len(steps), probes=used, cost=sum(x["cost"] for x in steps),
        regret=sum(x["regret"] for x in steps), wrong_exact=sum(x["wrong_exact"] for x in steps),
        excess=sum(x["probe_extra"] for x in steps), fee_covered=sum(x["verified_alt"] for x in steps),
        overruns=sum(x["probe"] and x["probe_extra"] > cfg["projected_extra_cap"] for x in steps),
        first_conflict=alerts, accepted=accepted_at, attempted=attempted,
        formula_present=any(language.semantic_vector(grammar.formulas[i]) == language.semantic_vector(actual)
                            for i in possible),
        term=expression, prompt=charged_prompt,
    )
    return metrics, steps


def requests(known, mode, pending, replies):
    def submit(bills, width):
        prompt = invoice_prompt(known, bills, width)
        key = files.sha(prompt.encode())
        pending[key] = prompt
        if mode == "prepare":
            return None, key
        if key not in replies or replies[key]["prompt"] != prompt:
            raise ValueError(f"Missing or misbound causal repair response: {key}")
        return parse(replies[key]["response"]), key
    return submit


def live():
    ready_prompts = files.load(REQUESTS)
    replies = files.load(RESPONSES) if RESPONSES.exists() else {}
    client = Campus(FLASH)
    for key, prompt in ready_prompts.items():
        if key in replies:
            if replies[key]["prompt"] != prompt:
                raise ValueError("The archived prompt changed")
            continue
        answer = client.complete(prompt, "vintage-queue-tariff-falsification/live", limit=160)
        replies[key] = dict(prompt=prompt, response=answer)
        files.save(RESPONSES, replies)
        print(f"Archived repair {len(replies)}/{len(ready_prompts)}", flush=True)


def collect(cfg, mode):
    manifest = files.load(MANIFEST)
    if manifest["registration"] != registration():
        raise ValueError("The execution protocol changed after the held archives were pinned")
    pconf, cconf, qconf, _, base = prior.prior.prior.prior.prior.configs()
    qconf |= {"seed": cfg["seed"]}
    releases = files.load(prior.queue.prior.PARENT.parent.prior.prior.PROTOCOL)["receiver_vintages"]
    books = {c: tuple(growth.editions(archive.philly.archive, c, row, releases)) for c, row in manifest["assets"].items()}
    sources = {k: tuple(prior.queue.archived_batches(qconf, base, books, releases, k)) for k in qconf["macro_profiles"]}
    sources["edgar"] = tuple(sorted(prior.queue.sec_batches(qconf, base), key=lambda b: b.authority.split("/")[1]))
    original = synth.Grammar(synth.library())
    pending = {}
    replies = files.load(RESPONSES) if mode != "prepare" else {}
    draft = requests(original, mode, pending, replies)
    profiles, traces = {}, {}
    for term, layout in (("early", pconf["early_layout"]), ("late", qconf["layouts"]["elastic"])):
        for name, cases in sources.items():
            sec = name == "edgar"
            days = tuple(x.authority.split("/")[1] if sec else x.authority for x in cases)
            receiver = prior.prior.prior.prior.prior.Receiver(
                pconf, cconf, qconf, base, layout, cases, (name,) * len(cases),
            )
            market = prior.prior.collect(receiver, days, ((0, 1), tuple(layout["exports"])))
            for width in cfg["bucket_widths"]:
                projected = [synth.projected(row.public, original, width) for row in market]
                for style, actual in TRUTH.items():
                    tag = f"{name}/{term}/band{width}/{style}"
                    oracle = None if style == "supported" else lambda bills, w: (actual.expr, None)
                    policies = {f"{method}_oracle": (method, oracle) for method in SCHEDULES}
                    policies.update({"passive_no_repair": ("passive", None), "novelty_no_repair": ("novelty", None)})
                    if width == 1:
                        policies.update({f"{method}_model": (method, draft) for method in SCHEDULES})
                    profiles[tag], traces[tag] = {}, {}
                    for key, (method, repair) in policies.items():
                        if mode == "prepare" and not key.endswith("_model"):
                            continue
                        result, turns = rollout(market, original, projected, actual, width, cfg, method, repair)
                        profiles[tag][key], traces[tag][key] = result, turns
    if mode == "prepare":
        record(REQUESTS, pending)
        print(f"Prepared {len(pending)} distinct counterexample requests")
        return None, None
    if pending != files.load(REQUESTS):
        raise ValueError("Chronological replay is using a different set of model requests")
    api = {key: cost(reply["response"]["usage"]["prompt_tokens"], reply["response"]["usage"]["completion_tokens"], FLASH)
           for key, reply in replies.items()}
    return dict(source=files.sha(MANIFEST.read_bytes()), profiles=profiles, api_rmb=api), traces


def run(args):
    cfg = files.load(PROTOCOL)
    if args.download:
        acquire(cfg)
    elif args.live:
        live()
    elif args.prepare:
        collect(cfg, "prepare")
    else:
        report, traces = collect(cfg, "replay")
        record(SUMMARY, json.loads(json.dumps(report)))
        record(TRACE, json.loads(json.dumps(traces)))
        paths = (MANIFEST, REQUESTS, RESPONSES, TRACE, SUMMARY, *(ROOT / p for p in registration()),
                 *(archive.philly.archive.RAW / row["file"] for row in files.load(MANIFEST)["assets"].values()))
        digests = {str(p.relative_to(ROOT)): files.sha(p.read_bytes()) for p in paths}
        if args.record:
            record(SEAL, digests)
        elif digests != files.load(SEAL):
            raise ValueError("Active falsification replay did not reproduce")
        print(f"Verified {sum(p['novelty_oracle']['batches'] for p in report['profiles'].values())} falsification cases")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    flags = parser.add_mutually_exclusive_group()
    for flag in ("download", "prepare", "live", "record"):
        flags.add_argument(f"--{flag}", action="store_true")
    run(parser.parse_args())
