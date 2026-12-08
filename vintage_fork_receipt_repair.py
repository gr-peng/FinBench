"""Repair executable receipt policies with counterexamples, then replay unseen archives."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from random import Random

from campus_api import Campus, FLASH, cost
import vintage_fork_receipt_policy as policy
import vintage_fork_shared_horizon as horizon

prior = horizon.prior
files, study, ROOT = prior.files, prior.study, prior.ROOT
PROTOCOL = prior.PROTOCOL.with_name("vintage_fork_receipt_repair_protocol.json")
FIT = prior.FIT.with_name("vintage_fork_receipt_repair_fit.json")
RESPONSES = FIT.with_name("vintage_fork_receipt_repair_responses.json")
MANIFEST = prior.MANIFEST.with_name("vintage_fork_receipt_repair_sources.json")
OUT = prior.OUT.with_name("vintage_fork_receipt_repair.json.gz")
SUMMARY = prior.SUMMARY.with_name("vintage_fork_receipt_repair_summary.json")
SEAL = prior.SEAL.with_name("vintage_fork_receipt_repair_sha256.json")


def registration():
    paths = (PROTOCOL, horizon.SEAL, ROOT / "vintage_fork_receipt_policy.py", ROOT / "vintage_fork_receipt_repair.py")
    return {str(p.relative_to(ROOT)): files.sha(p.read_bytes()) for p in paths}


def references():
    minimal = list(policy.FIELDS[:3])
    return {
        "broken": dict(keys=dict.fromkeys(policy.NOTICES, ["successor"]), modes=dict.fromkeys(policy.DELIVERIES, "reuse")),
        "fresh": dict(keys=dict.fromkeys(policy.NOTICES, []), modes=dict.fromkeys(policy.DELIVERIES, "fresh")),
        "all_atomic": dict(keys=dict.fromkeys(policy.NOTICES, list(policy.FIELDS)), modes=dict.fromkeys(policy.DELIVERIES, "conditional")),
        "minimal_atomic": dict(keys={"next_snapshot": minimal, "prolonged_outage": [*minimal, "horizon_end"]}, modes=dict.fromkeys(policy.DELIVERIES, "conditional")),
        "minimal_adaptive": dict(keys={"next_snapshot": minimal, "prolonged_outage": [*minimal, "horizon_end"]}, modes={"prompt": "push", "lagged": "conditional"}),
    }


def evidence(mode):
    suites = policy.witness_suites()
    if mode == "omit_horizon":
        label = "prolonged_outage/vary_horizon_end"
        pair = suites.pop(label)
        suites["prolonged_outage/client_repeat"] = pair[0], replace(pair[0], client="customer/8")
    elif mode == "omit_lag":
        for notice in policy.NOTICES:
            row, _ = suites.pop(f"{notice}/lagged_change")
            suites[f"{notice}/lagged_repeat"] = row, replace(row, client="customer/8")
    return suites


def prompt(suites, seed, paired):
    def public(visit):
        row = asdict(visit)
        row["authoritative_fresh_bit"] = row.pop("bit")
        row["authoritative_version_from_paid_checkout"] = row.pop("revision")
        row.pop("regional_cost")
        return row

    order = list(suites.items())
    rng = Random(seed)
    rng.shuffle(order)
    if paired:
        packet = [{"trial": i, "two_paid_visits": [public(v) for v in episode]} for i, (_, episode) in enumerate(order)]
        intro = "Each trial resets local storage. Compare its two visits for counterexamples to an underspecified key, and compare published and authoritative versions for evidence a notification is insufficient. Cases with a different customer can share if the authoritative scope is identical."
    else:
        packet = [public(v) for _, episode in order for v in episode]
        rng.shuffle(packet)
        intro = "These are individually acquired development visits presented in shuffled order."
    return (
        "Repair a simulated financial agent's reusable paid booking receipts. Wrong bits change an actual decision."
        " The old program keys only on successor edition and always reuses. Keys must be an array of public request fields; notice type is automatically namespaced."
        " Public request fields are archive, successor, entitlement, horizon_end, client. Authority versions in this evidence are paid offline observations, unavailable to the local policy before lookup."
        " Choose a separate key for next_snapshot and prolonged_outage, and a mode for each delivery channel prompt and lagged."
        " Modes: reuse returns a cache hit unchecked; push rejects a hit when the published revision has increased; check pays 1 to inspect actual revision on a cache hit and pays 4 more to renew when necessary; conditional costs 1 for a current applicable receipt or 4 total when it refreshes; fresh pays 4 on every visit."
        " All modes pay 4 on misses. Ordinary version checks do not validate entitlement. Conditional validates both scope and current revision automatically."
        " Goal: zero wrong receipts and low billed cost among decision-preserving repairs. Return only JSON with exactly keys and modes. Example of the broken patch: "
        + json.dumps(references()["broken"], separators=(",", ":")) + ". " + intro
        + " Billed evidence: " + json.dumps(packet, separators=(",", ":"))
    )


def freeze(cfg, client=None):
    replies = files.load(RESPONSES) if RESPONSES.exists() else {}
    programs, reports = references(), {}
    read_count = sum(len(e) for e in policy.witness_suites().values())
    for treatment in cfg["treatments"]:
        suites = evidence(treatment)
        if sum(map(len, suites.values())) != read_count:
            raise ValueError("The evidence ablation changed the acquisition budget")
        programs[f"induced/{treatment}"] = policy.induce(suites, cfg["receipt_fee"], cfg["stamp_fee"])
        for seed in cfg["seeds"]:
            label = f"{treatment}/{seed}"
            source = prompt(suites, seed, treatment != "flat")
            if label not in replies:
                if client is None:
                    raise ValueError(f"Missing archived response for {label}")
                replies[label] = {"prompt": source, "response": client.complete(source, f"vintage-fork-receipt-repair/{label}", limit=455)}
                files.save(RESPONSES, replies)
                print(f"Recorded model receipt repair: {label}", flush=True)
            reply = replies[label]
            if reply["prompt"] != source:
                raise ValueError("Archived transcript does not match its registered prompt")
            candidate = policy.parse_reply(reply["response"]["text"])
            reports[label] = {"valid": candidate is not None, "reads": read_count, "shadow_fee": read_count * cfg["receipt_fee"]}
            if candidate is not None:
                programs[label] = candidate
                programs[label + "/keys_only"] = {**candidate, "modes": programs["broken"]["modes"]}
                programs[label + "/modes_only"] = {**candidate, "keys": programs["broken"]["keys"]}
    data = dict(binding=registration(), proposals=reports, programs=programs, transcript=files.sha(RESPONSES.read_bytes()))
    study.valuation.interventions.scope.recorded(FIT, data)
    return data


def download(cfg):
    if files.load(FIT)["binding"] != registration():
        raise ValueError("Freeze executable repairs before requesting unseen workbooks")
    with ThreadPoolExecutor(max_workers=2) as pool:
        assets = dict(pool.map(study.philly.acquire, cfg["receiver_workbooks"].items()))
    study.valuation.interventions.scope.recorded(MANIFEST, {"fit": files.sha(FIT.read_bytes()), "assets": assets})
    print(f"Pinned {len(assets)} new workbooks for receipt repairs", flush=True)


def branches(archive, span, seed, fee, layout, short):
    age = layout["dispatch_age"]
    parent = study.pilot.operator()
    for demand in study.market.cohort.DEMANDS:
        standard = study.market.cohort.prepare_lifecycle(span, demand, seed, "restrict")
        length = 4 if short else layout["lifetime"]
        regional = [replace(p, block=fee) for p in standard.phases[:length]]
        world = study.audit.life.Lifecycle(regional, standard.initial, standard.open_if_extended)
        successor = regional[age + 1].current_version
        end = regional[-1].current_version
        customer = f"{archive}/{successor}/{demand}/{seed}"
        initial = study.market.runtime.Client(customer, 0, world)
        entered = study.learner.entry(initial, age, parent, "ordinary")
        if entered is None:
            continue
        retained = None
        truths = {}
        for rule in range(3):
            phases = [replace(p, price=16 if rule == 0 and i == age + 1 or rule == 1 and i >= 4 else 0) if i > age else p
                      for i, p in enumerate(regional)]
            variant = replace(initial, world=study.audit.life.Lifecycle(phases, world.initial, world.open_if_extended))
            current, receipt, alternative, _ = study.pilot.fixed_replays(variant, age, entered, parent, "ordinary")
            signature = receipt.fork, receipt.cost, frozenset(receipt.raw)
            if retained is not None and signature != retained:
                raise ValueError("Successor treatment changed the actual shared fork history")
            retained = signature
            truths[rule] = {"short_bit": int(phases[age + 1].price == 16),
                            "long_bit": int(not any(p.price for p in phases[age + 1:])), "cost": alternative - current}
        if retained[0] is not None:
            kind = tuple(policy.NOTICES)[(seed // 2) % 2]
            yield archive, successor, seed % 2, end, customer, kind, truths


def cohort(books, layout, region_fee, seeds):
    windows = layout["lifetime"] + 1
    for archive, offset, (i, seed) in product(sorted(books), layout["offsets"], enumerate(seeds)):
        yield from branches(archive, books[archive][offset:offset + windows], seed, region_fee, layout, i < len(seeds) // 2)


def timeline(data, delivery, schedule_seed):
    era = sorted(data, key=lambda k: (k[1], sha256(f"{schedule_seed}/{k[4]}".encode()).digest()))
    pools = Counter(r[:3] for r in era)
    position = Counter()
    archives = {name: i for i, name in enumerate(sorted({k[0] for k in data}))}
    for archive, successor, entitlement, end, client, kind, scenarios in era:
        scope = archive, successor, entitlement
        rule = (archives[archive] + 2 * entitlement + schedule_seed) % len(scenarios)
        arrival = position[scope]
        position[scope] += 1
        crossing = max(1, pools[scope] // 2)
        revised = int(arrival >= crossing)
        visible = int(arrival >= crossing + int(delivery == "lagged"))
        outcome = scenarios[(rule + revised) % len(scenarios)]
        yield policy.Visit(kind, archive, successor, entitlement, end, client, delivery, visible, revised,
                           outcome["short_bit"] if kind == "next_snapshot" else outcome["long_bit"], outcome["cost"])


def evaluate(cfg, frozen, submitted=None):
    manifest = files.load(MANIFEST)
    if manifest["fit"] != files.sha(FIT.read_bytes()) or set(manifest["assets"]) != set(cfg["receiver_workbooks"]):
        raise ValueError("Unseen archives are detached from the proposal freeze")
    books = study.editions(manifest["assets"], cfg["receiver_vintages"])
    layout = files.load(study.market.PROTOCOL)["arrival"]
    fees = cfg["receipt_fee"], cfg["stamp_fee"]
    programs = frozen["programs"] if submitted is None else {"submission": submitted}
    all_cases, summaries, diagnostics = {}, {}, {}
    for label, patch in programs.items():
        diagnostics[label] = policy.score_witnesses(policy.witness_suites(), patch, *fees)
    for rate in cfg["region_fees"]:
        generated = tuple(cohort(books, layout, rate, cfg["client_seeds"]))
        for delivery, seed in product(policy.DELIVERIES, cfg["schedule_seeds"]):
            cases = tuple(timeline(generated, delivery, seed))
            all_cases[f"{rate}/{delivery}/{seed}"] = [asdict(row) for row in cases]
            for label, patch in programs.items():
                counters, trace = policy.apply(cases, patch, *fees)
                if label in ("minimal_atomic", "minimal_adaptive") and counters["wrong_bit"]:
                    raise ValueError("Provider reference did not reproduce independently checked decisions")
                summaries[f"{rate}/{delivery}/{seed}/{label}"] = dict(counters, trace=trace)
        print(f"Replayed {len(generated)} payable forks for region fee {rate}", flush=True)
    charges = {k: cost(v["response"]["usage"]["prompt_tokens"], v["response"]["usage"]["completion_tokens"], FLASH)
               for k, v in files.load(RESPONSES).items()}
    return dict(summary=summaries, diagnostics=diagnostics, cases=all_cases, api_rmb=charges)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    stage = parser.add_mutually_exclusive_group()
    for mode in ("live", "fit", "download", "record"):
        stage.add_argument(f"--{mode}", action="store_true")
    stage.add_argument("--score", type=Path)
    args = parser.parse_args()
    cfg = files.load(PROTOCOL)
    if args.download:
        download(cfg)
    elif args.live or args.fit:
        freeze(cfg, Campus(FLASH) if args.live else None)
        print("Model and counterfactual receipt repairs frozen", flush=True)
    else:
        report = evaluate(cfg, freeze(cfg), policy.parse(files.load(args.score)) if args.score else None)
        condensed = {k: {n: v for n, v in row.items() if n != "trace"} for k, row in report["summary"].items()}
        if args.score:
            print(json.dumps(condensed, sort_keys=True), flush=True)
        else:
            files.save(OUT, report)
            files.save(SUMMARY, {"summary": condensed, "diagnostics": report["diagnostics"], "api_rmb": report["api_rmb"]})
            sources = tuple(study.philly.archive.RAW / e["file"] for e in files.load(MANIFEST)["assets"].values())
            paths = (OUT, SUMMARY, FIT, MANIFEST, RESPONSES, *sources, *(ROOT / k for k in registration()))
            stamps = {str(p.relative_to(ROOT)): files.sha(p.read_bytes()) for p in paths}
            if args.record:
                study.valuation.interventions.scope.recorded(SEAL, stamps)
            elif stamps != files.load(SEAL):
                raise ValueError("Receipt repair replay failed deterministic checks")
