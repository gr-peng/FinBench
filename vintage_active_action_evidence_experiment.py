"""Freeze online witness selectors and replay them on new pricing archives."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from decimal import Decimal
from functools import partial
from itertools import product
import json
from random import Random

from campus_api import Campus, FLASH, cost
import vintage_active_action_evidence as sim
import vintage_joint_receipt_commit_experiment as parent


files, ROOT, record, archive = parent.files, parent.ROOT, parent.record, parent.archive
PROTOCOL = parent.PROTOCOL.with_name("vintage_active_action_evidence_protocol.json")
FIT = parent.FIT.with_name("vintage_active_action_evidence_fit.json")
MANIFEST = parent.MANIFEST.with_name("vintage_active_action_evidence_sources.json")
RESPONSES = parent.RESPONSES.with_name("vintage_active_action_evidence_responses.json")
SUMMARY = parent.SUMMARY.with_name("vintage_active_action_evidence_summary.json")
TRACE = parent.TRACE.with_name("vintage_active_action_evidence_traces.json.gz")
SEAL = parent.SEAL.with_name("vintage_active_action_evidence_sha256.json")


def registration():
    paths = (PROTOCOL, parent.REPLAY_SEAL, *(ROOT / name for name in (
        "vintage_active_action_evidence.py", "vintage_active_action_evidence_experiment.py")))
    return {str(p.relative_to(ROOT)): files.sha(p.read_bytes()) for p in paths}


def threshold(rule, width):
    return {"any": 1, "majority": width // 2 + 1, "all": width}[rule]


def planner(cfg, cached, risk, count, correlated):
    return sim.Planner(cached, risk, count, cfg["fees"], cfg["common_events"], correlated=correlated)


def development(cfg, incumbent):
    recipes = dict.fromkeys(("near", "likely", "approve", "deny"), (0, 35, 60, 101))
    candidates = [sim.Rule(target, p) for target, levels in recipes.items() for p in levels]
    if incumbent not in candidates:
        candidates.append(incumbent)
    totals = {rule: Counter() for rule in candidates}
    for raw in ((1, 0, 1, 0), (1, 1, 1, 0), (0, 0, 1, 0)):
        for k, budget in product((1, 3, 4), (6, 12)):
            plan = planner(cfg, tuple(map(bool, raw)), (0, 1, 0, 1), k, True)
            for rule in candidates:
                packed = partial(plan.typed, rule=rule)
                for world, weight in plan.prior.items():
                    output = sim.execute(plan, world, budget, packed)
                    for key in ("objective", "verified", "fees"):
                        totals[rule][key] += weight * output[key]
    by_rank = sorted(totals, key=lambda r: (totals[r]["objective"], r.target, r.stamp_min))
    shortlisted = dict.fromkeys((*by_rank[:5], incumbent))
    cases = [dict(rule=asdict(rule), **{k: round(v / 18, 6) for k, v in totals[rule].items()}) for rule in shortlisted]
    return cases


def parse_model(row):
    text = (row["text"] or "").strip()
    if text.startswith("```json\n") and text.endswith("```"):
        text = text[8:-3].strip()
    try:
        return sim.parse(json.loads(text))
    except (ValueError, TypeError):
        return None


def ask(replies, name, prompt, client):
    if name not in replies:
        if client is None:
            raise ValueError(f"Missing archived active evidence response {name}")
        replies[name] = dict(prompt=prompt, response=client.complete(prompt, f"vintage-active-action-evidence/{name}", limit=190))
        files.save(RESPONSES, replies)
        print(f"Archived active evidence response {name}", flush=True)
    if replies[name]["prompt"] != prompt:
        raise ValueError("The archived evidence policy differs from its public task")
    return parse_model(replies[name]["response"])


def freeze(cfg, client=None):
    replies = files.load(RESPONSES) if RESPONSES.exists() else {}
    prompt = (
        "Design an online policy for buying a sufficient decision witness for a simulated payment threshold. "
        "You receive cached votes and age markers. A stamp costs 1 and confirms whether the identity still matches. "
        "A failed stamp does not tell the current vote. A quote costs 4 and returns a current receipt and the match flag. "
        "A cheap stamp can be retried after a new job, never twice on the same receipt in one job. "
        "Only paid evidence can certify an action. No decision incurs an objective penalty of 18. Committing evidence costs 1. "
        "A common maintenance state produces correlated stale receipts. The harness updates the declared shared belief after each observation. "
        "Your program sets target to near (the side requiring fewer current proofs, ties deny), likely (Bayes most likely decision), "
        "approve, or deny. It ranks options for obtaining the target vote per paid unit. "
        "Set stamp_min to a match probability percentage from 0 to 101. When both actions are affordable, "
        "a receipt below stamp_min gets a full quote; one at or above gets a stamp. An already stale receipt can only be quoted. "
        "An unaffordable full quote leaves a stamp as the only allowable option where no stamp has failed. "
        "Optimize acquisition cost plus failure penalty across both tight and loose budgets. Return a single JSON object with target, stamp_min."
    )
    first = ask(replies, "initial", prompt, client)
    init = first or sim.Rule("near", 60)
    panel = development(cfg, init)
    repair = ask(replies, "repair", prompt + " Compare these synthetic counterfactual acquisition results and revise the rule. "
                 + json.dumps(dict(incumbent=asdict(init), comparison=panel), sort_keys=True, separators=(",", ":")), client)
    best = sim.parse(panel[0]["rule"])
    compiled = dict(registration=registration(), programs={"deepseek_initial": asdict(init),
                    "deepseek_repaired": asdict(repair or init), "synthetic_search": asdict(best)},
                    synthetic_development=panel, parsed=dict(initial=first is not None, repair=repair is not None),
                    transcript=files.sha(RESPONSES.read_bytes()))
    record(FIT, compiled)
    return compiled


def download(cfg):
    if files.load(FIT)["registration"] != registration():
        raise ValueError("Freeze the acquisition programs before retrieving the two held workbooks")
    with ThreadPoolExecutor(max_workers=2) as pool:
        assets = dict(pool.map(archive.philly.acquire, cfg["workbooks"].items()))
    record(MANIFEST, dict(fit=files.sha(FIT.read_bytes()), assets=assets))
    print(f"Pinned {len(assets)} held acquisition workbooks", flush=True)


def job(books, edition, width, seed, profile, cfg):
    rng = Random(seed + edition * 31457)
    slots = [(code, age) for code in sorted(books) for age in range(width // len(books))]
    selected = []
    for code, age in slots:
        snapshots = books[code]
        older = snapshots[max(0, edition - age - 1)].series[code]
        later = snapshots[edition].series[code]
        eligible = sorted(older.keys() & later.keys())[-12:]
        reference = rng.choice([p for p in eligible if (code, p) not in selected])
        selected.append((code, reference))
    metadata, quotes, actual = [], [], []
    withdraw_all = profile == "cohort_revocation" and (edition + seed) % cfg["cohort_revocation_fraction"] == 0
    revision = Decimal(cfg["minimum_revision_points"])
    offsets = (Decimal("0.12"), Decimal("0"), Decimal("-0.12"))
    for i, ((code, level), (_, reference)) in enumerate(zip(slots, selected, strict=True)):
        snapshots = books[code]
        old = snapshots[max(0, edition - level - 1)].series[code][reference]
        new = snapshots[edition].series[code][reference]
        floor = old.value + offsets[(edition + seed + i) % len(offsets)]
        cached = old.value >= floor
        changed = withdraw_all or abs(new.value - old.value) > revision
        report = sim.MATCH if not changed else sim.YES if new.value >= floor else sim.NO
        quotes.append(cached)
        actual.append(report)
        metadata.append(dict(series=code, quarter=reference, risk=level, cells=[old.location, new.location],
                             growth_points=[str(old.value), str(new.value)], floor=str(floor)))
    return tuple(quotes), tuple(m["risk"] for m in metadata), tuple(actual), metadata


def replay(cfg, fitted):
    acquired = files.load(MANIFEST)
    if acquired["fit"] != files.sha(FIT.read_bytes()) or set(acquired["assets"]) != set(cfg["workbooks"]):
        raise ValueError("Held workbooks are detached from frozen selectors")
    vintages = files.load(parent.prior.prior.PROTOCOL)["receiver_vintages"]
    books = archive.editions(acquired["assets"], vintages)
    submitted = {name: sim.parse(v) for name, v in fitted["programs"].items()}
    totals, cases, samples, plans = {}, {}, {}, {}
    for (width_str, budgets), gate, profile, seed in product(cfg["budgets"].items(), cfg["thresholds"], cfg["profiles"], cfg["seeds"]):
        width = int(width_str)
        count = threshold(gate, width)
        for budget in budgets:
            key = f"{width}/{gate}/{profile}/{budget}/{seed}"
            totals[key], cases[key] = {}, []
            for edition in range(1, len(vintages)):
                cached, risk, world, lineage = job(books, edition, width, seed, profile, cfg)
                digest = cached, risk, count
                if digest not in plans:
                    plans[digest] = tuple(planner(cfg, cached, risk, count, correlate) for correlate in (True, False))
                shared, independent = plans[digest]
                strategies = {
                    "fixed_stamp": partial(sim.fixed, shared, use_stamp=True),
                    "fixed_quote": partial(sim.fixed, shared, use_stamp=False),
                    "certificate_greedy": shared.greedy,
                    "independent_exact": independent.exact,
                    "shared_exact": shared.exact,
                } | {name: partial(shared.typed, rule=rule) for name, rule in submitted.items()}
                price_floor = shared.hindsight(world, budget)
                per_method = {}
                traces = {}
                for name, selector in strategies.items():
                    r = sim.execute(shared, world, budget, selector)
                    history = r.pop("history")
                    traces[name] = history
                    r["hindsight_gap"] = r["objective"] - price_floor
                    if r["hindsight_gap"] < 0:
                        raise ValueError("A valid planner beat the omniscient certificate cost")
                    per_method[name] = r
                    totals[key].setdefault(name, Counter()).update({k: v for k, v in r.items() if k != "evidence"})
                totals[key].setdefault("hindsight", Counter()).update(objective=price_floor)
                cases[key].append(dict(vintage=vintages[edition], cached=list(cached), world=list(world),
                                       receipts=lineage, per_method=per_method))
                if edition == 1:
                    samples[key] = dict(cached=list(cached), world=list(world), history=traces)
    fees = {name: cost(r["response"]["usage"]["prompt_tokens"], r["response"]["usage"]["completion_tokens"], FLASH)
            for name, r in files.load(RESPONSES).items()}
    return dict(grouped=totals, detail=cases, policies=fitted["programs"], api_rmb=fees), samples


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group()
    for mode in ("live", "fit", "download", "record"):
        actions.add_argument(f"--{mode}", action="store_true")
    args = parser.parse_args()
    cfg = files.load(PROTOCOL)
    if args.live or args.fit:
        freeze(cfg, Campus(FLASH) if args.live else None)
    elif args.download:
        download(cfg)
    else:
        result, samples = replay(cfg, freeze(cfg))
        record(SUMMARY, result)
        record(TRACE, samples)
        assets = tuple(archive.philly.archive.RAW / row["file"] for row in files.load(MANIFEST)["assets"].values())
        paths = (FIT, RESPONSES, SUMMARY, TRACE, MANIFEST, *assets, *(ROOT / k for k in registration()))
        signed = {str(p.relative_to(ROOT)): files.sha(p.read_bytes()) for p in paths}
        if args.record:
            record(SEAL, signed)
        elif signed != files.load(SEAL):
            raise ValueError("Active evidence replay diverged from the frozen scored panel")
        print(f"Verified {sum(map(len, result['detail'].values()))} paid acquisition trajectories", flush=True)
