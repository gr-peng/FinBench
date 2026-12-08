"""Freeze lease policies, then replay authority and billing on held archive revisions."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from itertools import product
import json
from random import Random

from campus_api import Campus, FLASH, cost
import vintage_fork_receipt_epochs_experiment as prior
import vintage_fork_receipt_lease as sim


ROOT, files = prior.ROOT, prior.files
PROTOCOL = prior.PROTOCOL.with_name("vintage_fork_receipt_lease_protocol.json")
FIT = prior.FIT.with_name("vintage_fork_receipt_lease_fit.json")
MANIFEST = prior.MANIFEST.with_name("vintage_fork_receipt_lease_sources.json")
RESPONSES = prior.RESPONSES.with_name("vintage_fork_receipt_lease_responses.json")
SUMMARY = prior.SUMMARY.with_name("vintage_fork_receipt_lease_summary.json")
TRACE = prior.TRACE.with_name("vintage_fork_receipt_lease_traces.json.gz")
SEAL = prior.SEAL.with_name("vintage_fork_receipt_lease_sha256.json")


def registration():
    paths = (PROTOCOL, prior.SEAL, *(ROOT / name for name in (
        "vintage_fork_receipt_lease.py", "vintage_fork_receipt_lease_experiment.py")))
    return {str(p.relative_to(ROOT)): files.sha(p.read_bytes()) for p in paths}


def by_edition(items):
    rows = defaultdict(list)
    for row in items:
        rows[row.request.edition].append(row)
    return rows


def windowed(base, code, periods, values, changes, profile, seed, traffic):
    generator = prior.generator
    current = by_edition(generator(base, code, periods, values, changes, "purchase_only", seed))
    past = {}
    for change in changes:
        edition = change[0]
        old = [row for row in changes if row[0] < edition]
        past[edition] = by_edition(generator(base, code, periods, values[:edition + 1], old, "purchase_only", seed))[edition]
    contracts = tuple(prior.contract_tape(base, changes, len(values)))
    randomizer = Random(f"lease/requests/{seed}")
    for edition, rows in current.items():
        half = len(rows) // 2
        before, after = past.get(edition, rows)[:half], rows[half:]
        old_contract = contracts[edition - 1] if edition in past else contracts[edition]
        for i, (turn, contract) in enumerate(((before, old_contract), (after, contracts[edition]))):
            density_changes = len(current) // 3 <= edition < 2 * len(current) // 3
            thin = profile == "sparse" or profile == "shifted" and density_changes
            keep = (set(randomizer.sample(range(len(turn)), max(1, len(turn) // traffic["thin_factor"])))
                    if thin else set(range(len(turn))))
            repetitions = traffic["burst_repeats"] if profile == "burst" else 1
            for _ in range(repetitions):
                for loc, order in enumerate(turn):
                    if loc in keep:
                        yield sim.Visit(order, 2 * edition + i, contract.fields[order.request.notice])


def parse_model(reply, profiles):
    content = (reply["text"] or "").strip()
    if content.startswith("```json\n") and content.endswith("```"):
        content = content[8:-3].strip()
    try:
        x = json.loads(content)
        if isinstance(x, dict) and set(x) == set(profiles) and all(v in sim.STRATEGIES for v in x.values()):
            return x
    except (ValueError, TypeError):
        pass
    return None


def ask(client, replies, stage, prompt, profiles):
    if stage not in replies:
        if client is None:
            raise ValueError(f"Archived lease policy response {stage} is missing")
        replies[stage] = dict(prompt=prompt, response=client.complete(prompt, f"vintage-fork-receipt-lease/{stage}", limit=200))
        files.save(RESPONSES, replies)
        print(f"Archived lease policy response {stage}", flush=True)
    if replies[stage]["prompt"] != prompt:
        raise ValueError("The archived model received a different lease comparison")
    return parse_model(replies[stage]["response"], profiles)


def develop(cfg, base):
    synthetic = [(Decimal(i) / 4, Decimal(-i) / 5) for i in range(21)]
    small = {}
    for p in cfg["traffic"]:
        tape = tuple(windowed(base, "dev", (1, 2), synthetic, base["contract_paths"]["mixed"], p, 404, cfg))
        small[p] = {strategy: sim.settle_stream(tape, strategy, cfg["fees"], base["cache_capacity_per_notice"])[0]["fees"]
                    for strategy in sim.STRATEGIES}
    return small


def freeze(cfg, client=None):
    replies = files.load(RESPONSES) if RESPONSES.exists() else {}
    base = files.load(prior.PROTOCOL)
    prompt = (
        "Choose one online strategy for each public traffic forecast in a financial receipt cache. "
        "All options verify safety. Invalid cached receipts are replaced for 4. Valid conditional checkout costs 1. "
        "A lease costs 3 and fixes receipt scope, revision and validity through the current window. "
        "Its later valid hits are free. The authority rejects an unsupported cache-key projection. "
        "Dense predicts regular demand, sparse predicts few repeat hits, shifted predicts periods of thinning with unknown realized arrivals, "
        "and burst predicts strong repeated batches within one window. "
        "Strategies: conditional always rents, buy_first attempts a lease on the first qualifying hit, "
        "break_even first pays two valid hits per projected key in each window, history leases when previous-window activity minus rents already paid exceeds price. "
        "Minimize total fee over each forecast. A forecast is a prior, and no future realized requests are visible. "
        "Return only JSON mapping dense, sparse, shifted, burst to one of these four strategies."
    )
    initials = ask(client, replies, "initial", prompt, cfg["traffic"])
    dev = develop(cfg, base)
    revised = ask(client, replies, "repair", prompt + " Reconsider given the synthetic development checkouts. "
                  + json.dumps(dict(initial=initials, checkout_fees=dev), sort_keys=True, separators=(",", ":")), cfg["traffic"])
    fitted = dict(registration=registration(), initial=initials, repaired=revised, development=dev,
                  transcript=files.sha(RESPONSES.read_bytes()))
    prior.prior.record(FIT, fitted)
    return fitted


def download(cfg):
    if files.load(FIT)["registration"] != registration():
        raise ValueError("The lease policies must be frozen before acquiring the held files")
    with ThreadPoolExecutor(max_workers=2) as pool:
        assets = dict(pool.map(prior.prior.study.first.study.philly.acquire, cfg["receiver_workbooks"].items()))
    prior.prior.record(MANIFEST, dict(fit=files.sha(FIT.read_bytes()), assets=assets))
    print(f"Pinned {len(assets)} unused lease evaluation workbooks", flush=True)


def methods(fitted, profile):
    plan = {mode: (mode, {}) for mode in (*sim.STRATEGIES, "credit")}
    initial = (fitted["initial"] or {}).get(profile, "conditional")
    repair = (fitted["repaired"] or {}).get(profile, initial)
    return plan | {
        "scope_checked_proposal": ("buy_first", {"aggressive": True}),
        "point_check_only": ("buy_first", {"check_scope": False, "aggressive": True}),
        "release_deadline_only": ("buy_first", {"release_deadline": True}),
        "deepseek_initial": (initial, {}),
        "deepseek_repaired": (repair, {}),
    }


def replay(cfg, fitted):
    sources = files.load(MANIFEST)
    if sources["fit"] != files.sha(FIT.read_bytes()) or set(sources["assets"]) != set(cfg["receiver_workbooks"]):
        raise ValueError("The financial replay is detached from the frozen lease study")
    base = files.load(prior.PROTOCOL)
    books = prior.prior.study.first.study.editions(sources["assets"], base["receiver_vintages"])
    report, traces = {}, {}
    primary = cfg["fees"]["lease"]
    for code, releases in books.items():
        periods, values = prior.observations(releases, code, base["periods_per_series"])
        for path, profile, seed in product(cfg["contract_paths"], cfg["traffic"], cfg["seeds"]):
            visits = tuple(windowed(base, code, periods, values, base["contract_paths"][path],
                                   profile, seed, cfg))
            for price in (primary, *cfg["lease_fee_sensitivity"]):
                fees = cfg["fees"] | {"lease": price}
                key = f"{price}/{path}/{profile}/{code}/{seed}"
                report[key] = {}
                evaluated = {}
                for name, (strategy, kwargs) in methods(fitted, profile).items():
                    arm = strategy, tuple(sorted(kwargs.items()))
                    if arm not in evaluated:
                        evaluated[arm] = sim.settle_stream(visits, strategy, fees, base["cache_capacity_per_notice"], **kwargs)
                    result, trace = evaluated[arm]
                    if name not in ("point_check_only", "release_deadline_only") and any(
                        result[k] for k in ("wrong_scope", "wrong_epoch", "stale", "wrong_action")
                    ):
                        raise ValueError(f"False reuse under a valid lease on {key}/{name}")
                    report[key][name] = result
                    if price == primary and path == "mixed" and profile == "dense":
                        traces[f"{key}/{name}"] = trace
    payments = {stage: cost(r["response"]["usage"]["prompt_tokens"], r["response"]["usage"]["completion_tokens"], FLASH)
                for stage, r in files.load(RESPONSES).items()}
    proof = {str(price): [sim.option_frontier(i, price, cfg["fees"]["stamp"]) for i in range(13)]
             for price in (primary, *cfg["lease_fee_sensitivity"])}
    return dict(deployment=report, frontiers=proof, programs=fitted, api_rmb=payments), traces


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    exclusive = parser.add_mutually_exclusive_group()
    for action in ("live", "fit", "download", "record"):
        exclusive.add_argument(f"--{action}", action="store_true")
    args = parser.parse_args()
    cfg = files.load(PROTOCOL)
    if args.live or args.fit:
        freeze(cfg, Campus(FLASH) if args.live else None)
    elif args.download:
        download(cfg)
    else:
        summary, trace = replay(cfg, freeze(cfg))
        prior.prior.record(SUMMARY, summary)
        prior.prior.record(TRACE, trace)
        assets = tuple(prior.prior.study.first.study.philly.archive.RAW / v["file"]
                       for v in files.load(MANIFEST)["assets"].values())
        signed = (FIT, RESPONSES, MANIFEST, SUMMARY, TRACE, *assets, *(ROOT / k for k in registration()))
        signatures = {str(p.relative_to(ROOT)): files.sha(p.read_bytes()) for p in signed}
        if args.record:
            prior.prior.record(SEAL, signatures)
        elif signatures != files.load(SEAL):
            raise ValueError("The receipt lease replay diverged from the frozen calculation")
        print(f"Verified {len(summary['deployment'])} lease trajectories", flush=True)
