"""Replay shared quote publication and corrections across prospectively frozen client cohorts."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from fractions import Fraction
from hashlib import sha256
from itertools import product

import vintage_fork_notice_routing as routing
import vintage_fork_shared_notice as cache

prior, policy, files = routing.first.prior, routing.policy, routing.files
study = prior.study
ROOT = prior.ROOT
PROTOCOL = prior.PROTOCOL.with_name("vintage_fork_shared_notice_protocol.json")
MANIFEST = prior.MANIFEST.with_name("vintage_fork_shared_notice_sources.json")
FIT = prior.FIT.with_name("vintage_fork_shared_notice_fit.json")
OUT = prior.OUT.with_name("vintage_fork_shared_notice.json.gz")
SUMMARY = prior.SUMMARY.with_name("vintage_fork_shared_notice_summary.json")
SEAL = prior.SEAL.with_name("vintage_fork_shared_notice_sha256.json")


def registration():
    entries = (PROTOCOL, routing.SEAL, ROOT / "vintage_fork_shared_notice.py", ROOT / "vintage_fork_shared_notice_experiment.py")
    return {str(p.relative_to(ROOT)): files.sha(p.read_bytes()) for p in entries}


def freeze():
    previous = files.load(routing.proof.FIT)
    gates = files.load(routing.OUT)["routes"]
    fallback = files.load(study.pilot.FIT)["models"]["late"]["tree"]
    selected = {"next": (0, "next_snapshot"), "duration": (2, "prolonged_outage")}
    programs = {}
    for label, (seed, name) in selected.items():
        tag = f"{seed}/executable_witness"
        if not previous["tests"][tag]["passed"][name]:
            raise ValueError("Receiver requires an already witnessed query program")
        observed = previous["groups"][f"{tag}/witnessed"]["trees"][name]
        programs[f"{label}_witness"] = observed
        programs[f"{label}_routed"] = routing.projected(gates[f"{tag}/{name}/metered_depth2"], fallback, observed)
    result = dict(registration=registration(), old=fallback, programs=programs)
    study.valuation.interventions.scope.recorded(FIT, result)
    return result


def download(spec):
    if files.load(FIT)["registration"] != registration():
        raise ValueError("Freeze the shared-receipt contract before requesting new workbooks")
    with ThreadPoolExecutor(max_workers=2) as pool:
        assets = dict(pool.map(study.philly.acquire, spec["receiver_workbooks"].items()))
    study.valuation.interventions.scope.recorded(MANIFEST, {"fit": files.sha(FIT.read_bytes()), "assets": assets})
    print(f"Pinned {len(assets)} independent workbooks after the shared-receipt freeze", flush=True)


def forks(books, layout, region_fee, seeds):
    age, parent = layout["dispatch_age"], study.pilot.operator()
    length = layout["lifetime"] + 1
    for source, editions in sorted(books.items()):
        for (wave, offset), demand, seed in product(enumerate(layout["offsets"]), study.market.cohort.DEMANDS, seeds):
            world = study.market.cohort.prepare_lifecycle(editions[offset:offset + length], demand, seed, "restrict")
            priced = study.audit.life.Lifecycle([replace(phase, block=region_fee) for phase in world.phases], world.initial, world.open_if_extended)
            name = f"{source}/{wave}/{demand}/{seed}"
            client = study.market.runtime.Client(name, offset, priced)
            start = study.learner.entry(client, age, parent, "ordinary")
            if start is None:
                continue
            observed = None
            effects = {}
            for tape in policy.TAPES:
                branch = study.audit.restrict_future(client, age, tape)
                stock, factual, alternative, _ = study.pilot.fixed_replays(branch, age, start, parent, "ordinary")
                obs = factual.fork, factual.cost, frozenset(factual.raw)
                if observed is not None and observed != obs:
                    raise ValueError("The changed contract modified evidence before the live fork")
                observed = obs
                effects[tape] = alternative - stock
            if observed[0] is not None:
                yield cache.Fork(name, source, priced.phases[age + 1].current_version, priced.phases[-1].current_version,
                                 seed % 2, observed[0], effects)


def chronology(forks_, tape, lag, seed):
    buckets = defaultdict(list)
    for fork in forks_:
        buckets[(fork.archive, fork.successor)].append(fork)
    other = {"cheap": "prolonged", "outage": "cheap", "prolonged": "cheap"}
    for key in sorted(buckets, key=lambda k: (k[1], k[0])):
        order = sorted(buckets[key], key=lambda item: sha256(f"{seed}/{item.client}".encode()).digest())
        totals = Counter(fork.entitlement for fork in order)
        seen = Counter()
        for fork in order:
            entitlement = fork.entitlement
            original = tape if entitlement == 0 else other[tape]
            position = seen[entitlement]
            seen[entitlement] += 1
            crossing = max(1, totals[entitlement] // 2)
            amended = lag >= 0 and position >= crossing
            delivered = lag >= 0 and position >= crossing + lag
            yield cache.Arrival(fork, other[original] if amended else original, int(amended), int(delivered))


def survey(arrivals, program, old, contract, quote_fee, stamp_fee, independent=None):
    totals = Counter()
    records = {}
    share = defaultdict(list)
    instrument = cache.Exchange(quote_fee, stamp_fee)
    desk = cache.Desk(contract, instrument)
    for event in arrivals:
        f = event.fork
        action = desk.decide(program, old, event)
        cash = action.quote_fee + action.stamp_fee
        op = action.action * f.deltas[event.tape]
        parent = policy.leaf(old, f.public) * f.deltas[event.tape]
        signed = op + cash - parent
        terminal = policy.leaf(program, f.public)
        quote = action.receipt
        wrong_scope = quote is not None and quote.authority_key != f.key(terminal["notice"])
        superseded = quote is not None and quote.revision != event.revision
        wrong_bit = quote is not None and quote.bit != policy.signal(event.tape, terminal["notice"])
        totals.update(cases=1, quote_fee=action.quote_fee, stamp_fee=action.stamp_fee, receipt_buys=int(action.quote_fee > 0),
                      ops_cost=op, net_vs_old=-signed, harmed_vs_old=int(signed > 0),
                      wrong_scope=int(wrong_scope), superseded=int(superseded), wrong_bit=int(wrong_bit))
        totals[action.path] += 1
        if quote is not None:
            share[quote.transaction].append(f.client)
        if independent is not None:
            before = independent[f.client]
            totals.update(changed_vs_independent=int(action.action != before["action"]),
                          harmful_action_vs_independent=int(op > before["ops"]),
                          regressed_total_vs_independent=int(op + cash > before["ops"] + before["cash"]),
                          saved_operations_vs_independent=before["ops"] - op, saved_fees_vs_independent=before["cash"] - cash)
        records[f.client] = {**asdict(action), "tape": event.tape, "revision": event.revision, "notified_revision": event.notified_revision,
                             "scope": [f.archive, f.successor, f.entitlement], "ops": op, "cash": cash, "old": parent,
                             "wrong_bit": bool(wrong_bit), "superseded": bool(superseded), "wrong_scope": bool(wrong_scope)}
    split = {k: Fraction(quote_fee, len(group)) for group in share.values() for k in group}
    if sum(split.values()) != totals["quote_fee"] or instrument.bills != totals["receipt_buys"]:
        raise ValueError("Pooling changed cash collection")
    totals["harmed_vs_old_pooled"] = sum(v["ops"] + v["stamp_fee"] + split.get(k, 0) > v["old"] for k, v in records.items())
    if independent is not None:
        lhs = sum(v["ops"] + v["cash"] for v in independent.values()) - sum(v["ops"] + v["cash"] for v in records.values())
        if lhs != totals["saved_operations_vs_independent"] + totals["saved_fees_vs_independent"]:
            raise ValueError("Fees and operation savings no longer add up to the paired ledger")
        totals["saved_total_vs_independent"] = lhs
    return dict(totals), records


def evaluate(spec, fit):
    m = files.load(MANIFEST)
    if m["fit"] != files.sha(FIT.read_bytes()) or set(m["assets"]) != set(spec["receiver_workbooks"]):
        raise ValueError("Receiver manifest does not match the frozen model and cache parameters")
    books = study.editions(m["assets"], spec["receiver_vintages"])
    layout = files.load(study.market.PROTOCOL)["arrival"]
    summary, traces = {}, {}
    for regime, price in spec["regimes"].items():
        cohort = tuple(forks(books, layout, price, spec["seeds"]))
        for tape, (timeline, lag), seed, (program, tree) in product(spec["counterfactual_schedules"], spec["versions"].items(),
                                                                  spec["ordering_seeds"], fit["programs"].items()):
            arrivals = tuple(chronology(cohort, tape, lag, seed))
            baseline = None
            for contract in cache.CONTRACTS:
                counts, trace = survey(arrivals, tree, fit["old"], contract, spec["quote_fee"], spec["stamp_fee"], baseline)
                if contract.name == "independent":
                    baseline = trace
                if contract.name == "checked_version" or timeline in ("stable", "prompt_notice") and contract.name == "versioned":
                    if counts.get("changed_vs_independent", 0) or counts["superseded"] or counts["wrong_scope"]:
                        raise ValueError("Valid versioned lookup changed the independently verified action")
                tag = f"{regime}/{tape}/{timeline}/{seed}/{program}/{contract.name}"
                summary[tag] = counts
                traces[tag] = trace
        print(f"Verified paid forks and shared decisions for {len(cohort)} receivers in {regime}", flush=True)
    return {"rollups": summary, "traces": traces}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    for mode in ("fit", "download", "record"):
        modes.add_argument(f"--{mode}", action="store_true")
    args = parser.parse_args()
    cfg = files.load(PROTOCOL)
    if args.download:
        download(cfg)
    else:
        frozen = freeze()
        if args.fit:
            print("Frozen existing model programs and the shared-receipt protocol", flush=True)
        else:
            results = evaluate(cfg, frozen)
            files.save(OUT, results)
            files.save(SUMMARY, results["rollups"])
            paths = (FIT, OUT, SUMMARY, MANIFEST, *(ROOT / p for p in registration()),
                     *(study.philly.archive.RAW / a["file"] for a in files.load(MANIFEST)["assets"].values()))
            signatures = {str(p.relative_to(ROOT)): files.sha(p.read_bytes()) for p in paths}
            if args.record:
                study.valuation.interventions.scope.recorded(SEAL, signatures)
            elif signatures != files.load(SEAL):
                raise ValueError("Shared receipt experiment did not reproduce")
