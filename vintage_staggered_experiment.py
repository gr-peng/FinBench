"""Transfer operational evidence between staggered clients of previously unused archive series."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from itertools import product

import vintage_intervention_experiment as interventions
import vintage_intervention_philadelphia as philly
import vintage_lifecycle_engine as life
import vintage_online_rollback_experiment as previous
import vintage_staggered as runtime

cohort = interventions.cohort
files = interventions.files
PROTOCOL = interventions.PROTOCOL.with_name("vintage_staggered_protocol.json")
MANIFEST = PROTOCOL.with_name("vintage_staggered_sources.json")
OUT = cohort.writers.OUT / "vintage_staggered.json.gz"
SUMMARY = cohort.writers.OUT / "vintage_staggered_summary.json"
SEAL = cohort.writers.OUT / "vintage_staggered_sha256.json"


def binding():
    root = cohort.writers.ROOT
    return {"protocol": files.sha(PROTOCOL.read_bytes()), "prior": files.sha(previous.SEAL.read_bytes()),
            **{f: files.sha((root / f).read_bytes()) for f in ("vintage_staggered.py", "vintage_staggered_experiment.py")}}


def download(spec):
    expected = binding()
    with ThreadPoolExecutor(max_workers=2) as pool:
        assets = dict(pool.map(philly.acquire, spec["workbooks"].items()))
    interventions.scope.recorded(MANIFEST, {"binding": expected, "assets": assets})
    print(f"Pinned {len(assets)} new series after freezing the staggered rollout", flush=True)


def archives(spec):
    manifest = files.load(MANIFEST)
    current = binding()
    # The immutable workbook manifest retains the implementation hashes from retrieval.
    # A replay of the registered controls independently checks the current implementation.
    if any(manifest["binding"][k] != current[k] for k in ("protocol", "prior")):
        raise ValueError("The held workbooks require the pre-registered source and policy contract")
    return {name: list(philly.editions(name, row, spec["vintages"])) for name, row in manifest["assets"].items()}


def clients(editions, plan, market):
    limit = plan["lifetime"]
    age = plan["dispatch_age"]
    for name, published in editions.items():
        for (wave, offset), demand, seed, tariff in product(enumerate(plan["offsets"]), cohort.DEMANDS,
                                                            cohort.data.SEEDS, cohort.CONTRACTS):
            window = published[offset:offset + limit + 1]
            world = cohort.prepare_lifecycle(window, demand, seed, tariff)
            if market == "unannounced_outage" and wave >= 2:
                parts = list(world.phases)
                parts[age + 1] = replace(parts[age + 1], price=0)
                world = life.Lifecycle(parts, world.initial, world.open_if_extended)
            key = f"{name}/w{wave}/{demand}/{seed}/{tariff}"
            yield key, runtime.Client(key, offset, world)


def oracle_cost(client, age, parent, regime):
    w = client.world
    prefix, raw = 0, w.start
    for i in range(age):
        a, _, _ = interventions.parent_action(w, i, raw, parent, regime)
        effect = w.transition(i, raw, a)
        prefix += effect.cash
        raw = effect.observed
    before, legal, view = interventions.parent_action(w, age, raw, parent, regime)
    _, proposal = runtime.alternative(view, before)
    budgets = []
    for action in {before, proposal} & set(legal):
        step = w.transition(age, raw, action)
        cash, future = prefix + step.cash, step.observed
        for i in range(age + 1, len(w.phases)):
            a, _, _ = interventions.parent_action(w, i, future, parent, regime)
            out = w.transition(i, future, a)
            cash += out.cash
            future = out.observed
        budgets.append(cash)
    return min(budgets)


def evaluate(spec, editions):
    selected = files.load(cohort.FROZEN)["fitted"]
    parent = dict(cohort.candidates())[selected]
    outcomes, metrics = {}, {}
    caps = spec["conditions"]
    rules = {"incumbent": ("baseline", "decision", 0), "all": ("always", "decision", 0),
             "shadow": ("shadow", "decision", caps["audit_cap"]),
             "canary": ("canary", "decision", caps["audit_cap"]),
             "same_allowance_random": ("matched", "decision", caps["audit_cap"]),
             "quote": ("quote", "decision", caps["audit_cap"]),
             "quote_no_fee": ("quote", "decision", 0),
             "shadow_no_fee": ("shadow", "decision", 0),
             "quote_random_audit": ("quote", "random", caps["audit_cap"]),
             "exact_delayed_shadow": ("shadow", "oracle", 0)}
    for market in caps["markets"]:
        paths = dict(clients(editions, spec["arrival"], market))
        for regime in caps["regimes"]:
            runs = {name: runtime.run(paths, parent, regime, spec, allocation, method, cap)
                    for name, (allocation, method, cap) in rules.items()}
            reference = runs["incumbent"]["billing"]
            original = sum(reference.values())
            best = sum(oracle_cost(c, spec["arrival"]["dispatch_age"], parent, regime) for c in paths.values())
            for name, result in runs.items():
                paid = sum(result["billing"].values())
                if paid < best:
                    raise ValueError("A deployment fell outside its registered action set")
                tag = f"{market}/{regime}/{name}"
                metrics[tag] = {"clients": len(paths), "original": original, "operations": paid,
                                "audit": result["audit"], "net": original - paid - result["audit"], "oracle": best,
                                "wins": sum(fee < reference[k] for k, fee in result["billing"].items()),
                                "losses": sum(fee > reference[k] for k, fee in result["billing"].items()),
                                **result["effects"]}
                outcomes[tag] = result
            print(f"Verified {len(runs)} rollout policies on {len(paths)} clients in {market}/{regime}", flush=True)
    return {"metrics": metrics, "traces": outcomes}


def fingerprints():
    root = cohort.writers.ROOT
    assets = files.load(MANIFEST)["assets"]
    originals = [PROTOCOL, MANIFEST, OUT, SUMMARY, previous.SEAL, root / "vintage_staggered.py",
                 root / "vintage_staggered_experiment.py", *(philly.archive.RAW / p["file"] for p in assets.values())]
    return {str(p.relative_to(root)): files.sha(p.read_bytes()) for p in originals}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--download", action="store_true")
    mode.add_argument("--record", action="store_true")
    args = cli.parse_args()
    protocol = files.load(PROTOCOL)
    if args.download:
        download(protocol)
    else:
        result = evaluate(protocol, archives(protocol))
        files.save(OUT, result)
        files.save(SUMMARY, result["metrics"])
        if args.record:
            interventions.scope.recorded(SEAL, fingerprints())
        elif files.load(SEAL) != fingerprints():
            raise ValueError("Staggered replay differs from the frozen receiver outcome")
