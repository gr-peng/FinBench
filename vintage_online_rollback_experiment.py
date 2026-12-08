"""Run stateful rollout and rollback across 12 public vintage transitions."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product

import vintage_intervention_experiment as study
import vintage_intervention_philadelphia as philly
import vintage_intervention_receipts_experiment as previous
import vintage_lifecycle_engine as life
import vintage_online_rollback as rollout

files = study.files
PROTOCOL = study.PROTOCOL.with_name("vintage_online_rollback_protocol.json")
MANIFEST = PROTOCOL.with_name("vintage_online_rollback_sources.json")
OUT = study.cohort.writers.OUT / "vintage_online_rollback.json.gz"
SUMMARY = study.cohort.writers.OUT / "vintage_online_rollback_summary.json"
SEAL = study.cohort.writers.OUT / "vintage_online_rollback_sha256.json"


def fixed():
    earlier = files.load(previous.FROZEN)["results"]["decision/576/shared"]["decisions"]
    present = {key: value for key, value in earlier.items() if value >= 0}
    if present != {"160/low": 0}:
        raise ValueError("The protocol depends on the exact frozen warm-region edit")
    return present


def download(spec):
    frozen = fixed()
    with ThreadPoolExecutor(max_workers=2) as pool:
        assets = dict(pool.map(philly.acquire, spec["workbooks"].items()))
    manifest = {"assets": assets, "scope": frozen, "contract": files.sha(PROTOCOL.read_bytes()),
                "prior_fit": files.sha(previous.FROZEN.read_bytes())}
    study.scope.recorded(MANIFEST, manifest)
    print(f"Pinned {len(assets)} unseen workbooks after registering rollout choices")


def setup(spec):
    manifest = files.load(MANIFEST)
    if (manifest["scope"] != fixed() or manifest["prior_fit"] != files.sha(previous.FROZEN.read_bytes())
            or manifest["contract"] != files.sha(PROTOCOL.read_bytes())):
        raise ValueError("The receiver was prepared under a different rollout contract")
    return {s: list(philly.editions(s, item, spec["vintages"])) for s, item in manifest["assets"].items()}


def lifecycles(archives, case):
    cohort = study.cohort
    new_tariff = {"cheap": "steady", "steady": "cheap", "restrict": "relief", "relief": "restrict"}
    demands = list(cohort.DEMANDS)
    new_demand = dict(zip(demands, demands[1:] + demands[:1], strict=True))
    for source, arcs in archives.items():
        for load, seed, tariff in product(demands, cohort.data.SEEDS, cohort.CONTRACTS):
            first = cohort.prepare_lifecycle(arcs[:7], load, seed, tariff)
            second_load = new_demand[load] if case == "shifted" else load
            second_tariff = new_tariff[tariff] if case == "shifted" else tariff
            second = cohort.prepare_lifecycle(arcs[6:], second_load, seed, second_tariff)
            yield f"{source}/{load}/{seed}/{tariff}", life.Lifecycle(
                (*first.phases, *second.phases), first.initial, second.open_if_extended,
            )


def treatments(spec):
    arm = rollout.Arm
    ret = {"parent": arm("baseline"), "static_all": arm("always"), "static_known": arm("known"),
           "canary_only": arm("canary"), "scoped_full": arm("scoped", "full"),
           "scoped_billing": arm("scoped"), "global_billing": arm("global"),
           "single_release_full": arm("scoped", "full", one_release=True),
           "scoped_exact_reference": arm("scoped", method="oracle")}
    for cap in filter(None, spec["round_budgets"]):
        ret[f"active/{cap}"] = arm("scoped", cap=cap)
        ret[f"random/{cap}"] = arm("scoped", method="random", cap=cap)
        ret[f"isolated/{cap}"] = arm("scoped", cap=cap, public_pool=False)
        ret[f"global/{cap}"] = arm("global", cap=cap)
    return ret


def evaluate(spec, editions):
    config = spec["runtime"]
    parent = dict(study.cohort.candidates())[files.load(study.cohort.FROZEN)["fitted"]]
    joint, summary = {}, {}
    for market in ("stable", "shifted"):
        paths = dict(lifecycles(editions, market))
        for tools in ("ordinary", "limited_index"):
            methods = {k: rollout.run(paths, parent, fixed(), tools, config, arm)
                       for k, arm in treatments(config).items()}
            rest = methods["parent"]["cash"]
            initial = sum(rest.values())
            for name, data in methods.items():
                cost = sum(data["cash"].values())
                events = [(a.get(g, "trial"), b.get(g, "trial")) for step in data["updates"]
                          for a, b in ((step["previous"], step["next"]),) for g in set(a) | set(b)]
                tag = f"{market}/{tools}/{name}"
                summary[tag] = {"parent": initial, "operations": cost, "audit": data["audit"],
                                "net": initial - cost - data["audit"], "edits": data["applied"],
                                "wins": sum(p < rest[k] for k, p in data["cash"].items()),
                                "losses": sum(p > rest[k] for k, p in data["cash"].items()),
                                "rollbacks": sum(a != "off" and b == "off" for a, b in events),
                                "reentries": events.count(("off", "on")), **data["local_effects"]}
                joint[tag] = data
            print(f"Ran {len(methods)} policies on {market}/{tools}", flush=True)
    return {"metrics": summary, "traces": joint}


def fingerprints():
    home = study.cohort.writers.ROOT
    assets = files.load(MANIFEST)["assets"]
    inputs = [PROTOCOL, MANIFEST, OUT, SUMMARY, previous.SEAL, home / "vintage_online_rollback.py",
              home / "vintage_online_rollback_experiment.py", *(philly.archive.RAW / a["file"] for a in assets.values())]
    return {str(p.relative_to(home)): files.sha(p.read_bytes()) for p in inputs}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--download", action="store_true")
    mode.add_argument("--record", action="store_true")
    args = parser.parse_args()
    settings = files.load(PROTOCOL)
    if args.download:
        download(settings)
    else:
        answer = evaluate(settings, setup(settings))
        files.save(OUT, answer)
        files.save(SUMMARY, answer["metrics"])
        if args.record:
            study.scope.recorded(SEAL, fingerprints())
        elif files.load(SEAL) != fingerprints():
            raise ValueError("Causal rollout replay differs from its pinned scores")
