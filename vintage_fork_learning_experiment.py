"""Fit a late acquisition rule on four archived series, then acquire two untouched workbooks."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import product

import vintage_fork_learning as learning
import vintage_intervention_experiment as interventions
import vintage_intervention_philadelphia as philly
import vintage_online_rollback_experiment as investing
import vintage_staggered_diagnostics as grade
import vintage_staggered_experiment as market
import vintage_staggered_prefix as previous

cohort = market.cohort
files = market.files
PROTOCOL = market.PROTOCOL.with_name("vintage_fork_learning_protocol.json")
MANIFEST = PROTOCOL.with_name("vintage_fork_learning_receiver_sources.json")
FIT = cohort.writers.OUT / "vintage_fork_learning_fit.json"
OUT = cohort.writers.OUT / "vintage_fork_learning.json.gz"
SUMMARY = cohort.writers.OUT / "vintage_fork_learning_summary.json"
SEAL = cohort.writers.OUT / "vintage_fork_learning_sha256.json"


def proposal_files():
    root = cohort.writers.ROOT
    return PROTOCOL, root / "vintage_fork_learning.py", root / "vintage_fork_learning_experiment.py"


def validate_hashes():
    root = cohort.writers.ROOT
    return {str(p.relative_to(root)): files.sha(p.read_bytes()) for p in (*proposal_files(), previous.SEAL)}


def operator():
    return dict(cohort.candidates())[files.load(cohort.FROZEN)["fitted"]]


def developmental_assets():
    return {**files.load(philly.MANIFEST)["assets"], **files.load(investing.MANIFEST)["assets"]}


def fixed_replays(client, age, start, parent, regime):
    base, stock = learning.execute(client, age, start, parent, regime, 0, "late", None)
    edited, edited_stage = learning.execute(client, age, start, parent, regime, 1, "late", None)
    for action, total, actor in ((3, base, stock), (0, edited, edited_stage)):
        value = grade.after_dispatch(client.world, age, start[0], action, parent, regime) + start[2]
        exact = client.world.transition(age, start[0], action)
        if value != total or actor.cost != exact.cash or frozenset(actor.raw) != exact.observed:
            raise ValueError("The live fork failed independent replay of its fixed counterpart")
    if stock.fork != edited_stage.fork:
        raise ValueError("The two actions did not have the same pre-decision state")
    return base, stock, edited, edited_stage


def train(spec):
    market_spec = files.load(market.PROTOCOL)
    assets = developmental_assets()
    names = spec["training"]["series"]
    archives = {s: list(philly.editions(s, assets[s], market_spec["vintages"])) for s in names}
    parent, plan = operator(), market_spec["arrival"]
    age = plan["dispatch_age"]
    wanted = spec["training"]["surfaces"]
    design = {"early": ("early", None), "late": ("late", None),
              "targeted": ("late", "targeted"), "randomized": ("late", "randomized")}
    rows = defaultdict(list)
    observations = Counter()
    for key, client in market.clients(archives, plan, "stable"):
        start = learning.entry(client, age, parent, "ordinary")
        if start is None:
            continue
        source = key.split("/", 1)[0]
        observations[f"{source}/eligible"] += 1
        base, before, edited, _ = fixed_replays(client, age, start, parent, "ordinary")
        if before.fork is None:
            continue
        observations[f"{source}/fork"] += 1
        observations[f"{source}/beneficial"] += int(edited < base)
        for label, (surface, mode) in design.items():
            context = start[1] if surface == "early" else before.fork
            value, fee = -1, 0
            if mode is not None:
                operation, queried = learning.execute(client, age, start, parent, "ordinary", 0, surface, mode, force=True)
                if operation != base:
                    raise ValueError("The isolated audit changed an operational invoice")
                if queried.audit is not None:
                    _, value, fee = queried.audit
            rows[label].append(learning.Row(source, {f: context[f] for f in wanted[surface]}, edited - base, value, fee))
    selected = {label: learning.select(rows[label], wanted[surface], mode is not None)
                for label, (surface, mode) in design.items()}
    result = {"series": {s: assets[s]["sha256"] for s in names}, "observations": dict(observations),
              "registration": validate_hashes(), "models": selected}
    interventions.scope.recorded(FIT, result)
    return result


def download(spec):
    frozen = files.load(FIT)
    if frozen["registration"] != validate_hashes():
        raise ValueError("This receipt policy must be frozen before acquiring the receiver")
    with ThreadPoolExecutor(max_workers=2) as loader:
        fixed = dict(loader.map(philly.acquire, spec["receiver"].items()))
    interventions.scope.recorded(MANIFEST, {"fit": files.sha(FIT.read_bytes()), "assets": fixed})
    print(f"Pinned {len(fixed)} previously unused workbooks after freezing the policies", flush=True)


def treatments(frozen, baseline, alternate, first_replay, alternative_replay):
    learned = {key: row["tree"] for key, row in frozen["models"].items()}
    return {"incumbent": (0, "late", None, False), "always_regional": (1, "late", None, False),
            "exact_current_only": (int(alternative_replay.cost < first_replay.cost), "late", None, False),
            "exact_lifetime": (int(alternate < baseline), "late", None, False),
            "early": (learned["early"], "early", None, False), "late": (learned["late"], "late", None, False),
            "selective_targeted": (learned["targeted"], "late", "targeted", False),
            "mandatory_targeted": (learned["targeted"], "late", "targeted", True),
            "selective_randomized": (learned["randomized"], "late", "randomized", False),
            "mandatory_randomized": (learned["randomized"], "late", "randomized", True)}


def evaluate(spec, frozen):
    enrolled = files.load(MANIFEST)
    if enrolled["fit"] != files.sha(FIT.read_bytes()) or set(enrolled["assets"]) != set(spec["receiver"]):
        raise ValueError("The receiver does not match the frozen policy or registered workbooks")
    metadata = files.load(market.PROTOCOL)
    archives = {s: list(philly.editions(s, record, metadata["vintages"])) for s, record in enrolled["assets"].items()}
    plan, options = metadata["arrival"], metadata["conditions"]
    age, parent = plan["dispatch_age"], operator()
    totals = defaultdict(Counter)
    rows = {}
    for scenario, regime in product(options["markets"], options["regimes"]):
        groups = f"{scenario}/{regime}"
        for key, client in market.clients(archives, plan, scenario):
            start = learning.entry(client, age, parent, regime)
            if start is None:
                continue
            base, original, best, pure = fixed_replays(client, age, start, parent, regime)
            source = key.split("/", 1)[0]
            labels = {}
            for label, (tree, surface, mode, force) in treatments(frozen, base, best, original, pure).items():
                total, replay = learning.execute(client, age, start, parent, regime, tree, surface, mode, force)
                continued = not replay.strategy.break_even
                if total != (best if continued else base) or replay.fork != original.fork:
                    raise ValueError("A learned branch changed earlier execution or escape scope")
                fee = replay.audit[-1] if replay.audit is not None else 0
                relative = total - base
                measure = {"eligible": 1, "forks": int(replay.fork is not None), "switches": int(continued),
                           "receipts": int(replay.audit is not None), "audit_fee": fee, "incumbent": base,
                           "operations": total, "net_savings": -relative - fee,
                           "operational_benefit": int(relative < 0), "operational_harm": int(relative > 0),
                           "net_harm": int(relative + fee > 0), "early_harm": int(replay.cost > original.cost),
                           "lifetime_regret": total + fee - min(base, best)}
                for bucket in ("all", source):
                    totals[f"{groups}/{bucket}/{label}"].update(measure)
                labels[label] = {"paid": total, "regional": continued, "receipt": replay.audit}
            for probe in ("targeted", "randomized"):
                a, b = (labels[f"{mode}_{probe}"] for mode in ("selective", "mandatory"))
                if (a["paid"], a["regional"]) != (b["paid"], b["regional"]):
                    raise ValueError("Skipping irrelevant purchases changed the policy's action")
            rows[f"{groups}/{key}"] = {"prefix": original.fork, "regional_minus_snapshot": best - base, "choices": labels}
        print(f"Verified live fork policies on {groups}", flush=True)
    return {"metrics": dict(totals), "receivers": rows}


def hashes():
    root = cohort.writers.ROOT
    originals = [*proposal_files(), FIT, MANIFEST, OUT, SUMMARY,
                 *(philly.archive.RAW / a["file"] for a in files.load(MANIFEST)["assets"].values())]
    return {str(p.relative_to(root)): files.sha(p.read_bytes()) for p in originals}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--fit", action="store_true")
    mode.add_argument("--download", action="store_true")
    mode.add_argument("--record", action="store_true")
    args = cli.parse_args()
    config = files.load(PROTOCOL)
    if args.download:
        download(config)
    else:
        model = train(config)
        if args.fit:
            print(f"Froze {len(model['models'])} choices using {len(model['series'])} independent development series", flush=True)
        else:
            data = evaluate(config, model)
            files.save(OUT, data)
            files.save(SUMMARY, data["metrics"])
            if args.record:
                interventions.scope.recorded(SEAL, hashes())
            elif files.load(SEAL) != hashes():
                raise ValueError("The frozen fork learner failed deterministic replay")
