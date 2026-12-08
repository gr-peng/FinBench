"""Freeze expiry-aware shadow review policies, then score their actual future deployments."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from itertools import product

import vintage_fork_audit as audit
import vintage_fork_quote_value as valuation

pilot = valuation.first
learner = valuation.learner
market = valuation.market
philly = valuation.philly
files = valuation.files
ROOT = market.cohort.writers.ROOT
PROTOCOL = pilot.PROTOCOL.with_name("vintage_fork_audit_protocol.json")
MANIFEST = pilot.MANIFEST.with_name("vintage_fork_audit_sources.json")
FIT = pilot.FIT.with_name("vintage_fork_audit_fit.json")
OUT = pilot.OUT.with_name("vintage_fork_audit.json.gz")
SUMMARY = pilot.SUMMARY.with_name("vintage_fork_audit_summary.json")
SEAL = pilot.SEAL.with_name("vintage_fork_audit_sha256.json")


def binding():
    artifacts = (PROTOCOL, pilot.SEAL, valuation.SEAL, ROOT / "vintage_fork_audit.py", ROOT / "vintage_fork_audit_experiment.py")
    return {str(p.relative_to(ROOT)): files.sha(p.read_bytes()) for p in artifacts}


def editions(assets, vintages):
    return {code: tuple(philly.editions(code, row, vintages)) for code, row in assets.items()}


def trades(books, spec, regimes):
    layout = files.load(market.PROTOCOL)["arrival"]
    age, parent = layout["dispatch_age"], pilot.operator()
    for (key, client), regime in product(market.clients(books, layout, "stable"), regimes):
        entering = learner.entry(client, age, parent, regime)
        if entering is None:
            continue
        entered = entering[0]
        stream = learner.ForkStream(client.world.phases[age], entered, lambda *_: 0)
        for request in client.world.phases[age].requests:
            stream.run(request)
        if stream.fork is None:
            continue
        for tape in spec["tapes"]:
            world = audit.restrict_future(client, age, tape).world
            factual = tuple(audit.incumbent_log(world, age, entered, parent, regime))
            public = audit.bills(world, age, factual, parent, regime, stream.cost)
            if factual[0][1].observed != stream.raw.keys():
                raise ValueError("Hidden future tape changed the live paid prefix")

            evidence = partial(audit.shadow, world, age, entered, factual, parent, regime)
            exact = sum(cash - bill.factual for (cash, _), bill in zip(evidence(), public, strict=True))
            yield key, tape, regime, stream.fork, public, evidence, exact


def work(books, spec, regimes, models=None):
    examples, totals, evidence_log = defaultdict(list), defaultdict(Counter), {}
    fee = spec["fee"]
    for key, tape, regime, prefix, history, evidence, truth in trades(books, spec, regimes):
        owner = key.split("/", 1)[0]
        case = dict(prefix=prefix, exact=truth, review={})
        for name, (mode, budget) in spec["reviews"].items():
            answer = audit.inspect(history, evidence(), fee, budget, mode)
            debt = answer.acquired * fee
            solid = answer.lower <= truth <= answer.upper
            if mode != "fixed_two" and not solid:
                raise ValueError("A purported certificate discarded the actual signed effect")
            estimate = answer.upper
            examples[name].append(learner.Row(owner, prefix, estimate))
            case["review"][name] = {**vars(answer), "suggestion": answer.choice}
            for group in ("all", owner):
                line = totals[f"{tape}/{regime}/{group}/{name}"]
                line.update(forks=1, reviewed_release_bills=answer.acquired, review_cost=debt,
                            certified=int(answer.certified), bad_certificate=int(answer.certified and not solid),
                            signs_wrong=int(answer.choice != (truth < 0)),
                            review_regret=truth * answer.choice - min(0, truth),
                            loss_including_review=truth * answer.choice - min(0, truth) + debt)
                line[f"stop_{answer.stop}"] += 1
                if models is not None:
                    action = learner.act(models[name]["tree"], prefix)
                    line.update(deployment_switches=action, deployment_savings=-action * truth,
                                deployment_harm=int(action * truth > 0), deployment_regret=action * truth - min(0, truth))
        evidence_log[f"{tape}/{regime}/{key}"] = case
    return examples, dict(totals), evidence_log


def train(spec):
    available = pilot.developmental_assets()
    selected = {s: available[s] for s in spec["training_workbooks"]}
    books = editions(selected, files.load(market.PROTOCOL)["vintages"])
    rows, stats, _ = work(books, spec, ("ordinary",))
    fields = valuation.public_fields()
    fits = {rule: learner.select(data, fields, False) for rule, data in rows.items()}
    fees = {rule: sum(stats[f"{tape}/ordinary/all/{rule}"]["review_cost"] for tape in spec["tapes"]) for rule in fits}
    frozen = dict(binding=binding(), models=fits, training_fees=fees, training_totals=stats,
                  development={code: item["sha256"] for code, item in selected.items()})
    valuation.interventions.scope.recorded(FIT, frozen)
    print(f"Froze {len(fits)} review-trained policies spanning {len(books)} development workbooks", flush=True)
    return frozen


def download(spec):
    if files.load(FIT)["binding"] != binding():
        raise ValueError("Freeze the delayed review policies before fetching their test archives")
    with ThreadPoolExecutor(max_workers=2) as pool:
        data = dict(pool.map(philly.acquire, spec["receiver_workbooks"].items()))
    valuation.interventions.scope.recorded(MANIFEST, {"fitted": files.sha(FIT.read_bytes()), "assets": data})
    print(f"Pinned {len(data)} unseen workbooks after freezing the review policies", flush=True)


def evaluate(spec, frozen):
    held = files.load(MANIFEST)
    if held["fitted"] != files.sha(FIT.read_bytes()) or set(held["assets"]) != set(spec["receiver_workbooks"]):
        raise ValueError("Held-out workbooks and freeze do not match")
    books = editions(held["assets"], spec["receiver_vintages"])
    _, totals, rows = work(books, spec, ("ordinary", "limited_index"), frozen["models"])
    rollup = {}
    for regime, policy in product(("ordinary", "limited_index"), spec["reviews"]):
        deployed = sum(totals[f"{tape}/{regime}/all/{policy}"]["deployment_savings"] for tape in spec["tapes"])
        fees = frozen["training_fees"][policy]
        rollup[f"{regime}/{policy}"] = dict(total_branch_savings=deployed, total_branch_training_fees=fees,
                                            total_branch_net_savings=deployed - fees,
                                            equally_weighted_net_savings=(deployed - fees) / len(spec["tapes"]),
                                            receiver_average_net_if_all_training_paid=deployed / len(spec["tapes"]) - fees)
    return {"results": totals, "rollup": rollup, "cases": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    stage = parser.add_mutually_exclusive_group()
    for mode in ("fit", "download", "record"):
        stage.add_argument(f"--{mode}", action="store_true")
    args = parser.parse_args()
    config = files.load(PROTOCOL)
    if args.download:
        download(config)
    else:
        learned = train(config)
        if not args.fit:
            results = evaluate(config, learned)
            files.save(OUT, results)
            files.save(SUMMARY, {k: v for k, v in results.items() if k != "cases"})
            paths = (OUT, SUMMARY, FIT, MANIFEST, *(ROOT / path for path in binding()),
                     *(philly.archive.RAW / row["file"] for row in files.load(MANIFEST)["assets"].values()))
            seal = {str(p.relative_to(ROOT)): files.sha(p.read_bytes()) for p in paths}
            if args.record:
                valuation.interventions.scope.recorded(SEAL, seal)
            elif files.load(SEAL) != seal:
                raise ValueError("The fork shadow reviewer failed deterministic replay")
            print(f"Verified delayed review and deployment on {len(results['cases'])} fork-tape cases", flush=True)
