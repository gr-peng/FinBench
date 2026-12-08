"""Buy receipt counterexamples online, then deploy the identified program on frozen archives."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from itertools import product
import json
from random import Random

from campus_api import Campus, FLASH, cost
import vintage_fork_probe_policy as probe
import vintage_fork_receipt_identification as prior

first, files, policy = prior.first, prior.files, prior.policy
ROOT = first.ROOT
PROTOCOL = first.PROTOCOL.with_name("vintage_fork_probe_protocol.json")
MANIFEST = first.MANIFEST.with_name("vintage_fork_probe_sources.json")
FIT = first.FIT.with_name("vintage_fork_probe_fit.json")
RESPONSES = first.RESPONSES.with_name("vintage_fork_probe_responses.json")
OUT = first.OUT.with_name("vintage_fork_probe.json.gz")
SUMMARY = first.SUMMARY.with_name("vintage_fork_probe_summary.json")
SEAL = first.SEAL.with_name("vintage_fork_probe_sha256.json")


def registration():
    paths = (PROTOCOL, prior.SEAL, ROOT / "vintage_fork_probe_policy.py", ROOT / "vintage_fork_active_probes.py")
    return {str(p.relative_to(ROOT)): files.sha(p.read_bytes()) for p in paths}


def choose_by_score(scores, key):
    if not scores:
        return None
    return min(scores, key=lambda h: (-scores[h][key], scores[h]["fee"], h))


def pick_fixed(order):
    def choose(current, options, ready, anchors, history, budget):
        available = {p.name for p in options}
        return next((p.name for p in order if p.name in available), None), False
    return choose


def randomized(belief, seed):
    rng = Random(seed)

    def choose(current, options, ready, anchors, history, budget):
        names = sorted(probe.information(belief, current, options, anchors))
        return (rng.choice(names) if names else None), False
    return choose


def greed(belief, mode):
    def choose(current, options, ready, anchors, history, budget):
        return choose_by_score(probe.information(belief, current, options, anchors), mode), False
    return choose


def model_prompt(ready, history, remaining, programs):
    return (
        "Pick the next paid diagnostic for a financial agent's receipt-cache repair. Target the cheapest way to identify its executable deployment policy. Each notice may depend on an unknown subset of five public fields. A scope result 1 means at least one changed field is in the authority scope; 0 means none. "
        "A timing result 1 means the controlled amendment is already visible by the inspected client arrival (0 is immediate). Delays can be 0, 1 or 2; the deployment needs to separate immediate from any delayed case. A bundled result lists the scope bit then the timing bit. "
        "Every listed fee includes any initial reference receipt. You may only choose an offered id. Return only one compact JSON object, for example {\"id\":\"N0\"}. "
        f"Remaining simulated budget {remaining}, {programs} possible deployment policies. Paid observations: "
        + json.dumps(history, separators=(",", ":")) + " Available probes: " + json.dumps(ready, separators=(",", ":"))
        + " Return the selected id as JSON, with no extra text."
    )


def model_choice(response, available):
    raw = (response or "").strip()
    if raw.startswith("```json\n") and raw.endswith("```"):
        raw = raw[8:-3].strip()
    try:
        result = json.loads(raw)
    except (ValueError, TypeError):
        return None
    return result["id"] if isinstance(result, dict) and set(result) == {"id"} and isinstance(result["id"], str) and result["id"] in available else None


def learner(belief, replies, client, label, limit):
    def choose(current, options, ready, anchors, history, budget):
        if len(history) >= limit:
            return None, False
        scores = probe.information(belief, current, options, anchors)
        if not scores:
            return None, False
        # The planner sees the menu before any outcomes, including uninformative and costly choices.
        text = model_prompt(ready, history, budget, len(belief.groups(current)))
        key = f"{label}/{len(history):02d}"
        if key not in replies:
            if client is None:
                raise ValueError(f"Missing archived active-probe decision {key}")
            result = client.complete(text, f"vintage-fork-active-probe/{key}", limit=120)
            replies[key] = dict(prompt=text, response=result)
            files.save(RESPONSES, replies)
            print(f"Archived active-probe decision {key}", flush=True)
        archived = replies[key]
        if archived["prompt"] != text:
            raise ValueError("A live probe prompt is detached from its paid history")
        selected = model_choice(archived["response"]["text"], {p.name for p in options})
        return (selected, False) if selected is not None else (choose_by_score(scores, "captured_pairs"), True)
    return choose


def registered_world(row):
    return probe.World(tuple(row["scopes"]), tuple(row["delays"]))


def freeze(cfg, client=None):
    replies = files.load(RESPONSES) if RESPONSES.exists() else {}
    gathered = {}
    primary = cfg["primary_joint_fee"]
    for joint in (primary, *cfg["joint_fee_sensitivities"]):
        tests = probe.catalog(joint)
        b = probe.Belief(tests)
        for name, wire in cfg["provider_worlds"].items():
            world = registered_world(wire)
            methods = {"fixed_early": pick_fixed(probe.fixed(tests)), "fixed_late": pick_fixed(probe.fixed(tests, reverse=True)),
                       "entropy": greed(b, "entropy"), "decision_cut": greed(b, "captured_pairs")}
            if joint == primary:
                methods.update({f"random_{seed}": randomized(b, seed) for seed in cfg["random_seeds"]})
                if name in cfg["model_worlds"]:
                    methods["deepseek"] = learner(b, replies, client, name, cfg["model_max_decisions"])
            lower = probe.certificate(world, tests, b)
            paths = {name: probe.replay(world, tests, b, cfg["budget"], choose) for name, choose in methods.items()}
            for result in paths.values():
                if result["patch"] is not None and (result["cost"] < lower["cost"] or result["patch"] != world.deployment()):
                    raise ValueError("A deployed policy violated the retrospective certificate")
            gathered[f"{joint}/{name}"] = dict(retrospective=lower, methods=paths)
    result = dict(registration=registration(), transcript=files.sha(RESPONSES.read_bytes()), acquisition=gathered)
    first.study.valuation.interventions.scope.recorded(FIT, result)
    return result


def download(cfg):
    if files.load(FIT)["registration"] != registration():
        raise ValueError("The sequential protocol must be frozen before downloading receivers")
    with ThreadPoolExecutor(max_workers=2) as workers:
        assets = dict(workers.map(first.study.philly.acquire, cfg["receiver_workbooks"].items()))
    first.study.valuation.interventions.scope.recorded(MANIFEST, {"fit": files.sha(FIT.read_bytes()), "assets": assets})
    print(f"Pinned {len(assets)} unseen workbooks after sequential acquisition was frozen", flush=True)


def visits(cohort, channel, arrival_seed, known_delay):
    # Preserve all pre-fork facts and actual amendments. Modify only what a waiting customer has heard.
    first_view = tuple(first.timeline(cohort, "prompt", arrival_seed))
    ordinal = Counter()
    for row in first_view:
        if row.revision:
            scope = row.archive, row.successor, row.entitlement
            time = ordinal[scope]
            ordinal[scope] += 1
            fields = asdict(row)
            fields.update(delivery=channel, published_revision=int(time >= known_delay))
            yield policy.Visit(**fields)
        else:
            yield policy.Visit(**(asdict(row) | {"delivery": channel}))


def evaluate(cfg, fit):
    sources = files.load(MANIFEST)
    if sources["fit"] != files.sha(FIT.read_bytes()) or set(sources["assets"]) != set(cfg["receiver_workbooks"]):
        raise ValueError("Receiver archive was acquired under a different sequential diagnosis freeze")
    books = first.study.editions(sources["assets"], cfg["receiver_vintages"])
    layout = files.load(first.study.market.PROTOCOL)["arrival"]
    reference_world = registered_world(cfg["provider_worlds"]["deployment"])
    methods = fit["acquisition"][f"{cfg['primary_joint_fee']}/deployment"]["methods"]
    shelf = {}
    for region in cfg["region_fees"]:
        generated = tuple(first.cohort(books, layout, region, cfg["client_seeds"]))
        for i, seed in product(range(len(policy.DELIVERIES)), cfg["arrival_seeds"]):
            channel = policy.DELIVERIES[i]
            received = tuple(visits(generated, channel, seed, reference_world.delays[i]))
            key = f"{region}/{channel}/{seed}"
            shelf[key] = {}
            for label, bought in methods.items():
                patch = bought["patch"] or first.references()["fresh"]
                summary, records = policy.apply(received, patch, 4, 1)
                if summary["wrong_bit"] or summary["harm_vs_fresh"]:
                    raise ValueError("A certified deployment cost more or acted differently than a fresh quote")
                shelf[key][label] = {**summary, "diagnosis_cost": bought["cost"],
                                     "net_after_charging_all_diagnosis": summary["saved_vs_fresh"] - bought["cost"], "trace": records}
        print(f"Replayed the identified policy on {len(generated)} paid archive forks at tariff {region}", flush=True)
    rates = {label: cost(row["response"]["usage"]["prompt_tokens"], row["response"]["usage"]["completion_tokens"], FLASH)
             for label, row in files.load(RESPONSES).items()}
    return dict(acquisition=fit["acquisition"], deployment=shelf, api_rmb=rates)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    for mode in ("live", "fit", "download", "record"):
        modes.add_argument(f"--{mode}", action="store_true")
    args = parser.parse_args()
    cfg = files.load(PROTOCOL)
    if args.download:
        download(cfg)
    elif args.live or args.fit:
        freeze(cfg, Campus(FLASH) if args.live else None)
        print("Paid acquisition histories and receiver policies frozen", flush=True)
    else:
        report = evaluate(cfg, freeze(cfg))
        files.save(OUT, report)
        compact = {key: {n: {k: v for k, v in d.items() if k != "trace"} for n, d in values.items()} for key, values in report["deployment"].items()}
        files.save(SUMMARY, {**report, "deployment": compact})
        assets = tuple(first.study.philly.archive.RAW / v["file"] for v in files.load(MANIFEST)["assets"].values())
        paths = (OUT, SUMMARY, FIT, MANIFEST, RESPONSES, *assets, *(ROOT / k for k in registration()))
        signature = {str(p.relative_to(ROOT)): files.sha(p.read_bytes()) for p in paths}
        if args.record:
            first.study.valuation.interventions.scope.recorded(SEAL, signature)
        elif signature != files.load(SEAL):
            raise ValueError("Sequential diagnosis failed the frozen replay")
