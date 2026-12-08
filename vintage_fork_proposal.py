"""Generate and certify persistent fork policies with the campus DeepSeek model."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import gzip
from hashlib import sha256
from itertools import product
import json

from campus_api import Campus, FLASH, cost
import vintage_fork_scope_audit as scopes

study = scopes.study
files = study.files
ROOT = study.ROOT
PROTOCOL = study.PROTOCOL.with_name("vintage_fork_proposal_protocol.json")
MANIFEST = study.MANIFEST.with_name("vintage_fork_proposal_sources.json")
RESPONSES = study.FIT.with_name("vintage_fork_proposal_responses.json")
FIT = study.FIT.with_name("vintage_fork_proposal_fit.json")
OUT = study.OUT.with_name("vintage_fork_proposal.json.gz")
SUMMARY = study.SUMMARY.with_name("vintage_fork_proposal_summary.json")
SEAL = study.SEAL.with_name("vintage_fork_proposal_sha256.json")
REGISTERED_CODE = PROTOCOL.with_name("vintage_fork_proposal_registered.py.gz")

DEFINITIONS = {
    "arrived_requests": "requests already opened in this vintage",
    "raw_keys": "current-version raw keys already in cache",
    "request_width": "number of keys in the current request",
    "unread_in_request": "current request keys not in cache",
    "common_calls": "paid non-snapshot calls already shared by both actions",
}


def contract():
    paths = (PROTOCOL, study.SEAL, scopes.SEAL, ROOT / "vintage_fork_proposal.py")
    return {str(p.relative_to(ROOT)): files.sha(p.read_bytes()) for p in paths}


def registered_contract():
    return {**contract(), "vintage_fork_proposal.py": files.sha(gzip.decompress(REGISTERED_CODE.read_bytes()))}


def checked_tree(tree, depth=2):
    if type(tree) is int and tree in (0, 1):
        return tree
    if not depth or not isinstance(tree, dict) or set(tree) != {"field", "cutoff", "le", "gt"}:
        raise ValueError("Expected a binary leaf or a depth-two numeric split")
    if not isinstance(tree["field"], str) or tree["field"] not in DEFINITIONS or type(tree["cutoff"]) is not int:
        raise ValueError("Missing live field or integer cutoff")
    return {**tree, "le": checked_tree(tree["le"], depth - 1), "gt": checked_tree(tree["gt"], depth - 1)}


def read_response(raw):
    text = (raw or "").strip()
    if text.startswith("```json\n") and text.endswith("```"):
        text = text[8:-3].strip()
    try:
        obj = json.loads(text)
    except (ValueError, TypeError):
        return {}, 1
    if not isinstance(obj, dict) or set(obj) != {"candidates"} or not isinstance(obj["candidates"], list) or len(obj["candidates"]) != 3:
        return {}, 1
    accepted = {}
    invalid = 0
    for i, tree in enumerate(obj["candidates"]):
        try:
            accepted[f"new{i}"] = checked_tree(tree)
        except ValueError:
            invalid += 1
    return accepted, invalid


def teaching_cases():
    spec = files.load(study.PROTOCOL)
    known = study.pilot.developmental_assets()
    assets = {name: known[name] for name in spec["training_workbooks"]}
    editions = study.editions(assets, files.load(study.market.PROTOCOL)["vintages"])
    return tuple(scopes.tapes(editions, spec)), spec["fee"]


def pick_demos(train, seed):
    strata = {}
    for i, row in enumerate(train):
        scenario, source, *_ = row.key.split("/")
        rank = sha256(f"{seed}/{row.key}".encode()).digest()
        current = strata.get((scenario, source))
        if current is None or rank < current[0]:
            strata[(scenario, source)] = rank, i
    return [i for _, i in sorted(strata.values())]


def demo_record(train, i, mode):
    case = train[i]
    begin = case.envelopes[0]
    purchases = {"bill_only": 0, "first_release": 1, "lifetime": len(case.envelopes) - 1}[mode]
    evidence = case.envelopes[purchases]
    observed = None if not purchases else evidence.observed
    if mode == "lifetime" and evidence.lower != evidence.upper:
        raise ValueError("A full-lifetime demonstration is still ambiguous")
    return {"live": case.public, "initial_lifetime_range": [begin.lower, begin.upper],
            "paid_signed_difference": observed}, evidence.acquired


def prompt(examples, mode, revision=None):
    return (
        "You maintain deterministic financial archive tooling. At a genuine fork, return 0 to retain the incumbent (download the snapshot), or 1 to continue regional reads. Costs include all remaining releases, because the first choice changes the cache. A signed cost is regional minus incumbent; negative favors switching. Across examples, future tool availability can vary and is hidden at the live fork. "
        "Return three distinct useful candidate programs, using only these integer live inputs: " + json.dumps(DEFINITIONS) + ". Each candidate is 0, 1, or a tree with exactly field, cutoff (integer), le (the <= case), and gt. Maximum two splits along any path. "
        "Use JSON only, e.g. {\"candidates\":[0,1,{\"field\":\"raw_keys\",\"cutoff\":50,\"le\":0,\"gt\":1}]}. Explore different candidate decisions. Review uses a separate audit budget. Examples describe completed development episodes and are never live features. "
        f"The paid example signal is {mode}. Null indicates no purchased difference. Development evidence: " + json.dumps(examples, separators=(",", ":")) +
        (". Revise the existing set using newly purchased cost ranges. Each range is a sound interval on regional minus incumbent; use its effect on candidate choices. Previous trees and new review evidence: " + json.dumps(revision, separators=(",", ":")) if revision is not None else "")
    )


def reuse(train, receipts):
    warm = []
    for i, row in enumerate(train):
        skip = receipts.get(i, 0)
        warm.append(replace(row, envelopes=row.envelopes[skip:]))
    return tuple(warm)


def gather_revision(train, paid, trees, fee, cap, mode, seed):
    warm = reuse(train, paid)
    masks = scopes.candidates(warm, {"keep": 0, **trees})
    bought = scopes.selection(warm, masks, fee, cap, mode, seed)["purchased"]
    offsets = Counter(bought)
    receipts = dict(paid)
    evidence = []
    for i, row in enumerate(train):
        n = offsets[row.key]
        if n:
            receipts[i] = paid.get(i, 0) + n
            verified = row.envelopes[receipts[i]]
            evidence.append({"live": row.public, "remaining_lifetime_range": [verified.lower, verified.upper]})
    return {"trees": trees, "cost_ranges": evidence}, receipts, len(bought) * fee


def receive(client, records, key, text):
    if key in records:
        if records[key]["prompt"] != text:
            raise ValueError("Captured model response belongs to a different prompt")
        return records[key]["payload"]
    if client is None:
        raise ValueError(f"Missing captured DeepSeek response for {key}")
    answer = client.complete(text, f"vintage-fork-proposal/{key}", limit=450)
    records[key] = {"prompt": text, "payload": answer}
    files.save(RESPONSES, records)
    print(f"Captured campus response for {key}", flush=True)
    return answer


def portfolios(spec, train, fee, client):
    records = files.load(RESPONSES) if RESPONSES.exists() else {}
    configured = {}
    for seed, mode in product(spec["seeds"], spec["initial_prompt_conditions"]):
        ids = pick_demos(train, seed)
        example_pairs = [demo_record(train, i, mode) for i in ids]
        examples = [r for r, _ in example_pairs]
        paid = {i: n for i, (_, n) in zip(ids, example_pairs, strict=True) if n}
        tag = f"{seed}/{mode}"
        answer = receive(client, records, tag, prompt(examples, mode))
        trees, bad = read_response(answer["text"])
        configured[tag] = dict(trees=trees, invalid=bad, receipts=paid, prompt_fee=sum(paid.values()) * fee, revision_fee=0)
        if mode != "lifetime":
            continue
        examples_for_tree = [study.learner.Row(train[i].key.split("/")[1], train[i].public, train[i].exact) for i in ids]
        fitted = {f"depth{depth}": study.learner.fit(examples_for_tree, list(DEFINITIONS), depth, False) for depth in range(3)}
        configured[f"{seed}/tree"] = {**configured[tag], "trees": fitted, "invalid": 0}
        for review in spec["revision_conditions"]:
            packet, additional, charge = gather_revision(train, paid, trees, fee, spec["revision_budget"], review, seed)
            name = f"{seed}/revision_{review}"
            payload = receive(client, records, name, prompt(examples, mode, packet))
            revised, invalid = read_response(payload["text"])
            configured[name] = {**configured[tag], "trees": revised, "invalid": invalid, "receipts": additional, "revision_fee": charge}
    return configured


def holdout(cfg, entry, tariff):
    archives = study.editions(entry["assets"], cfg["receiver_vintages"])
    stock = files.load(study.PROTOCOL)
    layout = files.load(study.market.PROTOCOL)["arrival"]
    age, parent = layout["dispatch_age"], study.pilot.operator()
    for key, client in study.market.clients(archives, layout, "stable"):
        world = client.world
        phases = [replace(phase, block=tariff) for phase in world.phases]
        altered = replace(client, world=study.audit.life.Lifecycle(phases, world.initial, world.open_if_extended))
        start = study.learner.entry(altered, age, parent, "ordinary")
        if start is None:
            continue
        for tape in stock["tapes"]:
            candidate = study.audit.restrict_future(altered, age, tape)
            parent_bill, factual, new_bill, _ = study.pilot.fixed_replays(candidate, age, start, parent, "ordinary")
            if factual.fork is not None:
                yield scopes.Tape(f"{tape}/{key}", factual.fork, (), new_bill - parent_bill)


def freeze(cfg, client=None):
    train, fee = teaching_cases()
    proposed = portfolios(cfg, train, fee, client)
    old = files.load(study.pilot.FIT)["models"]["late"]["tree"]
    proposed["legacy"] = dict(trees={"late": old, "regional": 1}, invalid=0, receipts={}, prompt_fee=0, revision_fee=0)
    result = dict(registration=registered_contract(), responses=files.sha(RESPONSES.read_bytes()), groups={})
    for group, item in proposed.items():
        warm = reuse(train, item["receipts"])
        masks = scopes.candidates(warm, {"keep": 0, **item["trees"]})
        seed = 0 if group == "legacy" else int(group.split("/")[0])
        certified = scopes.selection(warm, masks, fee, cfg["selection_budget"], "affordable", seed, first_supported=True)
        certified["bounds"] = {name: list(span) for name, span in certified["bounds"].items()}
        count = len(set(masks.values()) - {masks["keep"]})
        bounds = [r.envelopes[0] for r in warm]
        known = {n: sum(bounds[i].observed for i in edits) for n, edits in masks.items()}
        proxy = min(known, key=lambda n: (known[n], n != "keep", n))
        result["groups"][group] = {**item, "receipts": {str(k): v for k, v in item["receipts"].items()},
                                     "distinct_nontrivial_development_actions": count, "proxy_selection": proxy,
                                     "certified_selection": certified}
    study.valuation.interventions.scope.recorded(FIT, result)
    return result


def download(cfg):
    if files.load(FIT)["registration"] != registered_contract():
        raise ValueError("Freeze response generation and review before acquiring the receivers")
    with ThreadPoolExecutor(max_workers=2) as pool:
        data = dict(pool.map(study.philly.acquire, cfg["receiver_workbooks"].items()))
    study.valuation.interventions.scope.recorded(MANIFEST, {"fit": files.sha(FIT.read_bytes()), "assets": data})
    print(f"Pinned {len(data)} new workbooks after freezing DeepSeek and deterministic policies", flush=True)


def score(cfg, frozen):
    held = files.load(MANIFEST)
    if held["fit"] != files.sha(FIT.read_bytes()) or set(held["assets"]) != set(cfg["receiver_workbooks"]):
        raise ValueError("Receiver does not match the model freeze")
    metrics, model_cost, case_lists = {}, {}, {}
    for label, raw in files.load(RESPONSES).items():
        usage = raw["payload"]["usage"]
        model_cost[label] = cost(usage["prompt_tokens"], usage["completion_tokens"], FLASH)
    for regime, tariff in cfg["receivers"].items():
        cases = tuple(holdout(cfg, held, tariff))
        case_lists[regime] = {row.key: {"fields": row.public, "delta": row.exact} for row in cases}
        by_case = {}
        for group, arm in frozen["groups"].items():
            masks = scopes.candidates(cases, {"keep": 0, **arm["trees"]})
            breakdown = {}
            for name, edits in masks.items():
                stats = Counter(forks=len(cases), switches=len(edits))
                for i, row in enumerate(cases):
                    stats.update(savings=-row.exact * int(i in edits), oracle_savings=-min(0, row.exact),
                                 harm=int(i in edits and row.exact > 0))
                breakdown[name] = dict(stats)
            base_cost = arm["prompt_fee"] + arm["revision_fee"]
            summary = {"candidates": breakdown, "held_behavior_profiles": len(set(masks.values())),
                       "best_held_candidate": max(breakdown, key=lambda p: (breakdown[p]["savings"], -breakdown[p]["harm"], p))}
            for selection in ("certified", "proxy"):
                chosen = arm[f"{selection}_selection"]
                spent = base_cost
                if selection == "certified":
                    spent += chosen["paid"]
                    chosen = chosen["choice"]
                stats = breakdown[chosen]
                summary[selection] = {**stats, "candidate": chosen, "training_cost": spent,
                                      "net_if_all_training_paid": stats["savings"] / len(files.load(study.PROTOCOL)["tapes"]) - spent}
            by_case[group] = summary
        metrics[regime] = by_case
    return {"metrics": metrics, "api_rmb": model_cost, "cases": case_lists}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    for option in ("live", "fit", "download", "record"):
        modes.add_argument(f"--{option}", action="store_true")
    arguments = parser.parse_args()
    config = files.load(PROTOCOL)
    if arguments.download:
        download(config)
    elif arguments.live or arguments.fit:
        freeze(config, Campus(FLASH) if arguments.live else None)
        print("Frozen proposal portfolios and matched development selection", flush=True)
    else:
        report = score(config, freeze(config))
        files.save(OUT, report)
        files.save(SUMMARY, {k: v for k, v in report.items() if k != "cases"})
        artifacts = (OUT, SUMMARY, FIT, MANIFEST, RESPONSES, REGISTERED_CODE, *(ROOT / path for path in contract()),
                     *(study.philly.archive.RAW / item["file"] for item in files.load(MANIFEST)["assets"].values()))
        signatures = {str(path.relative_to(ROOT)): files.sha(path.read_bytes()) for path in artifacts}
        if arguments.record:
            study.valuation.interventions.scope.recorded(SEAL, signatures)
        elif signatures != files.load(SEAL):
            raise ValueError("Proposal generation and deployment failed reproducibility checks")
        print(f"Replayed proposal portfolios in {len(report['cases'])} tool contracts", flush=True)
