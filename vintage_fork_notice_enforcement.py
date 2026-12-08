"""Verify executable notice witnesses before holding out new financial archives."""

import argparse
import json

from campus_api import Campus, FLASH, cost
import vintage_fork_notice_evolution as first

files = first.files
policy = first.policy
PROTOCOL = first.PROTOCOL.with_name("vintage_fork_notice_enforcement_protocol.json")
RESPONSES = first.RESPONSES.with_name("vintage_fork_notice_enforcement_responses.json")
FIT = first.FIT.with_name("vintage_fork_notice_enforcement_fit.json")
OUT = first.OUT.with_name("vintage_fork_notice_enforcement.json.gz")
SUMMARY = first.SUMMARY.with_name("vintage_fork_notice_enforcement_summary.json")
SEAL = first.SEAL.with_name("vintage_fork_notice_enforcement_sha256.json")


def registration():
    root = first.prior.ROOT
    paths = (PROTOCOL, first.FIT, first.MANIFEST, *[root / p for p in first.registration()],
             root / "vintage_fork_notice_enforcement.py")
    return {str(p.relative_to(root)): files.sha(p.read_bytes()) for p in paths}


def select_witnesses(packet):
    chosen = {}
    for name in policy.NOTICES:
        witness = max(packet, key=lambda row: row["net_receipt_value"][name])
        value = witness["net_receipt_value"][name]
        if value <= 0:
            raise ValueError("No paid witness makes the selected notice worthwhile")
        action = [int(sum(a["regional_minus_incumbent"] for a in witness["alternatives"] if a["notice_bits"][name] == bit) < 0)
                  for bit in (0, 1)]
        if action[0] == action[1]:
            raise ValueError("Priced positive value requires a decision-changing receipt")
        chosen[name] = dict(live=witness["live"], zero=action[0], one=action[1], value=value)
    return chosen


def prompt(examples, old, witnesses, fee, mode):
    base = first.prompt(examples, "paired", old, fee, 0).rsplit(". Return", 1)[0]
    base = base.replace("Return JSON only with three candidates.", "Return JSON only with one program per required slot.")
    required = (" Return {\"direct\":program,\"next_snapshot\":program,\"prolonged_outage\":program}. "
                "Each query slot must buy its named notice somewhere, and the direct slot never buys a notice. A program can choose a direct leaf elsewhere. "
                "Use the old rule on covered states if appropriate. Every acquired terminal must be an object containing notice, zero and one.")
    tests = " Run these required witness tests before submitting. For the stated live input the matching slot must buy that notice and return zero or one actions exactly as shown. " + json.dumps(witnesses, separators=(",", ":"))
    return base + required + (tests if mode == "executable_witness" else "")


def query_leaves(tree):
    if isinstance(tree, int):
        return set()
    if "notice" in tree:
        return {tree["notice"]}
    return query_leaves(tree["le"]) | query_leaves(tree["gt"])


def parse_answer(raw):
    text = (raw or "").strip()
    if text.startswith("```json\n") and text.endswith("```"):
        text = text[8:-3].strip()
    try:
        result = json.loads(text)
    except (ValueError, TypeError):
        return {}, 3
    parsed = {}
    if not isinstance(result, dict) or set(result) != {"direct", *policy.NOTICES}:
        return parsed, 3
    for name, value in result.items():
        try:
            tree = policy.parse(value)
        except ValueError:
            continue
        expected = set() if name == "direct" else {name}
        if query_leaves(tree) == expected:
            parsed[name] = tree
    return parsed, len(result) - len(parsed)


def passes(name, tree, witness, fee):
    if name == "direct":
        return not query_leaves(tree)
    for bit, key in enumerate(("zero", "one")):
        tape = next(t for t in policy.TAPES if policy.signal(t, name) == bit)
        desk = policy.Desk(tape, fee)
        if policy.decision(tree, witness["live"], desk) != witness[key] or (desk.noticed, desk.paid) != (name, fee):
            return False
    return True


def freeze(cfg, client=None):
    spec = files.load(first.PROTOCOL)
    tapes, review_fee = first.prior.teaching_cases()
    fee = spec["receipt_fee"]
    old = files.load(first.study.pilot.FIT)["models"]["late"]["tree"]
    transcript = files.load(RESPONSES) if RESPONSES.exists() else {}
    outcomes = dict(binding=registration(), groups={}, tests={})
    for seed in spec["seeds"]:
        ids = first.sample(tapes, spec["examples_per_source"], seed)
        rows, packet, bills = first.make_packet(tapes, ids, fee, old)
        witnesses = select_witnesses(packet)
        for mode in cfg["conditions"]:
            label = f"{seed}/{mode}"
            text = prompt(packet, old, witnesses, fee, mode)
            if label not in transcript:
                if client is None:
                    raise ValueError(f"Cached witness response for {label} is missing")
                result = client.complete(text, f"vintage-fork-notice-enforcement/{label}", limit=730)
                transcript[label] = {"prompt": text, "response": result}
                files.save(RESPONSES, transcript)
                print(f"Captured constrained notice program for {label}", flush=True)
            archived = transcript[label]
            if archived["prompt"] != text:
                raise ValueError("Archived constrained program uses a different prompt")
            trees, invalid = parse_answer(archived["response"]["text"])
            permitted = {name: passes(name, tree, witnesses.get(name), fee) for name, tree in trees.items()}
            outcomes["tests"][label] = {"passed": permitted, "witnesses": witnesses}
            for group, allowed in (("all", trees), ("witnessed", {k: trees[k] for k in trees if permitted[k]})):
                menu = {"keep": 0, **allowed}
                empirical = {k: sum(policy.paid_cost(tree, row, fee) for row in rows) for k, tree in menu.items()}
                proxy = min(empirical, key=lambda name: (empirical[name], name != "keep", name))
                audited = first.review(tapes, menu, bills, spec["review_budget"], review_fee, fee)
                outcomes["groups"][f"{label}/{group}"] = dict(trees=menu, rejected=invalid, proxy=proxy, certified=audited,
                                                                teaching_fee=sum(bills.values()) * review_fee)
    outcomes["responses"] = files.sha(RESPONSES.read_bytes())
    first.study.valuation.interventions.scope.recorded(FIT, outcomes)
    return outcomes


def evaluate(frozen):
    if frozen["binding"] != registration():
        raise ValueError("The follow-up proposal must be frozen before scoring")
    report = first.evaluate(files.load(first.PROTOCOL), frozen)
    report["api_rmb"] = {name: cost(row["response"]["usage"]["prompt_tokens"], row["response"]["usage"]["completion_tokens"], FLASH)
                         for name, row in files.load(RESPONSES).items()}
    report["witness_tests"] = frozen["tests"]
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    stage = parser.add_mutually_exclusive_group()
    for mode in ("live", "fit", "record"):
        stage.add_argument(f"--{mode}", action="store_true")
    args = parser.parse_args()
    cfg = files.load(PROTOCOL)
    if args.live or args.fit:
        freeze(cfg, Campus(FLASH, flash_output_cap=730) if args.live else None)
        print("Executable-witness programs frozen", flush=True)
    else:
        result = evaluate(freeze(cfg))
        files.save(OUT, result)
        files.save(SUMMARY, {k: v for k, v in result.items() if k not in ("cases", "trajectories")})
        root = first.prior.ROOT
        paths = (FIT, OUT, SUMMARY, RESPONSES, first.SEAL, *(root / p for p in registration()))
        checks = {str(p.relative_to(root)): files.sha(p.read_bytes()) for p in paths}
        if args.record:
            first.study.valuation.interventions.scope.recorded(SEAL, checks)
        elif checks != files.load(SEAL):
            raise ValueError("Witness-enforced notice policy failed reproducibility checks")
        print(f"Verified {len(result['witness_tests'])} witness-enforced proposals on frozen receivers", flush=True)
