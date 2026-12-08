"""Evaluate proposed archive orderings under a signed byte budget."""

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from campus_api import FLASH, Campus, cost
from financial_choice_client import Wire
from financial_choice_route_transfer import save_or_check
from financial_choice_semantic_proof_archive_native import episode, execute
from financial_choice_semantic_proof_history_native import OUT as NATIVE, panel, payload, public_compatibility, target
from financial_choice_semantic_tree_native import Trial
from financial_choice_supplier import provision
from finch_release_revalidation import encoding
from sqlite_financial_contract_transfer import billing

OUT = NATIVE.with_name(f"{NATIVE.stem}_model.json")
CONTROL = OUT.with_name(f"{OUT.stem}_obligation_control.json")
ONE = OUT.with_name(f"{OUT.stem}_one_proof.json")
INPUT = OUT.with_name(f"{OUT.stem}_input.json")
REPLIES = OUT.with_name(f"{OUT.stem}_replies")
SMALL = {"count": 4, "bytes": 2600, "policy": "match", "forward": True}
FULL = {**SMALL, "count": 8, "bytes": 16384}


@dataclass(frozen=True)
class Request:
    name: str
    trial: Trial
    vocab: dict
    past: tuple
    terms: dict


def public(trial, vocab):
    reverse = {new: old for old, new in vocab.items()}
    _, _, bridges = episode(trial, "invoice")
    probes = [(p["fee"], {label: "".join(str(int(bit)) for bit in bits) for label, bits in p["answers"].items()})
              for p in trial.probes.values()]
    return {
        "cash": trial.cash, "queries_allowed": min(len(trial.probes), trial.horizon),
        "obligations": {name: sorted((reverse[role], sign) for role, sign in rules["x"]) for name, rules in bridges.items()},
        "probe_tolls_and_answers": sorted(probes, key=lambda entry: (entry[0], encoding(entry[1]))),
    }


def requests(wire):
    for index, (name, _, original) in enumerate(panel()):
        if index not in {0, 3, 7, 11, 16, 19, 23, 26}:
            continue
        retained = []
        for version in range(8):
            current, vocab = target(original, version, mixed=True)
            terms = public(current, vocab)
            if version in (4, 5, 7):
                yield Request(f"{name}-{version}", current, vocab, tuple(retained), terms)
            if version < 7:
                prior, _, _ = execute(wire, f"old-{name}-{version}", current, transport=True, dominance=True)
                retained.insert(0, (prior, vocab, terms))


def prompt(request):
    candidates = []
    for i, (receipt, labels, terms) in enumerate(request.past):
        alignment = {labels[name]: role for name, role in request.vocab.items()}
        wire_bytes = len(encoding((receipt, alignment if any(old != new for old, new in alignment.items()) else None)))
        candidates.append({"id": i, "bytes": wire_bytes, "proved_upper_bound": receipt[0][-1], **terms})
    instruction = (
        "Select earlier proof IDs to submit for a versioned financial tool. Output only a JSON array of unique "
        "integer IDs in preferred order, or [] to abstain. Total bytes plus array separators must fit 2600. "
        "The key 'obligations' gives the conjunction for evidence condition x under each candidate. "
        "The historical policy protects worlds where x is false, so a current conjunction containing all earlier "
        "literals strengthens that protection. For each current probe, the earlier receipt must contain a distinct "
        "probe costing no more whose allowed answers, for every candidate, form a subset of the current answers. "
        "You may flip all answers of one probe consistently. The earlier cash and query horizon must be at least "
        "the current limits. The upper bound is [coverage,evidence_cost], with smaller coverage and then higher "
        "cost giving a tighter bound. null upper bound means robust infeasibility, the tightest possible bound. "
        "Earlier proofs of different obligations or tools may be incomparable. No prose.\n"
    )
    return instruction + json.dumps({"current": request.terms, "history_newest_first": candidates},
                                     sort_keys=True, separators=(",", ":"))


def instructions():
    with TemporaryDirectory(prefix="proof-ranking-prompts-") as scratch:
        root = Path(scratch) / "market"
        public_key = provision(root)
        with Wire(root, "prompts", "invoice", public_key, response_timeout=45) as wire:
            return {request.name: prompt(request) for request in requests(wire)}


def read_order(reply, size):
    if type(reply) is not str:
        return None
    lines = [line.strip() for line in reply.splitlines() if line.strip() and line.strip() != "```"]
    try:
        order = json.loads(lines[-1]) if lines else None
    except (ValueError, TypeError):
        return None
    if (type(order) is not list or any(type(i) is not int or not 0 <= i < size for i in order)
            or len(set(order)) != len(order)):
        return None
    return order


def public_obligations(earlier, current):
    old, new = earlier["obligations"], current["obligations"]
    return old.keys() == new.keys() and all(set(old[name]) <= set(new[name]) for name in old)


def evaluate(obligation_control=False, one_proof=False):
    frozen = billing.load(INPUT)
    totals, cases, spending = defaultdict(Counter), {}, 0.0
    with TemporaryDirectory(prefix="proof-ranking-replay-") as scratch:
        root = Path(scratch) / "market"
        public_key = provision(root)
        with Wire(root, "source", "invoice", public_key, response_timeout=45) as source:
            snapshots = tuple(requests(source))
        if {item.name: prompt(item) for item in snapshots} != frozen:
            raise ValueError("The frozen archive rankings contain different public data")
        with Wire(root, "receiver", "allocation", public_key, response_timeout=45) as current:
            for item in snapshots:
                reply = billing.load(REPLIES / f"{item.name}.json")
                usage = reply["usage"]
                spending += cost(usage["prompt_tokens"], usage["completion_tokens"], FLASH)
                order = read_order(reply["text"], len(item.past))
                recent = [(receipt, vocab) for receipt, vocab, _ in item.past]
                scope = sorted(recent, key=lambda past: not public_compatibility(past, item.trial, item.vocab))
                selected = [] if order is None else [recent[i] for i in order]
                columns, outcomes = {}, []
                methods = [("recent", recent, SMALL), ("scope", scope, SMALL), ("flash", selected, SMALL), ("all", recent, FULL)]
                if obligation_control:
                    preferred = sorted(item.past, key=lambda past: not (
                        public_compatibility(past[:2], item.trial, item.vocab) and public_obligations(past[2], item.terms)
                    ))
                    methods.append(("obligations", [past[:2] for past in preferred], SMALL))
                    if one_proof:
                        methods.append(("one_proof", [preferred[0][:2]], SMALL))
                for label, ranked, budget in methods:
                    supplied = payload(ranked, item.vocab, budget)
                    case_name = f"new-{item.name}-{label.replace('_', '-')}"
                    _, outcome, metrics = execute(current, case_name, item.trial, transport=True,
                                                  dominance=True, proof_history=budget, semantic_history=supplied)
                    outcomes.append(outcome)
                    results = {"cases": 1, "reused": int(metrics["proof_reuse"] == "reused"),
                               "planning_runs": metrics["planning_runs"], "request_bytes": len(encoding(supplied)),
                               "verified": metrics["archive_checked"], "settled": metrics["settled"], "fee": metrics["fee"]}
                    totals[label].update(results)
                    columns[label] = results
                if any(row != outcomes[0] for row in outcomes):
                    raise ValueError(f"Proposal affected a signed effect in {item.name}")
                cases[item.name] = {"metrics": columns, "flash_order": order}
    return {"summary": totals, "valid_orders": sum(item["flash_order"] is not None for item in cases.values()),
            "estimated_rmb": spending, "cases": cases}


def live():
    REPLIES.mkdir(exist_ok=True)
    client = None
    for name, text in billing.load(INPUT).items():
        path = REPLIES / f"{name}.json"
        if not path.exists():
            client = client if client is not None else Campus(FLASH)
            billing.save(path, client.complete(text, f"bounded-archive-{name}", limit=350))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--live", action="store_true")
    mode.add_argument("--record", action="store_true")
    parser.add_argument("--obligation-control", action="store_true")
    parser.add_argument("--one-proof", action="store_true")
    args = parser.parse_args()
    if args.prepare:
        save_or_check(INPUT, instructions(), True)
    elif args.live:
        live()
    else:
        result = evaluate(args.obligation_control or args.one_proof, args.one_proof)
        path = ONE if args.one_proof else CONTROL if args.obligation_control else OUT
        save_or_check(path, result, args.record)
        print(json.dumps({key: result[key] for key in ("summary", "valid_orders", "estimated_rmb")}))
