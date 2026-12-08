"""Compare structural and Flash alignment proposals in the signed verifier."""

import argparse
import json
from collections import defaultdict

from campus_api import FLASH, Campus, cost
from financial_choice_route_transfer import save_or_check
from financial_choice_semantic_proof_archive import matching_roles
from financial_choice_semantic_proof_archive_native import episode
from financial_choice_semantic_proof_transport_native import OUT as REFERENCE, run, transitions
from sqlite_financial_contract_transfer import billing

OUT = REFERENCE.with_name(f"{REFERENCE.stem}_model.json")
SOURCES = {"00", "05", "12", "16", "25", "47"}


def panel():
    return {name: (earlier, later) for name, _, earlier, later, _, _, _ in transitions()
            if name.split("-", 1)[0] in SOURCES}


def visible(trial):
    row, _, bridge = episode(trial, "invoice")
    quote = row.bundle.quote
    contents = {key: value for key, value in quote.body.items() if key not in ("name", "evidence_schema")}
    return quote.required, contents, bridge, trial.offers


def signatures(trial):
    fields, quote, bridges, offers = visible(trial)
    result = defaultdict(list)
    for i, role in enumerate(fields):
        structure = tuple((choice["name"], tuple((tier["weights"][i], role in tier["mandatory"])
                                                for tier in choice["tiers"])) for choice in quote["choices"])
        historic = tuple(sorted((candidate, old, sign) for candidate, bridge in bridges.items()
                                for old, clauses in bridge.items() for field, sign in clauses if role == field))
        purchased = tuple(sorted((kind, len(scope), fee) for _, kind, scope, fee in offers if role in scope))
        result[structure, historic, purchased].append(role)
    return {key: sorted(roles) for key, roles in result.items()}


def structural(earlier, later):
    a, b = signatures(earlier), signatures(later)
    if a.keys() != b.keys() or any(len(a[key]) != len(b[key]) for key in a):
        return None
    return {old: new for key, roles in a.items() for old, new in zip(roles, b[key], strict=True)}


def prompts(cases, indexed=False):
    def contract(trial):
        _, price, bridge, offers = visible(trial)
        return {"quote": price, "meaning_candidates": bridge, "evidence_products": offers}

    instruction = (
        "Propose a bijection from every earlier evidence field to a later evidence field. A supplier may rename "
        "fields and reorder the weight vectors, rename products, and shift all quote prices together. Match the "
        "minimum-cost action in every possible Boolean world and the historical obligations of each named "
        "candidate. Use the quote's required field order to read the tier weights. You may use product field "
        "scopes. If a semantic change makes a compatible bijection impossible, return null. Return only a JSON "
        "object with earlier fields as keys and later fields as values, or null. No markdown or explanation.\n"
    )
    if indexed:
        instruction = (
            "Match the old Boolean evidence fields to the corresponding new fields. Output a JSON array of zero-based "
            "new field indices in old field order. Example: old fields [a,b,c], new fields [q,r,p], and a->p, b->q, "
            "c->r gives [2,0,1]. Every index must occur once. Output null if the attributes describe unequal decisions "
            "or changed obligations. Treat section names and financial action names as metadata, not fields. Use "
            "only the ordered field lists below. Check evidence weights and mandatory fields, the old obligation "
            "clauses, and which current action is cheapest. Absolute prices may shift by a common amount. "
            "Return only the JSON array or null.\n"
        )
        return {name: instruction + "OLD FIELD ORDER: " + json.dumps(visible(earlier)[0])
                + "\nNEW FIELD ORDER: " + json.dumps(visible(later)[0])
                + "\nOLDER TOOLS AND RULES: " + json.dumps(contract(earlier), separators=(",", ":"))
                + "\nNEWER TOOLS AND RULES: " + json.dumps(contract(later), separators=(",", ":"))
                for name, (earlier, later) in cases.items()}
    return {name: instruction + json.dumps({"earlier": contract(earlier), "later": contract(later)},
                                           sort_keys=True, separators=(",", ":"))
            for name, (earlier, later) in cases.items()}


def read_proposal(payload, earlier, later, indexed=False, final_line=False):
    try:
        proposed = json.loads(payload)
    except (ValueError, TypeError):
        if final_line and type(payload) is str:
            lines = [line.strip() for line in payload.splitlines() if line.strip() and line.strip() != "```"]
            if lines:
                return read_proposal(lines[-1], earlier, later, indexed)
        return None, False
    if proposed is None:
        return None, True
    olds, news = visible(earlier)[0], visible(later)[0]
    if indexed:
        if (type(proposed) is not list or len(proposed) != len(olds) or any(type(i) is not int for i in proposed)
                or set(proposed) != set(range(len(news)))):
            return None, False
        proposed = dict(zip(olds, (news[i] for i in proposed), strict=True))
    match = matching_roles(olds, news, proposed)
    return match, match is not None


def evaluate(inputs, replies, indexed, retry_folder=None):
    cases = panel()
    if billing.load(inputs) != prompts(cases, indexed):
        raise ValueError("Frozen mapping prompts changed")
    structure = {name: structural(earlier, later) for name, (earlier, later) in cases.items()}
    guessed, valid, spend, truncated, retried = {}, 0, 0.0, 0, 0
    for name, (earlier, later) in cases.items():
        response = billing.load(replies / f"{name}.json")
        usage = response["usage"]
        spend += cost(usage["prompt_tokens"], usage["completion_tokens"], FLASH)
        cut = response.get("finish_reason") == "length"
        truncated += cut
        if retry_folder is not None and cut:
            response = billing.load(retry_folder / f"{name}.json")
            usage = response["usage"]
            spend += cost(usage["prompt_tokens"], usage["completion_tokens"], FLASH)
            retried += 1
        proposal, conforms = read_proposal(response["text"], earlier, later, indexed, final_line=retry_folder is not None)
        guessed[name] = proposal
        valid += conforms
    reports = {"structural": run(structure), "flash": run(guessed)}
    reference = billing.load(REFERENCE)["cases"]
    arm_summary = {arm: result["summary"]["all"] for arm, result in reports.items()}
    candidate_summary = {"flash": {"output_conforms": valid, "maps": sum(p is not None for p in guessed.values())},
                         "structural": {"maps": sum(p is not None for p in structure.values())}}
    frozen_reference = {name: reference[name]["result"] for name in cases}
    result = {"summary": arm_summary, "candidate_summary": candidate_summary, "estimated_rmb": spend,
              "cases": reports, "proposals": {"structural": structure, "flash": guessed}, "known_mapping": frozen_reference}
    if retry_folder is not None:
        result["response_budget"] = {"initial_truncations": truncated, "retries": retried, "retry_token_limit": 640}
    return result


def live(inputs, replies):
    replies.mkdir(exist_ok=True)
    client = None
    for name, prompt in billing.load(inputs).items():
        path = replies / f"{name}.json"
        if not path.exists():
            client = client if client is not None else Campus(FLASH)
            billing.save(path, client.complete(prompt, f"{replies.name}-{name}", limit=180))


def retry_length(inputs, replies, retry_folder):
    retry_folder.mkdir(exist_ok=True)
    client = None
    for name, prompt in billing.load(inputs).items():
        path = retry_folder / f"{name}.json"
        if not path.exists() and billing.load(replies / f"{name}.json").get("finish_reason") == "length":
            client = client if client is not None else Campus(FLASH, flash_output_cap=640)
            billing.save(path, client.complete(prompt, f"{retry_folder.name}-{name}", limit=640))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--prepare", action="store_true")
    action.add_argument("--live", action="store_true")
    action.add_argument("--record", action="store_true")
    parser.add_argument("--indexed", action="store_true")
    parser.add_argument("--retry-length", action="store_true")
    args = parser.parse_args()
    indexed = args.indexed or args.retry_length
    out = OUT.with_name(f"{OUT.stem}_indexed.json") if indexed else OUT
    inputs = out.with_name(f"{out.stem}_input.json")
    replies = out.with_name(f"{out.stem}_replies")
    retry_folder = out.with_name(f"{out.stem}_retry_replies") if args.retry_length else None
    if args.prepare:
        save_or_check(inputs, prompts(panel(), indexed), True)
    elif args.live:
        if retry_folder is None:
            live(inputs, replies)
        else:
            retry_length(inputs, replies, retry_folder)
    else:
        result = evaluate(inputs, replies, indexed, retry_folder)
        if retry_folder is not None:
            out = out.with_name(f"{out.stem}_retry.json")
        save_or_check(out, result, args.record)
        print(json.dumps({key: result[key] for key in ("summary", "candidate_summary", "estimated_rmb", "response_budget")
                          if key in result}))
