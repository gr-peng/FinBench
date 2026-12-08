"""Give the model a fixed verification budget for compressing a historical witness."""

import argparse
import json
from collections import Counter, defaultdict
from itertools import combinations, islice

from campus_api import FLASH, Campus, cost
from financial_choice_branch_history import VERSIONS
from financial_choice_catalog_proof_transfer import check_witness
from financial_choice_certificate_core import (
    PRIOR,
    Core,
    future,
    prepare,
    procure_core,
    public_relevance,
    structural_priority,
)
from financial_choice_route_transfer import save_or_check
from financial_choice_route_transfer_panel import holdout
from financial_choice_rpc_experiment import ROOT
from sqlite_financial_contract_transfer import billing

OUT = ROOT / "financial_choice_certificate_core_model.json"
INPUT = OUT.with_name(f"{OUT.stem}_input.json")
REPLIES = ROOT / f"{OUT.stem}_replies"
MODEL_ARMS = ("flash", "flash_conflict")
EXTRA = 2


def ranked_deletions(structural, priority):
    fields = sorted({role for branch in structural for role in branch}, key=priority)
    return (tuple(scope - frozenset(group) for scope in structural)
            for count in (1, 2) for group in combinations(fields, count))


def failures(proof, scopes):
    return [(branch, missing) for branch, scope in enumerate(scopes) if (missing := proof.miss(branch, scope))]


def conflict(quote, proof, scopes, failure):
    branch, bad = failure
    active = scopes[branch] | proof.flag
    positions = [proof.table.roles[r] for r in sorted(active)]
    anchor = proof.table.worlds[(bad & -bad).bit_length() - 1]
    prices = quote.prices(anchor)
    remaining = {action for action in prices if prices[action] == min(prices.values())}

    def describe(world, offered):
        return {"assignment": dict(zip(quote.required, world, strict=True)), "cheapest": sorted(offered)}

    witness = [describe(anchor, remaining)]
    differences = set()
    for world in proof.table.worlds:
        if not all(anchor[i] == world[i] for i in positions):
            continue
        prices = quote.prices(world)
        options = {action for action in prices if prices[action] == min(prices.values())}
        overlap = remaining & options
        if overlap == remaining:
            continue
        witness.append(describe(world, options))
        differences.update(role for role, a, b in zip(quote.required, anchor, world, strict=True) if a != b)
        remaining = overlap
        if not remaining:
            break
    if remaining or not differences:
        raise ValueError("A rejected semantic claim did not produce an actual conflict")
    return {"branch": branch, "protected_witness_first": witness,
            "must_keep_at_least_one": sorted(differences)}


def scope_arrays(scopes):
    return [sorted(s) for s in scopes]


def fixtures():
    history = billing.load(PRIOR)["layout_results"]
    for snapshot in holdout():
        records = history[snapshot.name]["arms"]
        table, protected, unknown, original, proof = prepare(snapshot, records)
        structural = public_relevance(snapshot, proof)
        if not proof.accepts(structural):
            raise ValueError("The public relevance bound removed a required field")
        greedy, _ = proof.greedy(structural_priority(snapshot.quote))
        if structural != greedy:
            yield snapshot, records, table, protected, unknown, original, proof, structural, greedy


def prompts():
    rows = {}
    for snapshot, records, _, protected, _, original, proof, structural, _ in fixtures():
        seed = next(ranked_deletions(structural, structural_priority(snapshot.quote)))
        missed = failures(proof, seed)
        evidence = ({"conflict": conflict(snapshot.quote, proof, seed, missed[0])}
                    if missed else {"verified": True})
        data = {"quote": snapshot.quote.body,
                "observed": {role: bit for role, bit in zip(snapshot.quote.required, snapshot.state, strict=True)
                             if bit in (0, 1)},
                "offers": [product.body for product in snapshot.offers],
                "historical_policies": [records[label]["plan"] for label in ("fixed", *VERSIONS)],
                "original_witness": {"first": sorted(original.first.scope), "guard": original.guard,
                                     "certified_scopes": scope_arrays(proof.upper)},
                "verified_structural_scopes": scope_arrays(structural), "seed": scope_arrays(seed),
                "historical_cap": min(snapshot.caps), "historical_protected_worlds": protected.bit_count()}
        instruction = (
            "Suggest at most two genuinely smaller sufficient observation sets. Output JSON only "
            '{"candidates":[[["fact-01"]]]}. A candidate has one list per branch in the input, '
            "low and high in that order if there is a guard. Keep only roles from that branch's "
            "verified_structural_scopes. The guard is already observed. The fewest sufficient fields "
            "makes the witness robust to later withdrawals and changes in evidence bundles. "
            "All hidden bits vary independently over worlds consistent with the observed values. In a tier, "
            "all mandatory roles must be true and the sum of weights for true roles must reach the floor. "
            "Each option pays its cheapest qualified tier; if none qualify it pays skip plus its failure fee. "
            "A historical policy protects each world where its original observed fields certify that at least "
            "one action is cheapest in every compatible world, and protection is the union over these policies. "
            "In your proposed observation sets, every cell intersecting that protected union must again have "
            "a common cheapest action. Two worlds with different cheapest sets can agree on all the currently "
            "proposed fields. The checker will retain the verified structural scopes as a fallback. "
            "The later catalogues are not shown. Input JSON:\n"
        )
        prefix = instruction + json.dumps(data, separators=(",", ":"))
        rows[f"{snapshot.name}--flash"] = prefix
        rows[f"{snapshot.name}--flash_conflict"] = prefix + "\nVerification of the seed: " + json.dumps(evidence)
    return rows


def read_candidates(text, structural):
    try:
        parsed = json.loads(text)
    except (TypeError, ValueError):
        return []
    if not isinstance(parsed, dict) or not isinstance(parsed.get("candidates"), list):
        return []
    candidates = []
    for row in parsed["candidates"][:EXTRA]:
        if not isinstance(row, list) or len(row) != len(structural):
            continue
        if any(not isinstance(branch, list) or any(type(value) is not str for value in branch) for branch in row):
            continue
        candidate = tuple(frozenset(branch) for branch in row)
        if all(fields <= upper for fields, upper in zip(candidate, structural, strict=True)):
            candidates.append(candidate)
    return candidates


def combine(proof, accepted):
    branches = []
    for scopes in zip(*accepted, strict=True):
        unique = set(scopes)
        branches.append(tuple(sorted((s for s in unique if not any(a < s for a in unique)),
                                     key=lambda scope: (len(scope), sorted(scope)))))
    return Core(proof.guard, tuple(branches))


def accepted_set(proof, structural, seed, extras):
    accepted = [structural]
    seen = {structural}
    count = Counter()
    for candidate in [seed, *extras]:
        if candidate in seen:
            continue
        seen.add(candidate)
        count["checked"] += 1
        if proof.accepts(candidate):
            count["accepted"] += 1
            accepted.append(candidate)
    return combine(proof, accepted), count


def deterministic(snapshot, proof, seed, structural):
    hints = {}
    for failure in failures(proof, seed):
        hint = conflict(snapshot.quote, proof, seed, failure)
        hints[hint["branch"]] = frozenset(hint["must_keep_at_least_one"])
    candidates = (candidate for candidate in ranked_deletions(structural, structural_priority(snapshot.quote))
                  if candidate != seed and all(candidate[b] & requirement for b, requirement in hints.items()))
    return list(islice(candidates, EXTRA))


def evaluate(*, model):
    if model and billing.load(INPUT) != prompts():
        raise ValueError("Stored prompts changed")
    rows, totals = {}, defaultdict(Counter)
    spend = 0.0
    for snapshot, _, table, protected, unknown, _, proof, structural, greedy in fixtures():
        seed = next(ranked_deletions(structural, structural_priority(snapshot.quote)))
        options = {"static": (proof.as_core(structural), Counter()),
                   "greedy_reference": (proof.as_core(greedy), Counter()),
                   "deterministic": accepted_set(proof, structural, seed, deterministic(snapshot, proof, seed, structural))}
        if model:
            for label in MODEL_ARMS:
                reply = billing.load(REPLIES / f"{snapshot.name}--{label}.json")
                usage = reply["usage"]
                spend += cost(usage["prompt_tokens"], usage["completion_tokens"], FLASH)
                options[label] = accepted_set(proof, structural, seed, read_candidates(reply["text"], structural))
        counts = {label: count for label, (_, count) in options.items()}
        for menu, terms, cap in future(snapshot, unknown, seed="certificate-core-model-v1"):
            feasible = table.possible(menu, cap, protected)
            for label, (core, count) in options.items():
                witness = procure_core(core, terms, cap)
                count.update(revisions=1, transferable=witness is not None, feasible=feasible)
                if witness is not None:
                    if not feasible:
                        raise ValueError("An accepted compression contradicted raw supplier terms")
                    check_witness(table, protected, terms, cap, witness)
        for label, count in counts.items():
            count.update(layouts=1)
            totals[label].update(count)
        rows[snapshot.name] = {"arms": counts, "structural": scope_arrays(structural),
                               "common_candidate": scope_arrays(seed), "greedy": scope_arrays(greedy)}
    return {"summary": totals, "layouts": rows, "estimated_rmb": spend}


def live():
    REPLIES.mkdir(exist_ok=True)
    client = None
    for tag, prompt in billing.load(INPUT).items():
        path = REPLIES / f"{tag}.json"
        if path.exists():
            continue
        if client is None:
            client = Campus(FLASH)
        result = client.complete(prompt, f"certificate-core-{tag}", limit=310)
        billing.save(path, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    switches = parser.add_mutually_exclusive_group()
    switches.add_argument("--prepare", action="store_true")
    switches.add_argument("--live", action="store_true")
    switches.add_argument("--baseline", action="store_true")
    switches.add_argument("--record", action="store_true")
    args = parser.parse_args()
    if args.prepare:
        save_or_check(INPUT, prompts(), True)
    elif args.live:
        live()
    else:
        result = evaluate(model=not args.baseline)
        if not args.baseline:
            save_or_check(OUT, result, args.record)
        print(json.dumps(result["summary"]))
