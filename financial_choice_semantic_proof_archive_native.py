"""Revalidate prior proof receipts across deployments and signed tool interfaces."""

import argparse
import json
import sqlite3
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns

from financial_choice_client import Wire
from financial_choice_market_experiment import market_offer, menu_for
from financial_choice_retry import RETRY_MENU_BUNDLE_MINIMUM
from financial_choice_retry_experiment import audit as audit_ledger
from financial_choice_route_transfer import save_or_check
from financial_choice_rpc_experiment import ROOT, panels, register, update
from financial_choice_semantic_proof_routing import versions
from financial_choice_semantic_tree_native import audit, ep, fixture
from financial_choice_supplier import DIALECTS, provision
from financial_choice_semantic_proof_vault import REFERENCE

OUT = ROOT / "financial_choice_semantic_proof_archive_native.json"
FILING_OUT = OUT.with_name(f"{OUT.stem}_filings.json")


def enqueue(wire, name, row, *, archive=True, transport=False, dominance=False, proof_history=None, before_offer=None):
    history = row.catalogue_history
    semantic = {**history["semantic_uncertainty"], "proof_screen": True}
    if archive:
        semantic["proof_archive"] = True
    if transport:
        semantic["proof_transport"] = True
    if dominance:
        semantic["proof_dominance"] = True
    if proof_history is not None:
        semantic["proof_history"] = proof_history
    archived = {**history, "semantic_uncertainty": semantic}
    phase = row.phases[0]
    provider = register(wire, name, row.bundle, row.rates, "demand_fixed", procurement={
        "cap": row.premium, "allowed": ("aggregate",), "rank": "witness", "defer_aggregate": True,
        "catalogue_history": archived, "semantic_truth": row.semantic_truth,
    }, catalog=phase.catalog, delegation={"actions": row.choices, "stage": RETRY_MENU_BUNDLE_MINIMUM},
        verification_cap=row.ceiling, retry_plan=row.plan)
    provider.scoped("revise_catalog", catalog=phase.catalog)
    if phase.coverage is not None:
        provider.scoped("set_coverage", rates=phase.coverage)
    update(provider, row.bundle, (1,) * len(phase.before), phase.before)
    ticket = provider.prepare(phase.name, choices=row.choices)
    provider.submit(ticket)
    if before_offer is not None:
        before_offer(provider)
    offer = market_offer(provider, ticket)
    update(provider, row.bundle, phase.before, phase.after)
    return provider, ticket, offer


def episode(trial, dialect):
    actual = trial.hypothesis[0]
    return ep(trial, actual, {name: data["answers"][actual][0] for name, data in trial.probes.items()}, dialect, "tree")


def execute(wire, name, trial, previous=None, *, transport=False, dominance=False, alignment=None, elapsed=None,
            proof_history=None, semantic_history=None):
    row, old, bridges = episode(trial, wire.dialect)
    if transport:
        first, positive = bridges[trial.hypothesis[0]]["x"][0]
        phase = row.phases[0]
        after = tuple(int(role != first or not positive) for role in row.bundle.quote.required)
        row = replace(row, phases=(replace(phase, after=after),))
    provider, ticket, lease = enqueue(wire, name, row, transport=transport, dominance=dominance, proof_history=proof_history)
    start = perf_counter_ns() if elapsed is not None else None
    result = provider.result("execute", ticket, market_offer=lease, semantic_proof=previous, semantic_alignment=alignment,
                             semantic_history=semantic_history)
    if elapsed is not None:
        elapsed.append(perf_counter_ns() - start)
    trace = result["conditional_proof"]["market_bundle_symbolic"]
    reference = result.get("semantic_reference")
    audit_row = {**result, "bundle_symbolic": trace}
    total_fee = audit_ledger(wire.root, name, row, [audit_row])
    path = wire.root / f"{name}.db"
    with closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)) as observer:
        stored, = observer.execute("SELECT body FROM semantic_proofs WHERE attempt=?", (ticket.attempt,)).fetchone()
        receipt = json.loads(stored)
        if reference is not None:
            if reference[0] != [REFERENCE, sha256(stored).hexdigest(), receipt[0][-1]]:
                raise ValueError("The reference did not address the committed certificate")
            if "semantic_reference_scope" in result and result["semantic_reference_scope"] != receipt[0][1:3]:
                raise ValueError("Reference metadata did not match the committed certificate")
        elif result["semantic_proof"] != receipt:
            raise ValueError("The advertised optimum did not come from the committed certificate ledger")
    verified = audit(trial, "tree", row, old, bridges, {"chain": [audit_row], "total_fee": total_fee,
                                                       "correct": int(result["state"] == "committed")})
    optimum = receipt[0][-1]
    if (tuple(optimum) if optimum is not None else None) != verified["oracle"]:
        raise ValueError("A stored receipt disagrees with the independent optimum")
    decision = trace["semantic_decision"]
    if decision.get("proof_origin") is not None:
        supplied = [item[0] for item in semantic_history] if semantic_history is not None else [previous]
        proof_origins = [old[0][-2] for old in supplied if old is not None and old[0][0] != REFERENCE]
        addresses = [old[0][1] for old in supplied if old is not None and old[0][0] == REFERENCE]
        if decision["proof_origin"] not in proof_origins and decision.get("archive_reference_address") not in addresses:
            raise ValueError("The receiver attributed a proof to a different source attempt")
        if decision.get("archive_reference_used") and decision.get("proof_issued") == "forwarded":
            if sha256(stored).hexdigest() != decision["archive_reference_address"]:
                raise ValueError("The forwarded certificate was not the one resolved")
    outcome = {key: result[key] for key in ("state", "posted_action", "purchases", "semantic_observations", "verification_debits")}
    metrics = {"proof_reuse": decision["proof_reuse"], "settled": verified["settled"], "fee": total_fee,
               "planning_runs": verified["plan_runs"], "proof_search_states": decision["search_states"],
               "scope_rejections": decision["rejected_by_scope"]}
    if dominance:
        metrics["proof_relation"] = decision.get("proof_relation")
        metrics["receipt_bytes"] = len(json.dumps(receipt, separators=(",", ":")).encode())
    if proof_history is not None:
        metrics.update({key: decision[key] for key in decision if key.startswith("archive_") or key == "proof_issued"})
    if reference is not None:
        metrics["reference"] = reference
        metrics["reference_scope"] = result.get("semantic_reference_scope")
    return receipt, outcome, metrics


def paired(root, earlier_dialect, later_dialect, catalogue):
    public = provision(root)
    receipts = {}
    with Wire(root, f"old-{earlier_dialect}", earlier_dialect, public, response_timeout=45) as source:
        for _, trial in catalogue.values():
            receipts[trial.name], _, _ = execute(source, f"s-{trial.name}", trial)

    details, counts = {}, defaultdict(Counter)
    with Wire(root, f"next-{later_dialect}", later_dialect, public, response_timeout=45) as current:
        for name, (revision, trial) in catalogue.items():
            if revision == "original":
                continue
            original = catalogue[name.removesuffix(revision) + "original"][1]
            for old, new, direction in ((original, trial, "forward"), (trial, original, "reverse")):
                tag = f"{direction[0]}-{trial.name}"
                _, fresh, baseline = execute(current, f"{tag}-screen", new)
                _, reused, result = execute(current, f"{tag}-reuse", new, receipts[old.name])
                if fresh != reused:
                    raise ValueError(f"Reuse changed a signed settlement or ledger for {tag}")
                if result["planning_runs"] > baseline["planning_runs"]:
                    raise ValueError(f"Reuse repeated a terminal proof for {tag}")
                metrics = dict(cases=1, reused=int(result["proof_reuse"] == "reused"),
                               rejected=int(result["proof_reuse"] == "incompatible"),
                               inconclusive=int(result["proof_reuse"] == "inconclusive"),
                               baseline_planning=baseline["planning_runs"], reuse_planning=result["planning_runs"],
                               baseline_states=baseline["proof_search_states"], reuse_states=result["proof_search_states"],
                               settled=result["settled"], fee=result["fee"])
                for group in ("all", direction, f"{direction}-{revision}"):
                    counts[group].update(metrics)
                details[tag] = metrics
    return dict(counts), details


def filing_catalogue():
    """Use the frozen public-filing pricing fixtures with new simulated tool terms."""
    catalogue, provenance = {}, {}
    current = panels()["heldout"]
    for index, source in enumerate(current):
        quote = source.quote
        # The historic bridge's unused y field needs an independent role. Pricing ignores it.
        pricing = replace(quote, required=(*quote.required, "anchor"), choices=tuple(
            replace(choice, tiers=tuple(replace(tier, weights=(*tier.weights, 0)) for tier in choice.tiers))
            for choice in quote.choices
        ), evidence_schema="filing-v2")
        candidates = quote.required[:4]
        budget = 4 + index % 4
        offers = tuple(row for row in menu_for(source, {}) if row[1] == "aggregate")
        query = (("group", 1, ("0", "0", "1", "1")), ("overlap", 1, ("0", "01", "1", "1")))
        name = f"filing-{index:02d}"
        seed = fixture(f"{name}-original", (), query, budget, fields=quote.required, hypotheses=candidates, pricing=pricing)
        original = replace(seed, offers=offers)
        probes = {label: {**probe, "fee": probe["fee"] + 1} for label, probe in original.probes.items()}
        for version, trial in (("original", original), ("probe-fee", replace(original, probes=probes)),
                               ("withdrawal", replace(original, offers=offers[1:]))):
            catalogue[f"{name}-{version}"] = version, replace(trial, name=f"{name}-{version}")
        provenance[name] = {"financial_fields": len(quote.required), "quote_family": source.family, "source": source.provenance}
    return catalogue, provenance


def run(catalogue):
    order = tuple(DIALECTS)
    with TemporaryDirectory(prefix="semantic-proof-archive-") as scratch, ThreadPoolExecutor(max_workers=2) as pool:
        results = [job.result() for job in [pool.submit(paired, Path(scratch) / source, source, target, catalogue)
                                           for source, target in (order, order[::-1])]]
    if results[0] != results[1]:
        raise ValueError("Cross-version proof reuse differed between tool dialects")
    return {"summary": results[0][0], "cases": results[0][1]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--filings", action="store_true")
    args = parser.parse_args()
    if args.filings:
        catalogue, provenance = filing_catalogue()
        report = {**run(catalogue), "provenance": provenance}
    else:
        report = run({case.name: (revision, case) for _, revision, case in versions()})
    save_or_check(FILING_OUT if args.filings else OUT, report, args.record)
    print(json.dumps(report["summary"]))
