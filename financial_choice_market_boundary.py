"""Check paid-evidence leases, opaque composition and crash recovery in the real worker."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from financial_choice_client import Harness, ToolClosed, Wire
from financial_choice_market_experiment import ROOT, market_offer, purchase_ledger
from financial_choice_proof import Alternative, Quote, Tier
from financial_choice_rpc_experiment import Bundle, effects, register
from financial_choice_supplier import provision
from sqlite_financial_contract_transfer import billing

OUT = ROOT / "financial_choice_market_boundary.json"
ROLES = ("near", "source-a", "source-b")
QUOTE = Quote("evidence-composition", ROLES, 20, (Alternative("select", 6, (Tier(8, 2, (0, 1, 1)),)),))
ITEM = Bundle(QUOTE, ("a1", "b1", "c1"), ("a2", "b2", "c2"), {"near": 1}, "audit", "invoice", ())
CASE = "audit-case"
BOTH = [("combined", "aggregate", ("source-a", "source-b"), 4)]


def initialize(wire, catalog, allowed, *, cap=4, rank="witness"):
    h = register(wire, CASE, ITEM, ITEM.rates, "demand_prune", procurement={"cap": cap, "allowed": allowed, "rank": rank},
                 catalog=catalog)
    job = h.prepare("first")
    assert h.submit(job)["state"] == "queued"
    return h, job


def observe(root, result):
    invoices = purchase_ledger(root / f"{CASE}.db")
    stored = [list(row[1:]) for row in invoices if row[0] == result["attempt"]]
    if result["purchases"] != stored:
        raise ValueError("Published purchase result diverges from the separate ledger")
    return {"result": result["state"], "invoices": invoices, "purchases": len(invoices),
            "payments": sum(row[4] for row in invoices), "effect": effects(root, CASE),
            "market_status": result["market_status"], "visible": result.get("observation")}


def composition(root, kind, rank, together):
    public = provision(root)
    pair = (("first-group", kind, ("source-a",), 2), ("second-group", kind, ("source-b",), 2))
    with Wire(root, "evidence-supplier", "invoice", public) as wire:
        h, job = initialize(wire, BOTH if together else pair, (kind,), rank=rank)
        result = h.result("execute", job, market_offer=market_offer(h, job))
    return observe(root, result)


def rotate(root, how):
    public = provision(root)
    with Wire(root, "evidence-supplier", "allocation", public) as wire:
        h, job = initialize(wire, BOTH, ("aggregate",), cap=6)
        old = market_offer(h, job)
        if how == "price":
            h.scoped("revise_catalog", catalog=[("combined", "aggregate", ("source-a", "source-b"), 5)])
        else:
            h.scoped("set_coverage", rates={"near": 3})
        refused = h.result("execute", job, market_offer=old)
        assert refused["state"] == "evidence_incomplete" and refused["purchases"] == []
        retried = h.prepare("reuse-old")
        h.submit(retried)
        stale = h.result("execute", retried, market_offer=old)
        assert stale["state"] == "evidence_incomplete" and stale["purchases"] == []
        renewed = h.prepare("current-offer")
        h.submit(renewed)
        fresh = h.result("execute", renewed, market_offer=market_offer(h, renewed))
        assert fresh["state"] == "committed"
    return {"stale": refused["state"], "repeat_same_offer": stale["state"], "refetch_verified": observe(root, fresh)}


def prune(root):
    public = provision(root)
    with Wire(root, "evidence-supplier", "invoice", public) as wire:
        h, job = initialize(wire, [("irrelevant", "aggregate", ("near",), 2)], ("aggregate",), rank="proof")
        response = h.result("execute", job, market_offer=market_offer(h, job))
        assert response["conditional_proof"]["market_certified_opaque"] == 1
    return observe(root, response)


def recover(root, fault):
    public = provision(root)
    with Wire(root, "evidence-supplier", "allocation", public) as wire:
        h, job = initialize(wire, BOTH, ("aggregate",))
        signed_offer = market_offer(h, job)
        try:
            h.result("execute", job, market_offer=signed_offer, fault=fault)
        except ToolClosed:
            exit_code = wire.process.wait(timeout=4)
        else:
            raise ValueError("The fixture did not interrupt the payment commit")
    before = {"effects": len(effects(root, CASE)), "purchases": len(purchase_ledger(root / f"{CASE}.db"))}
    with Wire(root, "evidence-supplier", "invoice", public) as restarted:
        h = Harness(restarted, CASE, QUOTE)
        collected = h.result("execute", job, market_offer=signed_offer)
        duplicate = h.result("execute", job, market_offer=signed_offer)
        assert duplicate["purchases"] == collected["purchases"]
    return {"exit_code": exit_code, "before": before, "after": observe(root, collected)}


def run():
    with TemporaryDirectory(prefix="premium-evidence-boundary-") as scratch:
        root = Path(scratch)
        composition_rows = {
            "raw_points": composition(root / "raw-pair", "single", "scope", False),
            "opaque_points": composition(root / "opaque-pair", "aggregate", "scope", False),
            "certified_opaque_skip": prune(root / "guarded"),
            "joint_aggregate": composition(root / "joint-opaque", "aggregate", "scope", True),
        }
        rotations = {how: rotate(root / how, how) for how in ("price", "scope")}
        faults = {fault: recover(root / fault, fault) for fault in ("before_commit", "after_commit")}
    return json.loads(json.dumps({"composition": composition_rows, "rotations": rotations, "crash": faults}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    result = run()
    if args.record:
        billing.save(OUT, result)
    elif billing.load(OUT) != result:
        raise ValueError("The paid evidence crash and composition traces changed")
    print(json.dumps(result))
