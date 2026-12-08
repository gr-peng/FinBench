"""Process-level controls for signed substitution, summary composition and failures."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from financial_choice_client import Harness, ToolClosed, Wire
from financial_choice_market_experiment import market_offer, purchase_ledger
from financial_choice_proof import Alternative, Quote, Tier
from financial_choice_rpc_experiment import ROOT, Bundle, effects, register, update
from financial_choice_supplier import provision
from sqlite_financial_contract_transfer import billing

OUT = ROOT / "financial_choice_delegate_boundary.json"
ROLES = ("early", "late")
QUOTE = Quote("local-alternative-audit", ROLES, 21, (Alternative("alpha", 5, (Tier(5, 1, (1, 0)),)),
                                                   Alternative("beta", 5, (Tier(8, 1, (0, 1)),))))
BUNDLE = Bundle(QUOTE, ("first-alpha", "first-beta"), ("later-alpha", "later-beta"), {}, "development", "invoice", ())
CASE = "approved"
CATALOG = [("entire-scope", "aggregate", ROLES, 5)]


def setup(wire, *, choices, active=(1, 1), delegation=("skip", "alpha", "beta")):
    h = register(wire, CASE, BUNDLE, {}, "demand_prune", procurement={
        "cap": 6, "allowed": ("aggregate",), "rank": "scope",
    }, catalog=CATALOG, delegation={"actions": delegation, "stage": "atomic"})
    update(h, BUNDLE, (1, 1), active)
    pending = h.prepare("attempt", choices=choices)
    assert h.submit(pending)["state"] == "queued"
    return h, pending


def snapshot(root, response, pending):
    ledger = purchase_ledger(root / f"{CASE}.db")
    return {"preferred": pending.action, "authorized": pending.choices, "status": response["state"],
            "posted_action": response["posted_action"], "invoice": sum(row[4] for row in ledger),
            "effects": len(effects(root, CASE)), "purchases": len(ledger)}


def substitute(root, *, old_skip, limited):
    public = provision(root)
    with Wire(root, "boundary", "invoice", public) as wire:
        choice = ("skip",) if old_skip else ("alpha", "skip")
        if not limited:
            choice = QUOTE.actions
        active = (0, 0) if old_skip else (1, 1)
        h, pending = setup(wire, choices=choice, active=active)
        saved = market_offer(h, pending)
        update(h, BUNDLE, active, (0, 1))
        response = h.result("execute", pending, market_offer=saved)
    return snapshot(root, response, pending)


def crash(root, fault):
    public = provision(root)
    with Wire(root, "boundary", "invoice", public) as first:
        h, pending = setup(first, choices=("alpha", "beta"))
        signed = market_offer(h, pending)
        update(h, BUNDLE, (1, 1), (0, 1))
        try:
            h.result("execute", pending, market_offer=signed, fault=fault)
        except ToolClosed:
            exit_code = first.process.wait(timeout=5)
        else:
            raise ValueError("Expected a real process interruption")
    prior = {"effects": len(effects(root, CASE)), "purchases": len(purchase_ledger(root / f"{CASE}.db"))}
    with Wire(root, "boundary", "allocation", public) as retried:
        h = Harness(retried, CASE, QUOTE)
        outcome = h.result("execute", pending, market_offer=signed)
        assert h.result("poll", pending)["posted_action"] == "beta"
    return {"exit": exit_code, "prior": prior, "after": snapshot(root, outcome, pending)}


def run():
    with TemporaryDirectory(prefix="bounded-action-delegation-") as tmp:
        root = Path(tmp)
        branches = {f"{prior}/{setting}": substitute(root / f"{prior}-{setting}", old_skip=prior == "skip",
                                                    limited=setting == "restricted")
                    for prior in ("alpha", "skip") for setting in ("restricted", "authorized")}
        crises = {fault: crash(root / fault, fault) for fault in ("before_commit", "after_commit")}
    return json.loads(json.dumps({"alternatives": branches, "crash": crises}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    arguments = parser.parse_args()
    results = run()
    if arguments.record:
        billing.save(OUT, results)
    elif billing.load(OUT) != results:
        raise ValueError("Scoped process recovery changed")
    print(json.dumps(results))
