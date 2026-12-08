"""Restart a supplier process and compare durable settlement and authorization."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory

from financial_choice_client import Harness, ToolClosed, Wire
from financial_choice_rpc_experiment import (
    ROOT,
    effects,
    panels,
    rates,
    register,
    update,
)
from financial_choice_supplier import DIALECTS, provision
from finch_release_revalidation import commitment
from sqlite_financial_contract_transfer import billing

OUT = ROOT / "financial_choice_rpc_recovery.json"


def recover(root, bundle, fault):
    issuer, case = "recoverable-authority", "paid-case"
    public = provision(root)
    with Wire(root, issuer, bundle.dialect, public) as wire:
        first = register(wire, case, bundle, rates(bundle, "full"), "joint")
        job = first.prepare("same-attempt")
        assert first.submit(job)["state"] == "queued"
        try:
            first.result("execute", job, fault=fault)
        except ToolClosed:
            code = wire.process.wait(timeout=4)
        else:
            raise AssertionError("The process did not lose its reply")
    assert code == (73 if fault == "before_commit" else 74)
    prior = len(effects(root, case))
    dialect = next(name for name in DIALECTS if name != bundle.dialect)
    with Wire(root, issuer, dialect, public) as reopened:
        try:
            reopened.call(case, first.methods["submit"], attempt=job.attempt, ticket=job.ticket)
        except ValueError:
            old_alias_rejected = 1
        else:
            raise AssertionError("The earlier method unexpectedly survived the dialect change")
        h = Harness(reopened, case, bundle.quote)
        retry = h.submit(job)
        if retry["state"] == "queued":
            result = h.result("execute", job)
        else:
            result = retry
        again = h.result("poll", job)
    ledger = effects(root, case)
    assert result["state"] == again["state"] == "committed"
    assert ledger == {job.attempt: job.action}
    return {"prior_effects": prior, "recovered": 1, "duplicate": 0, "changed_dialect": 1,
            "old_alias_rejected": old_alias_rejected}


def coupled(root, bundle, mode):
    supplier, case = "counterfactual-authority", "pending"
    origin = root / "pending"
    public = provision(origin)
    with Wire(origin, supplier, bundle.dialect, public) as wire:
        h = register(wire, case, bundle, rates(bundle, "full"), mode)
        capability = h.coverage()
        job = h.prepare("pending")
        accepted = h.submit(job)
        observed = h.result("poll", job)
    prefix = commitment((job.ticket, accepted, observed, capability))
    stable = (1,) * len(bundle.quote.required)
    changed = tuple(0 if i == 1 else bit for i, bit in enumerate(stable))
    examples = {}
    for label, truth in (("original", stable), ("later_discount_loss", changed)):
        branch = root / label
        copytree(origin, branch)
        with Wire(branch, supplier, bundle.dialect, public) as independent:
            h = Harness(independent, case, bundle.quote)
            cloned_prefix = commitment((job.ticket, accepted, h.result("poll", job), h.coverage()))
            if cloned_prefix != prefix:
                raise ValueError("A counterfactual branch does not share the authenticated history")
            # The guarantee is revoked after an identical staged job in both histories.
            h.scoped("set_coverage", rates=rates(bundle, "anchor"))
            still_current = h.scoped("audit_coverage", receipt=capability)["current"]
            update(h, bundle, stable, truth)
            result = h.result("execute", job)
        prices = bundle.quote.prices(truth)
        action = effects(branch, case).get(job.attempt)
        examples[label] = {"reference": min(prices, key=prices.__getitem__),
                           "status": result["state"], "old_coverage": still_current,
                           "effect": action, "observed": result["observation"], "reads": result["reads"],
                           "regret": 0 if action is None else prices[action] - min(prices.values())}
    assert not any(result["old_coverage"] for result in examples.values())
    if bundle.family == "crossing_tiers":
        assert len({row["reference"] for row in examples.values()}) == 2
    # The exact signatures share a staged database branch. The request digest itself
    # is not an output because each registration uses a new authority and RPC nonce.
    return {"common_signed_prefix": True, "branches": examples}


def run():
    total = defaultdict(Counter)
    paired, examples = [], {}
    heldout = panels()["heldout"]
    # Study multiple restart histories with a bounded number of new processes.
    picked = heldout[:4]
    with TemporaryDirectory(prefix="choice-authority-restart-") as scratch:
        root = Path(scratch)
        for i, bundle in enumerate(picked):
            for fault in ("before_commit", "after_commit"):
                total[fault].update(cases=1, **recover(root / f"restart-{i}-{fault}", bundle, fault))
            for mode in ("joint", "corners"):
                scope = root / f"pair-{i}-{mode}"
                scope.mkdir()
                result = coupled(scope, bundle, mode)
                examples[f"{bundle.family}/{mode}"] = result
                paired.append((bundle.family, mode, result))
    for family, mode, result in paired:
        for branch in result["branches"].values():
            total[f"{family}/{mode}"].update(branches=1, effects=int(branch["effect"] is not None),
                                             unresolved=int(branch["effect"] is None),
                                             wrong=int(branch["regret"] > 0))
    return json.loads(json.dumps({"totals": total, "paired_examples": examples}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    data = run()
    if args.record:
        billing.save(OUT, data)
    elif billing.load(OUT) != data:
        raise ValueError("The tool restart replay changed")
    print(json.dumps(data["totals"]))
