"""Play the held-out financial receipt protocol over JSONL and a real SQLite WAL."""

import argparse
from dataclasses import replace
from contextlib import closing
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import financial_tool_contract as proto
import sqlite_financial_contract_transfer as transfer


SURFACES = ("numeric", "provenance", "authority")


class Session:
    def __init__(self, database, case, offer, scenario, surface):
        if surface not in SURFACES or scenario not in transfer.OPERATIONS:
            raise ValueError("Select an advertised provider surface and replay scenario")
        self.provider = transfer.Provider(database, case, offer)
        self.scenario, self.surface = scenario, surface
        self.advanced = False
        self.done = False
        self.spent = 0
        self.events = 0
        if scenario != "after_prepare":
            self.provider.mutate(scenario)
        self.provider.atomic()
        self.reset()

    def close(self):
        self.provider.close()

    def reset(self):
        rates = dict.fromkeys(transfer.ROWS, 1)
        if self.surface == "authority":
            rates["all_current"] = 1
        self.contract = proto.Contract(transfer.KEY, self.provider.scope(), self.provider.offer,
                                       proto.standard_channels(transfer.ROWS, rates))
        self.read = set()

    def state(self):
        return dict(tool=self.contract.scope.tool, lease=self.contract.scope.lease,
                    offer=self.provider.offer.body, surface=self.surface, spent=self.spent,
                    prior_amounts={r: c.amount for r, c in zip(transfer.ROWS, self.provider.saved)},
                    channels=list(self.contract.channels), unambiguous_actions=self.contract.admissible())

    def dispatch(self, raw):
        if self.done or not isinstance(raw, dict):
            raise ValueError("A request requires a live SQLite replay")
        operation = raw.get("action")
        if operation == "probe":
            name = raw.get("channel")
            if not isinstance(name, str) or name not in self.contract.channels or name in self.read:
                raise ValueError("Use an advertised unread channel")
            self.spent += 1
            self.events += 1
            self.read.add(name)
            if self.surface == "numeric":
                live = transfer.fetch(self.provider.reader, name).amount
                prior = dict(zip(transfer.ROWS, self.provider.saved))[name].amount
                if prior == live:
                    return dict(amount=live, receipt=None, state=self.state())
                value = False
            else:
                value = self.provider.checked_value(name)
            evidence = self.contract.receipt(f"channel/{self.events}", name, value)
            self.contract.observe(evidence)
            return dict(receipt=evidence, state=self.state())
        if operation == "commit":
            permission = self.contract.authorize(raw.get("decision"))
            if self.scenario == "after_prepare" and not self.advanced:
                self.provider.release()
                self.provider.mutate(self.scenario)
                self.provider.atomic()
                self.advanced = True
            settlement = proto.Settlement(transfer.KEY, self.provider.offer.name, self.provider.scope,
                                          effect=self.provider.persist)
            try:
                decided = settlement.settle(permission)
            except proto.ScopeChanged:
                self.reset()
                return dict(status="lease_expired", state=self.state())
            optimum = transfer.decide(self.provider.offer, self.provider.current())
            self.done = True
            self.provider.release()
            if self.provider.committed_action() != decided:
                raise ValueError("The action was not retained after the commit")
            return dict(status="settled", action=decided, correct=decided == optimum, spent=self.spent)
        if operation == "defer":
            self.done = True
            self.provider.release()
            return dict(status="deferred", spent=self.spent)
        raise ValueError("Expected probe, commit, or defer")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--surface", choices=SURFACES, default="authority")
    parser.add_argument("--scenario", choices=transfer.OPERATIONS, default="after_prepare")
    parser.add_argument("--case", type=int, default=0)
    args = parser.parse_args()
    config, _, groups, _ = transfer.billing.inputs()
    matches = [pair for section in groups.values() for pair in section if pair[1]["saving"] > 0]
    quotes = transfer.billing.offers(matches, [transfer.ROWS], config["invoice_ticks_per_unit"])
    cases, _ = transfer.panel()
    if not 0 <= args.case < len(cases):
        parser.error("Choose a registered SEC case number")
    with TemporaryDirectory(prefix="receipt-session-") as scratch, closing(Session(
        Path(scratch) / "stage.sqlite", cases[args.case],
        replace(quotes[args.case % len(quotes)], name=f"live/{args.case}/{args.scenario}"),
        args.scenario, args.surface,
    )) as session:
        print(json.dumps(session.state()), flush=True)
        for line in sys.stdin:
            try:
                event = session.dispatch(json.loads(line))
            except (KeyError, TypeError, ValueError) as error:
                event = dict(error=str(error), state=session.state())
            print(json.dumps(event), flush=True)
            if session.done:
                break


if __name__ == "__main__":
    main()
