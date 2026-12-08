"""Exercise two feasible paid reservations with different downstream fees."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from financial_choice_budget_reference_experiment import bundle_for
from financial_choice_catalog_shocks_verify import Worlds
from financial_choice_client import Wire
from financial_choice_market import Product
from financial_choice_proof import UNKNOWN, Alternative, Quote, Tier
from financial_choice_release_availability import expanded_variants
from financial_choice_release_coverage import NATIVE
from financial_choice_release_fee_replay import terminal_charge, terminal_plan
from financial_choice_release_frontier import LocalProof, encode, priced_reply
from financial_choice_release_option_native import Layout, layouts
from financial_choice_release_policy_learning import BUY, Wallet, afford, availability, execute, tape
from financial_choice_release_signal_native import PREMIUM, menus
from financial_choice_retry_experiment import Episode, Phase
from financial_choice_route_transfer import save_or_check
from financial_choice_route_transfer_panel import Snapshot
from financial_choice_rpc_experiment import ROOT
from financial_choice_supplier import DIALECTS, provision
from sqlite_financial_contract_transfer import billing

OUT = ROOT / "financial_choice_release_post_query.json"
AUDIT = ROOT / "financial_choice_release_post_query_audit.json"


def prefer_full_cost(layout, reply, surplus, alternatives):
    proof = LocalProof(layout)
    products = tuple(Product(f"priced-{i}", "aggregate", tuple(sorted(proof.scope(mask))), fee)
                     for i, (mask, fee) in enumerate(json.loads(reply)))
    costs = []
    for hold, feasible in enumerate(alternatives):
        if feasible:
            planner, plan = terminal_plan(layout, products, hold, surplus)
            if plan is None:
                raise ValueError("The projected route lost its certified settlement")
            costs.append((plan.cost / planner.worlds + PREMIUM * bool(hold), hold))
    return min(costs)[1] if costs else 0


def fixture():
    roles = ("shared", "left", "right")
    quote = Quote("shared-role-release", roles, 20, (Alternative("pay", 2, (Tier(2, 3, (1, 1, 1)),)),))
    old = (Product("old-left", "aggregate", roles[:2], 2), Product("old-right", "aggregate", (roles[0], roles[2]), 2))
    snapshot = Snapshot(quote.name, "shared-role", quote, quote.actions, (UNKNOWN,) * 3, {}, old, (4, 4, 4))
    phase = Phase("settle", 4, tuple(term.body for term in old), (0, 0, 0), (1, 1, 1), coverage={})
    case = Episode(quote.name, bundle_for(quote, "invoice"), snapshot.family, {}, quote.actions, 4, 0, (phase,))
    worlds = Worlds(snapshot)
    return Layout(case, snapshot, worlds, old, worlds.all, 0)


def run(root, dialect):
    layout, public = fixture(), provision(root)
    rows = {}
    wallet = Wallet(3, 1)
    with Wire(root, f"cost-choice-{dialect}", dialect, public) as wire:
        for turn, fees in enumerate(((1, 2), (2, 1))):
            actual = tuple(Product(role, "aggregate", (role,), fee) for role, fee in zip(("left", "right"), fees, strict=True))
            for mode, rank in (("first-feasible", None), ("full-cost", prefer_full_cost)):
                outcome, truth, omitted, settled, fee = execute(
                    wire, layout, mode, turn, ("shared-field", None, actual), wallet, BUY, select_hold=rank,
                )
                if not omitted or not settled or afford(truth, wallet.cash - wallet.fee) != (False, True, True):
                    raise ValueError("The settlement trade-off fixture lost its paired feasibility")
                rows[f"{fees[0]}-{fees[1]}/{mode}"] = {"held": outcome.hold, "fee": fee, "settled": settled}
    return rows


def audit(signed):
    totals, by_tape = defaultdict(Counter), defaultdict(list)
    for key, row in signed["rows"].items():
        case, turn, mode = key.split("/")
        if row[1] == BUY:
            by_tape[case, int(turn)].append(mode)
    for layout in layouts():
        name = layout.case.name
        if name not in signed["cases"]:
            continue
        _, announced = menus(layout, full=False)
        releases = {tag: offers for tag, _, offers, _ in expanded_variants(layout, announced)}
        for turn, (_, wallet, tag) in enumerate(tape(layout, signed["profile"], 0, signed["length"])):
            terms = releases[tag]
            extra = wallet.cash - wallet.fee
            alternatives = afford(availability(layout, terms), extra)
            first = next((i for i, feasible in enumerate(alternatives) if feasible), None)
            if first is None:
                continue
            selected = prefer_full_cost(layout, priced_reply(layout, terms), extra, alternatives)
            debit = terminal_charge(layout, terms, first, extra)[1]
            rerouted = terminal_charge(layout, terms, selected, extra)[1]
            for mode in ("all", *by_tape[name, turn]):
                totals[mode].update(cases=1, changed=selected != first, saved=debit - rerouted)
    return {"layouts": signed["cases"], "comparison": totals}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    if args.audit:
        report, path = audit(billing.load(NATIVE)), AUDIT
    else:
        with TemporaryDirectory(prefix="signed-post-query-economics-") as scratch:
            invoice, allocation = (run(Path(scratch) / dialect, dialect) for dialect in DIALECTS)
        if invoice != allocation:
            raise ValueError("Evidence ranking depended on tool interface")
        report, path = invoice, OUT
    save_or_check(path, report, args.record)
    print(encode(report))
