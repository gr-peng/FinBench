"""Compare catalogue identity with a paid read of surviving old evidence terms."""

import argparse
import json
import sqlite3
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
from itertools import combinations, product
from pathlib import Path
from tempfile import TemporaryDirectory

from financial_choice_catalog_shocks import republish
from financial_choice_client import Wire
from financial_choice_market import Product
from financial_choice_release_drift_native import MEMBERSHIP, READS, read_membership, variants
from financial_choice_release_option_native import audit_release_case, layouts, prepare_release_case, settle_release_case
from financial_choice_release_signal_native import PREMIUM, Proofs, Signal, menus, policy, run_signal_path
from financial_choice_reservation_ledger import SIGNAL_RECEIPT
from financial_choice_route_transfer import save_or_check
from financial_choice_rpc_experiment import ROOT
from financial_choice_supplier import DIALECTS, provision
from finch_release_revalidation import commitment

OUT = ROOT / "financial_choice_release_availability.json"
NATIVE = ROOT / "financial_choice_release_availability_native.json"
BOUNDED = ROOT / "financial_choice_release_availability_bounded.json"
BOUNDED_NATIVE = ROOT / "financial_choice_release_availability_bounded_native.json"
READ_FEE = 1


def surviving(terms, old):
    """Check each historical package's scope and maximum price on the future menu."""
    return tuple(any(now.fee <= former.fee and set(former.roles) <= set(now.roles)
                     for now in terms) for former in old)


def cover_at_strike(terms, former):
    required = frozenset(former.roles)
    covered = {frozenset(): 0}
    for term in terms:
        reveals = required.intersection(term.roles)
        if reveals:
            for seen, cost in tuple(covered.items()):
                merged, paid = seen | reveals, cost + term.fee
                if paid <= former.fee and paid < covered.get(merged, former.fee + 1):
                    covered[merged] = paid
    return required in covered


def portfolio_surviving(terms, old):
    return tuple(cover_at_strike(terms, former) for former in old)


def reserve_for_availability(answer):
    if answer.count(False) != 1:
        return 0
    return answer.index(False) + 1


def expanded_variants(layout, announced):
    yield from variants(layout, announced)
    a, b = layout.old
    yield "unlisted-alias-b", None, republish((a,), ()), {"affected": "b", "rebuild": "withdrawn"}
    revised = republish((replace(a, fee=a.fee + 1), b), ())
    yield "unlisted-repriced", None, revised, {"affected": "a", "rebuild": "rebuilt"}
    combined = Product("combined", "aggregate", tuple(sorted(set(a.roles) | set(b.roles))), layout.price)
    yield "unlisted-combined", None, (combined,), {"affected": "a", "rebuild": "rebuilt"}
    for removed in (a, b):
        keep = b if removed is a else a
        split = tuple(Product(f"split-{i}", "aggregate", (role,), 1) for i, role in enumerate(removed.roles))
        affected = "a" if removed is a else "b"
        yield "unlisted-split-" + affected, None, (keep, *split), {"affected": affected, "rebuild": "rebuilt"}
        if keep.fee >= 2 and len(keep.roles) >= 2:
            pieces = (Product("only-split-head", "aggregate", keep.roles[:1], 1),
                      Product("only-split-tail", "aggregate", keep.roles[1:], keep.fee - 1))
            yield "unlisted-split-only-" + affected, None, pieces, {"affected": affected, "rebuild": "withdrawn"}


def follow(tree, labels):
    paid = 0
    fees = {signal.name: signal.fee for signal in READS}
    while tree.signal:
        paid += fees[tree.signal]
        tree = dict(tree.next)[labels[tree.signal]]
    return tree.hold, paid


def plan_holds(actual, old):
    return {"availability": surviving(actual, old), "portfolio": portfolio_surviving(actual, old)}


def bounded_actions(actual, layout, cash):
    """Report which reservations admit full historical scope within two orders and the wallet."""
    required = {role for term in layout.old for role in term.roles}
    answers = []
    for held in ((), layout.old[:1], layout.old[1:]):
        cap = min(layout.price, cash - (PREMIUM if held else 0))
        effective = republish(held, actual)
        answers.append(any(sum(term.fee for term in order) <= cap
                           and required <= {role for term in order for role in term.roles}
                           for size in (1, 2) for order in combinations(effective, size)))
    return tuple(answers)


def select_hold(mode, answer):
    if mode == "bounded":
        return next((hold for hold, works in enumerate(answer) if works), 0)
    return reserve_for_availability(answer)


def run(cases, *, bounded=False):
    totals, differences = defaultdict(Counter), defaultdict(Counter)
    modes = ("coarse", "membership", "availability", "portfolio", "paid_oracle")
    if bounded:
        modes += ("bounded",)
    for layout, extra, fee in product(cases, (3, 4), (0, READ_FEE, PREMIUM)):
        cash = layout.price + extra
        _, announced = menus(layout, full=False)
        direct, _ = policy(layout, announced, cash, "exact", signals=READS)
        after_read, _ = policy(layout, announced, cash - fee, "exact", signals=READS)
        for tag, branch, actual, outside in expanded_variants(layout, announced):
            group = "listed" if branch is not None else tag
            labels = outside if branch is None else {s.name: s.labels[branch] for s in READS}
            base_hold, base_fee = follow(direct, labels)
            id_hold, id_fee = (0, 0) if branch is None else follow(after_read, labels)
            holds = {"coarse": (base_hold, base_fee), "membership": (id_hold, id_fee + fee)}
            holds.update((name, (reserve_for_availability(answer), fee))
                         for name, answer in plan_holds(actual, layout.old).items())
            if bounded:
                answer = bounded_actions(actual, layout, cash - fee)
                holds["bounded"] = select_hold("bounded", answer), fee
            truth = Proofs(layout, (actual,))
            # The upper bound has exact branch information at the same fee as the single-read arms.
            oracle = max(range(3), key=lambda hold: (truth.truth(0, hold, cash - fee), -int(bool(hold))))
            holds["paid_oracle"] = oracle, fee
            realized = {}
            for mode, (hold, paid) in holds.items():
                premium = PREMIUM if hold else 0
                result = truth.truth(0, hold, cash - paid)
                realized[mode] = result
                totals[extra, fee, group, mode].update(cases=1, settled=result, advance=paid + premium)
            if bounded:
                if any(answer) and not realized["bounded"]:
                    raise ValueError("An affordable historical scope did not preserve feasibility")
                differences[extra, fee, group].update(
                    bounded_below_paid_oracle=realized["paid_oracle"] and not realized["bounded"],
                )
            differences[extra, fee, group].update(
                rescued=realized["availability"] and not realized["coarse"],
                lost=realized["coarse"] and not realized["availability"],
                below_paid_oracle=realized["paid_oracle"] and not realized["availability"],
                portfolio_below_paid_oracle=realized["paid_oracle"] and not realized["portfolio"],
            )
    return {"layouts": len(cases), "summary": {
        f"cash-{extra}/fee-{fee}/{group}": {
            **{mode: totals[extra, fee, group, mode] for mode in modes},
            "paired": differences[extra, fee, group],
        } for extra, fee, group in differences}}


def label(answer):
    return "".join("1" if available else "0" for available in answer)


def execute(wire, layout, announced, subjects, extra, variant, mode):
    tag, branch, actual, outside = variant
    cash = layout.price + extra
    identity = f"{layout.case.name}-{extra}-{tag}-{mode}"
    signals = (*READS, MEMBERSHIP, *subjects)
    expected = plan_holds(actual, layout.old)
    if any(s.name == "bounded" for s in subjects):
        expected["bounded"] = bounded_actions(actual, layout, cash - READ_FEE)
    private = None if branch is not None else (actual, {**outside, "membership": "unlisted",
                                                        **{name: label(value) for name, value in expected.items()}})
    options = {s.name: {"fee": s.fee, "labels": s.labels} for s in signals}
    h, episode, _ = prepare_release_case(wire, identity, layout, announced, cash, branch, PREMIUM, 1,
                                         full=False, signals=options, outside=private)
    offers = {body[4]: (body, mark) for body, mark in h.scoped("catalogue_release_signal_offers")["offers"]}
    reads, hold = [], 0
    if mode in expected:
        offer = offers[mode]
        receipt = h.scoped("read_catalogue_release_signal", name=mode, offer=offer)["receipt"][0]
        if (receipt[:3] != [SIGNAL_RECEIPT, commitment(offer), mode]
                or len(receipt[3]) != len(expected[mode]) or set(receipt[3]) - {"0", "1"} or receipt[-1] != READ_FEE):
            raise ValueError("Availability read was inconsistent with the quoted query")
        hold = select_hold(mode, tuple(value == "1" for value in receipt[3]))
        reads.append((mode, receipt[3], READ_FEE))
    else:
        if mode == "membership":
            reads.append(read_membership(h, offers[MEMBERSHIP.name]))
        if not reads or reads[0][1] == "listed":
            tree, _ = policy(layout, announced, cash - sum(fee for _, _, fee in reads), "exact", signals=READS)
            hold, path = run_signal_path(h, tree, offers, READS)
            reads.extend(path)
    paid = sum(fee for _, _, fee in reads)
    names = (layout.old[hold - 1].name,) if hold else ()
    advance = paid + (PREMIUM if hold else 0)
    result, business = settle_release_case(h, episode, names, advance)
    raw_digest = commitment(tuple(p.body for p in actual))
    verified = Proofs(layout, (actual,)).truth(0, hold, cash - paid)
    settled = audit_release_case(h, episode, layout, result, business, (raw_digest,), 0, names, PREMIUM, advance, verified)
    with closing(sqlite3.connect(f"{(wire.root / (identity + '.db')).as_uri()}?mode=ro", uri=True)) as db:
        rows = db.execute("SELECT name,label,fee FROM catalogue_release_signal_reads ORDER BY rowid").fetchall()
    if rows != reads or (mode in expected and rows != [(mode, label(expected[mode]), READ_FEE)]):
        raise ValueError("Physical observations did not match the published availability")
    return {"settled": settled, "advance": advance, "total_fee": advance + business}


def replay(root, dialects, cases, bounded):
    public = provision(root)
    modes = ("coarse", "membership", "availability", "portfolio")
    if bounded:
        modes += ("bounded",)
    rows, totals = {}, defaultdict(Counter)
    for i, layout in enumerate(cases):
        _, announced = menus(layout, full=False)
        for offset, extra in enumerate((3, 4)):
            subjects = tuple(Signal(name, READ_FEE, tuple(label(plan_holds(terms, layout.old)[name]) for terms in announced))
                             for name in ("availability", "portfolio"))
            cash = layout.price + extra - READ_FEE
            if bounded:
                subjects += (Signal("bounded", READ_FEE, tuple(label(bounded_actions(terms, layout, cash))
                                                              for terms in announced)),)
            dialect = dialects[(i + offset) % len(dialects)]
            with Wire(root, f"availability-{i}-{extra}-{dialect}", dialect, public, response_timeout=60) as wire:
                for variant, mode in product(expanded_variants(layout, announced), modes):
                    entry = execute(wire, layout, announced, subjects, extra, variant, mode)
                    tag = variant[0]
                    rows[f"{layout.case.name}/{extra}/{tag}/{mode}"] = entry
                    group = tag if tag.startswith("unlisted") else "listed"
                    totals[extra, group, mode].update(cases=1, **entry)
    return {"layouts": [layout.case.name for layout in cases], "rows": rows, "summary": {
        f"cash-{extra}/{group}": {mode: totals[extra, group, mode] for mode in modes} for extra, group, _ in totals}}


def native(cases, *, bounded=False):
    selected = {}
    for layout in cases:
        selected.setdefault(layout.case.group, layout)
    if bounded:
        # Include prior counterexamples to the separate strike-cover read in the diagnostic replay.
        selected.update((layout.case.name, layout) for layout in cases if layout.case.name in ("renewal-10", "rebate-08"))
    dialects = tuple(DIALECTS)
    with TemporaryDirectory(prefix="signed-availability-") as scratch, ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(replay, Path(scratch) / order[0], order, tuple(selected.values()), bounded)
                for order in (dialects, dialects[::-1])]
        first, second = [job.result() for job in jobs]
    if first != second:
        raise ValueError("Availability replay depended on which signed interface was used")
    return first


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--native", action="store_true")
    parser.add_argument("--bounded", action="store_true")
    args = parser.parse_args()
    result = (native if args.native else run)(tuple(layouts()), bounded=args.bounded)
    path = {(False, False): OUT, (False, True): BOUNDED, (True, False): NATIVE, (True, True): BOUNDED_NATIVE}
    save_or_check(path[args.native, args.bounded], result, args.record)
    print(json.dumps(result["summary"]))
