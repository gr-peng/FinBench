"""Stress-test paid release checks when evidence can expire before restoration."""

import argparse
import json
import sqlite3
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass, replace
from itertools import combinations, product
from pathlib import Path
from tempfile import TemporaryDirectory

from financial_choice_branch_native import TRACES as PRIOR, terminal_snapshot
from financial_choice_catalog_shocks import republish
from financial_choice_catalog_shocks_verify import Worlds
from financial_choice_client import Wire
from financial_choice_market import Product
from financial_choice_market_experiment import market_offer
from financial_choice_proof import UNKNOWN
from financial_choice_reservation_ledger import CHECK_OFFER, CHECK_RECEIPT
from financial_choice_retry import RETRY_MENU_BUNDLE_MINIMUM
from financial_choice_retry_experiment import Episode, audit
from financial_choice_route_transfer import save_or_check
from financial_choice_route_transfer_native import panel
from financial_choice_route_transfer_panel import Snapshot
from financial_choice_rpc_experiment import ROOT, register, update
from financial_choice_supplier import DIALECTS, provision
from finch_release_revalidation import commitment
from sqlite_financial_contract_transfer import billing

OUT = ROOT / "financial_choice_release_option_native.json"
OFFLINE = OUT.with_name(f"{OUT.stem}_offline.json")
FULL = OUT.with_name(f"{OUT.stem}_full.json")
PRICE_STRESS = OUT.with_name(f"{OUT.stem}_price_stress.json")
CHECK_FEE = 1
PREMIUM = 1
MODES = ("unread", "always_check", "ignore_cash", "budgeted", "route_witness", "scope_witness", "two_reservations")


@dataclass(frozen=True)
class Layout:
    case: Episode
    snapshot: Snapshot
    worlds: Worlds
    old: tuple[Product, Product]
    required: int
    prefix_fee: int

    @property
    def price(self):
        return sum(p.fee for p in self.old)


def layouts():
    cases = {case.name: case for case in panel(terminal_evidence=True)}
    prior = {row["episode"]: row["modes"][RETRY_MENU_BUNDLE_MINIMUM] for row in billing.load(PRIOR)
             if row["episode"] in cases and row["arm"] == "adaptive_all"}
    for name, case in cases.items():
        trace = prior[name]
        if not trace["correct"]:
            continue
        snapshot = terminal_snapshot(case, trace)
        worlds = Worlds(snapshot)
        actual = case.phases[0].after
        ordered = tuple(product(*((0, 1) if bit == UNKNOWN else (bit,) for bit in snapshot.state)))
        actual_mask = 1 << ordered.index(actual)
        pairs = sorted(combinations(snapshot.offers, 2), key=lambda pair: (sum(p.fee for p in pair), tuple(p.name for p in pair)))
        for a, b in pairs:
            support_a, support_b = (worlds.support(frozenset(p.roles)) for p in (a, b))
            required = worlds.support(frozenset((*a.roles, *b.roles)))
            if required & actual_mask and required & ~support_a and required & ~support_b:
                yield Layout(case, snapshot, worlds, (a, b), required, case.ceiling - snapshot.caps[0])
                break


def menus(layout, mode, *, full=False):
    source = layout.snapshot.offers if full else layout.old
    revised = tuple(tuple(p for p in source if p != withdrawn) for withdrawn in layout.old)
    return tuple(republish(source, menu) for menu in revised) if mode == "reissued" else revised


def evaluation(layout, revised, cash, *, witness=None, premium=PREMIUM):
    options = ((), (layout.old[0],), (layout.old[1],), layout.old)
    if witness == "route":
        required_terms = {(frozenset(p.roles), p.fee) for p in layout.old}

        def possible(catalogue, cap):
            offered = {(frozenset(p.roles), p.fee) for p in catalogue}
            return cap >= layout.price and required_terms <= offered
    elif witness == "scope":
        needed = {r for p in layout.old for r in p.roles if layout.snapshot.state[layout.worlds.roles[r]] == UNKNOWN}

        def possible(catalogue, cap):
            return any(sum(p.fee for p in order) <= cap and needed <= {r for p in order for r in p.roles}
                       for size in (1, 2) for order in combinations(catalogue, size))
    else:
        def possible(catalogue, cap):
            return cap >= 0 and layout.worlds.possible(catalogue, cap, layout.required)

    return tuple(tuple(tuple(possible(republish(option, menu), min(layout.price, cash - len(option) * premium - fee))
                             for option in options) for menu in revised) for fee in (0, CHECK_FEE))


def plan(mode, truth, public):
    basis = public.get(mode, truth)
    unpaid, paid = basis
    free_best = max(range(3), key=lambda index: (sum(row[index] for row in unpaid), -index))
    direct = sum(row[free_best] for row in unpaid)
    if mode == "two_reservations":
        reserve = max(range(4), key=lambda index: (sum(row[index] for row in unpaid), -index))
        return False, (reserve, reserve)
    hypothetical = sum(any(row[:3]) for row in unpaid)
    funded = sum(any(row[:3]) for row in paid)
    wants_check = (mode == "always_check" or (mode == "ignore_cash" and hypothetical > direct)
                   or (mode in ("budgeted", "route_witness", "scope_witness") and funded > direct))
    if not wants_check:
        return False, (free_best, free_best)
    return True, tuple(max(range(3), key=lambda index: (row[index], -index)) for row in paid)


def regimes(layout, *, full=False):
    for rebuild in ("withdrawn", "reissued"):
        revised = menus(layout, rebuild, full=full)
        for label, cash in (("tight", layout.price + PREMIUM), ("funded", layout.price + PREMIUM + CHECK_FEE)):
            matrix = evaluation(layout, revised, cash)
            witness = {"route_witness": evaluation(layout, revised, cash, witness="route"),
                       "scope_witness": evaluation(layout, revised, cash, witness="scope")}
            yield rebuild, label, revised, cash, matrix, witness


def describe_panel(panel_cases):
    overview, effect, scenarios = Counter(), defaultdict(Counter), defaultdict(Counter)
    for case in panel_cases:
        overview[case.case.group] += 1
        for kind, label, _, _, truth, witness in regimes(case):
            for mode in MODES:
                check, actions = plan(mode, truth, witness)
                for branch, option in enumerate(actions):
                    effect[kind, label, mode].update(branches=1, certified=truth[int(check)][branch][option], checked=check)
        for mode in ("withdrawn", "reissued"):
            original = menus(case, mode, full=True)
            truth = evaluation(case, original, case.price + PREMIUM + CHECK_FEE)
            cash = case.price + PREMIUM + CHECK_FEE
            witness = {"route_witness": evaluation(case, original, cash, witness="route"),
                       "scope_witness": evaluation(case, original, cash, witness="scope")}
            for policy in MODES:
                check, actions = plan(policy, truth, witness)
                settled = sum(truth[int(check)][branch][option] for branch, option in enumerate(actions))
                scenarios[mode, policy].update(layouts=1, checked=check, certified=settled)
    return {"families": overview,
            "projected": {kind: {label: {mode: effect[kind, label, mode] for mode in MODES}
                                  for label in ("tight", "funded")} for kind in ("withdrawn", "reissued")},
            "full_catalogue_control": {kind: {mode: scenarios[kind, mode] for mode in MODES}
                                       for kind in ("withdrawn", "reissued")}}


def prepare_release_case(wire, identity, layout, revised, cash, branch, premium, slots, *, full, signals=None,
                         outside=None):
    case = layout.case
    phase = case.phases[0]
    bundle = replace(case.bundle, dialect=wire.dialect)
    prefix = tuple(r for r, bit in zip(layout.snapshot.quote.required, layout.snapshot.state, strict=True) if bit != UNKNOWN)
    initial = tuple(p.body for p in (layout.snapshot.offers if full else layout.old))
    branch_catalogues = tuple(tuple(p.body for p in menu) for menu in revised)
    manifest = tuple(commitment(menu) for menu in branch_catalogues)
    history = {"cap": layout.price, "prefix": prefix, "prefix_recovery": "reread",
               "policies": [{"fixed": [p.name for p in layout.old]}]}
    reservation = {"premium": premium, "ttl": 1, "cap": slots * premium, "shared_cash": True}
    timing = {"catalogues": manifest, "branch": branch}
    if outside is not None:
        if signals is None or branch is not None:
            raise ValueError("An unannounced catalogue needs an authenticated partial signal menu")
        actual, labels = outside
        live_catalogue = tuple(p.body for p in actual)
        timing["outside"] = labels
    else:
        live_catalogue = branch_catalogues[branch]
    if signals is None:
        reservation["release_check"] = {**timing, "fee": CHECK_FEE}
    else:
        reservation["release_signals"] = {**timing, "options": signals}
    phase = replace(phase, ordinary=layout.prefix_fee + layout.price, catalog=live_catalogue,
                    coverage={role: phase.coverage[role] for role in prefix})
    episode = replace(case, bundle=bundle, phases=(phase,), rates={role: case.rates[role] for role in prefix},
                      premium=layout.price,
                      headroom=layout.prefix_fee + cash - phase.ordinary, initial_catalogue=initial,
                      catalogue_history=history)
    h = register(wire, identity, bundle, episode.rates, episode.demand, catalog=initial,
                 procurement={"cap": episode.premium, "rank": "witness", "allowed": ("aggregate",),
                              "defer_aggregate": True, "catalogue_history": history, "catalogue_reservation": reservation},
                 delegation={"actions": episode.choices, "stage": RETRY_MENU_BUNDLE_MINIMUM},
                 verification_cap=episode.ceiling, retry_plan=episode.plan)
    return h, episode, manifest


def settle_release_case(h, episode, names, advance_fee, *, after_publication=None):
    phase, = episode.phases
    bundle = episode.bundle
    if names:
        offer = h.scoped("reservation_offer")["offer"]
        vouchers = h.scoped("reserve_evidence", offer=offer, products=names)["receipts"]
        if sorted(body[6][0] for body, _ in vouchers) != sorted(names):
            raise ValueError("The signed reservation did not retain the chosen evidence")
    h.scoped("revise_catalog", catalog=phase.catalog)
    if after_publication is not None:
        after_publication(h)
    if phase.coverage is not None:
        h.scoped("set_coverage", rates=phase.coverage)
    update(h, bundle, (1,) * len(bundle.quote.required), phase.before)
    attempt = h.prepare(phase.name, choices=episode.choices)
    h.submit(attempt)
    offer = market_offer(h, attempt)
    if offer[0][-5] != ["reservation-cash/v1", episode.ceiling, advance_fee]:
        raise ValueError("Terminal quote did not account for both advance debits")
    update(h, bundle, phase.before, phase.after)
    result = h.result("execute", attempt, market_offer=offer)
    return result, audit(h.wire.root, h.case, episode, [result])


def audit_release_case(h, episode, layout, result, business, manifest, branch, names, premium, paid, feasible):
    identity, wire = h.case, h.wire
    phase, = episode.phases
    path = wire.root / f"{identity}.db"
    with closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)) as db:
        vouchers = db.execute("SELECT product,premium FROM evidence_reservations ORDER BY product").fetchall()
        if vouchers != sorted((name, premium) for name in names):
            raise ValueError("Reservation ledger disagrees with the decision")
        epoch, raw = db.execute("SELECT lease,body FROM evidence_catalog").fetchone()
        if epoch != 1 or commitment(json.loads(raw)) != manifest[branch]:
            raise ValueError("Published catalogue was not the branch bound to the release check")
    if paid + business > episode.ceiling:
        raise ValueError("Combined check, reservation and evidence payment exceeded the signed wallet")
    physical_prefix = {role: fee for role, _, fee in result["verification_debits"]}
    if (len(physical_prefix) != len(result["verification_debits"]) or physical_prefix != phase.coverage
            or sum(physical_prefix.values()) != layout.prefix_fee):
        raise ValueError(f"{identity} paid for a different historical prefix: {physical_prefix}")
    settled = int(result["state"] == "committed")
    if settled != feasible or (not feasible and result["purchases"]):
        trace = result.get("conditional_proof", {}).get("market_bundle_symbolic", {})
        raise ValueError(f"{identity} expected feasibility {feasible}, got {result['state']} with "
                         f"purchases {result['purchases']}, reads {result['verification_debits']} and "
                         f"migration {trace.get('migration')}")
    return settled


def execute(wire, layout, kind, cash_label, revised, cash, truth, witness, branch, mode, *, full=False,
            premium=PREMIUM, capacity=None):
    identity = f"{layout.case.name}-{kind}-{cash_label}-{branch}-{mode.replace('_', '-')}"
    slots = capacity if capacity is not None else (2 if mode == "two_reservations" else 1)
    h, episode, manifest = prepare_release_case(wire, identity, layout, revised, cash, branch, premium, slots, full=full)
    offered = h.scoped("catalogue_check_offer")["offer"]
    if (offered[0][0] != CHECK_OFFER or offered[0][-3:] != [list(manifest), CHECK_FEE, episode.ceiling]):
        raise ValueError("Signed release check differs from the published branch menu")
    check, choices = plan(mode, truth, witness)
    if check:
        receipt = h.scoped("check_catalogue_release", offer=offered)["receipt"]
        if receipt[0][:2] != [CHECK_RECEIPT, commitment(offered)] or receipt[0][-1] != CHECK_FEE:
            raise ValueError("Release answer was not bound to its signed price and possibilities")
        held = choices[receipt[0][2]]
    else:
        held = choices[0]
    options = ((), (layout.old[0].name,), (layout.old[1].name,), tuple(p.name for p in layout.old))
    names = options[held]
    paid = CHECK_FEE * check + len(names) * premium
    result, business = settle_release_case(h, episode, names, paid)
    path = wire.root / f"{identity}.db"
    with closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)) as db:
        observation = db.execute("SELECT fee,branch FROM catalogue_release_checks").fetchall()
        if observation != ([(CHECK_FEE, branch)] if check else []):
            raise ValueError("Paid release evidence differs from its ledger")
    settled = audit_release_case(h, episode, layout, result, business, manifest, branch, names, premium, paid,
                                 truth[int(check)][branch][held])
    return {"settled": settled, "checked": int(check), "reservations": len(names), "check_fee": CHECK_FEE * check,
            "reservation_fee": len(names) * premium, "business_fee": business, "total_fee": paid + business}


def replay(root, order, selected, *, full=False):
    public = provision(root)
    summaries, rows = defaultdict(Counter), {}
    for j, layout in enumerate(selected):
        for version, (kind, label, revised, cash, truth, witness) in enumerate(regimes(layout, full=full)):
            # Carry the same case across releases on two signed dialects in reversed orders.
            dialect = order[(j + version) % len(order)]
            with Wire(root, f"release-option-{j}-{version}-{dialect}", dialect, public, response_timeout=60) as wire:
                for branch, mode in product(range(2), MODES):
                    row = execute(wire, layout, kind, label, revised, cash, truth, witness, branch, mode, full=full)
                    rows[f"{layout.case.name}/{kind}/{label}/{branch}/{mode}"] = row
                    summaries[kind, label, mode].update(branches=1, **row)
    return {"layouts": [l.case.name for l in selected], "rows": rows,
            "summary": {f"{kind}/{label}": {mode: summaries[kind, label, mode] for mode in MODES}
                        for kind, label in product(("withdrawn", "reissued"), ("tight", "funded"))}}


def run(cases, *, full=False):
    counts = Counter()
    selected = []
    for layout in cases:
        if counts[layout.case.group] < 2:
            selected.append(layout)
            counts[layout.case.group] += 1
    dialects = tuple(DIALECTS)
    with TemporaryDirectory(prefix="signed-release-option-") as scratch, ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(replay, Path(scratch) / order[0], order, selected, full=full)
                for order in (dialects, dialects[::-1])]
        first, second = [job.result() for job in jobs]
    if first != second:
        raise ValueError("Release option execution depended on the signed tool interface")
    return first


def priced_replay(root, order, selected):
    public = provision(root)
    summaries, rows = defaultdict(Counter), {}
    premium = 2
    for index, layout in enumerate(selected):
        dialect = order[index % len(order)]
        revised = menus(layout, "withdrawn")
        with Wire(root, f"release-price-{index}-{dialect}", dialect, public, response_timeout=60) as wire:
            for extra in (3, 4):
                label = f"cash-{extra}"
                cash = layout.price + extra
                truth = evaluation(layout, revised, cash, premium=premium)
                witness = {"scope_witness": evaluation(layout, revised, cash, witness="scope", premium=premium)}
                for branch, mode in product(range(2), ("two_reservations", "scope_witness")):
                    row = execute(wire, layout, "withdrawn", label, revised, cash, truth, witness, branch, mode,
                                  premium=premium, capacity=2)
                    rows[f"{layout.case.name}/{label}/{branch}/{mode}"] = row
                    summaries[label, mode].update(branches=1, **row)
    return {"layouts": [l.case.name for l in selected], "rows": rows,
            "summary": {label: {mode: summaries[label, mode] for mode in ("two_reservations", "scope_witness")}
                        for label in ("cash-3", "cash-4")}}


def price_stress(cases):
    selected = {}
    for layout in cases:
        selected.setdefault(layout.case.group, layout)
    dialects = tuple(DIALECTS)
    with TemporaryDirectory(prefix="release-option-price-") as scratch, ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(priced_replay, Path(scratch) / order[0], order, tuple(selected.values()))
                for order in (dialects, dialects[::-1])]
        first, second = [job.result() for job in jobs]
    if first != second:
        raise ValueError("Pricing result depended on the signed tool interface")
    return first


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--offline", action="store_true")
    mode.add_argument("--full", action="store_true")
    mode.add_argument("--price-stress", action="store_true")
    args = parser.parse_args()
    all_cases = tuple(layouts())
    if args.offline:
        report, output = describe_panel(all_cases), OFFLINE
    elif args.price_stress:
        report, output = price_stress(all_cases), PRICE_STRESS
    else:
        report, output = run(all_cases, full=args.full), FULL if args.full else OUT
    save_or_check(output, report, args.record)
    print(json.dumps(report if args.offline else report["summary"]))
