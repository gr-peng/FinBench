"""Buy a projection of future evidence menus and evaluate it with local paid facts."""

import argparse
import json
import sqlite3
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

from financial_choice_budget_reference_experiment import bundle_for
from financial_choice_catalog_shocks import republish
from financial_choice_catalog_shocks_verify import Worlds
from financial_choice_client import Wire
from financial_choice_market import Product
from financial_choice_paid_proof_transfer import Obligation, paid_variants
from financial_choice_proof import UNKNOWN, Alternative, Quote, Tier
from financial_choice_release_availability import READ_FEE, bounded_actions, expanded_variants, portfolio_surviving, select_hold
from financial_choice_release_option_native import Layout, audit_release_case, layouts, prepare_release_case, settle_release_case
from financial_choice_release_signal_native import PREMIUM, Proofs, menus
from financial_choice_reservation_ledger import SIGNAL_OFFER, SIGNAL_RECEIPT
from financial_choice_retry_experiment import Episode, Phase
from financial_choice_route_transfer import save_or_check
from financial_choice_route_transfer_panel import Snapshot
from financial_choice_rpc_experiment import ROOT, panels, scenarios as filing_transitions
from financial_choice_supplier import DIALECTS, provision
from finch_release_revalidation import commitment

OUT = ROOT / "financial_choice_release_frontier.json"
NATIVE = ROOT / "financial_choice_release_frontier_native.json"
CONTEXTS = ROOT / "financial_choice_release_frontier_contexts.json"
FILINGS = ROOT / "financial_choice_release_frontier_filings.json"
FILINGS_NATIVE = ROOT / "financial_choice_release_frontier_filings_native.json"
MODES = ("full", "priced_scopes", "branch_scopes", "fixed_scopes")


def maximal(scopes):
    distinct = set(scopes)
    return tuple(sorted(scope for scope in distinct
                        if not any(scope != other and scope & other == scope for other in distinct)))


def dominates(left, right):
    first, suffixes = left
    old_first, old_suffixes = right
    return (old_first & first == old_first
            and all(any(old & new == old for new in suffixes) for old in old_suffixes))


def branch_scopes(terms, encode_scope, cap):
    """Keep the observable first step and its feasible second-step choices together."""
    affordable = tuple((encode_scope(term.roles), term.fee) for term in terms if term.fee <= cap)
    profiles = set()
    for i, (first, fee) in enumerate(affordable):
        tails = (first | second for j, (second, price) in enumerate(affordable) if i != j and price + fee <= cap)
        profiles.add((first, maximal((first, *tails))))
    return tuple(sorted(p for p in profiles if not any(q != p and dominates(q, p) for q in profiles)))


def encode_for(roles):
    indices = {role: 1 << i for i, role in enumerate(roles)}

    def mask(scope):
        return sum(indices[r] for r in scope)

    return mask


def encode(value):
    return json.dumps(value, separators=(",", ":"))


def priced_reply(layout, terms, *, known=0):
    mask = encode_for(layout.snapshot.quote.required)
    priced = {(scope, term.fee) for term in terms if term.fee <= layout.price
              and (scope := mask(term.roles) & ~known)}
    return encode(tuple(sorted(priced)))


def project(layout, catalogue, cash):
    roles = layout.snapshot.quote.required
    mask = encode_for(roles)
    roots, fixed = [], []
    for held in ((), layout.old[:1], layout.old[1:]):
        cap = min(layout.price, cash - PREMIUM * len(held))
        offers = republish(held, catalogue)
        frontier = branch_scopes(offers, mask, cap)
        roots.append(frontier)
        fixed.append(maximal(scope for _, tail in frontier for scope in tail))
    return {"full": encode(tuple(term.body for term in catalogue)),
            "priced_scopes": priced_reply(layout, catalogue),
            "branch_scopes": encode(roots), "fixed_scopes": encode(fixed)}


class LocalProof:
    def __init__(self, layout):
        self.layout = layout
        self.roles = layout.snapshot.quote.required
        self.worlds = layout.worlds
        self.required = layout.required
        self.before = self.worlds.support(frozenset())
        self.paid = encode_for(self.roles)(r for r, bit in zip(self.roles, layout.snapshot.state, strict=True)
                                          if bit != UNKNOWN)

    def scope(self, mask):
        if type(mask) is not int or not 0 < mask < 1 << len(self.roles):
            raise ValueError("An observation mask escaped the signed scope")
        return frozenset(role for i, role in enumerate(self.roles) if mask & (1 << i))

    def cover(self, mask):
        return self.worlds.support(self.scope(mask))

    def fixed(self, tail):
        return not self.required & ~self.before or any(not self.required & ~self.cover(scope) for scope in tail)

    def branch(self, profiles):
        if not self.required & ~self.before:
            return True
        for first, tail in profiles:
            roles = self.scope(first)
            if not tail or any(first & scope != first for scope in tail):
                raise ValueError("A continuation dropped already acquired observations")
            coverage = tuple(self.cover(scope) for scope in tail)
            if any(not self.required & ~support for support in coverage):
                return True
            for i, role in enumerate(self.roles):
                if role not in roles or self.paid & (1 << i):
                    continue
                yes = self.worlds.true(role)
                if any(not self.required & yes & ~support for support in coverage) and any(
                    not (self.required & ~yes & ~support) for support in coverage
                ):
                    return True
        return False

    def assess(self, mode, reply, cash):
        data = json.loads(reply)
        if mode == "full":
            catalogue = tuple(Product(name, kind, tuple(roles), fee) for name, kind, roles, fee in data)
        elif mode == "priced_scopes":
            # Renaming may collapse equivalent goods. Held rights can still restore a cheaper scope.
            catalogue = tuple(Product(f"scope-{i}", "aggregate", tuple(sorted(self.scope(mask))), fee)
                              for i, (mask, fee) in enumerate(data))
        else:
            return tuple(min(self.layout.price, cash - PREMIUM * bool(i)) >= 0
                         and (self.branch(entry) if mode == "branch_scopes" else self.fixed(entry))
                         for i, entry in enumerate(data))
        proof = Proofs(self.layout, (catalogue,))
        return tuple(proof.truth(0, hold, cash) for hold in range(3))


def switch_layout():
    roles = ("gate", "left", "right")
    quote = Quote("release-switch", roles, 20, (
        Alternative("a", 1, (Tier(5, 1, (1, 0, 0)),)),
        Alternative("b", 1, (Tier(3, 2, (1, 1, 0)),)),
        Alternative("c", 1, (Tier(8, 1, (0, 0, 1)),)),
    ))
    old = (Product("old-gate", "aggregate", ("gate",), 1), Product("old-pair", "aggregate", ("left", "right"), 2))
    snapshot = Snapshot(quote.name, "adaptivity", quote, quote.actions, (UNKNOWN,) * len(roles), {}, old, (3, 3, 3))
    phase = Phase("release", 3, tuple(term.body for term in old), (0, 0, 0), (1, 1, 0), coverage={})
    case = Episode(quote.name, bundle_for(quote, "invoice"), snapshot.family, {}, quote.actions, 3, 0, (phase,))
    worlds = Worlds(snapshot)
    return Layout(case, snapshot, worlds, old, worlds.all, 0)


def filing_layouts():
    """Keep public-filing pricing inputs and vary the simulated evidence supplier."""
    for i, bundle in enumerate(panels()["heldout"]):
        quote = bundle.quote
        family = f"filing-{bundle.family}"
        name = f"filing-frontier-{i:02d}"
        roles = quote.required
        states = tuple(filing_transitions(quote).values())
        before, actual = states[i % len(states)]
        paid_i = (i // len(states)) % 4
        paid = roles[paid_i]
        charge = max(1, (bundle.rates[paid] + 1) // 2)
        rates = {paid: 2 * charge}
        state = tuple(bit if j == paid_i else UNKNOWN for j, bit in enumerate(actual))
        old = tuple(Product(f"historic-{j}", "aggregate", subset, max(2, (sum(bundle.rates[r] for r in subset) + 2) // 4))
                    for j, subset in enumerate((roles[::2], roles[1::2])))
        price = sum(term.fee for term in old)
        snapshot = Snapshot(name, family, quote, quote.actions, state, rates, old, (price,) * 3)
        phase = Phase("release", price + charge, tuple(term.body for term in old), before, actual, coverage={paid: charge})
        case = Episode(name, bundle, family, rates, quote.actions, price, 0, (phase,), demand="demand_fixed")
        worlds = Worlds(snapshot)
        yield Layout(case, snapshot, worlds, old, worlds.all, charge)


def scenarios(layout, announced):
    if layout.case.group == "adaptivity":
        split = tuple(Product(f"split-{role}", "aggregate", (role,), 1) for role in layout.snapshot.quote.required)
        yield "unlisted-switch", None, split
    for tag, branch, actual, _ in expanded_variants(layout, announced):
        yield tag, branch, actual


def hold_for(vector):
    if len(vector) != 3:
        raise ValueError("A release observation must cover the three permitted reservations")
    return next((hold for hold, works in enumerate(vector) if works), 0)


def offline(cases):
    totals = defaultdict(Counter)
    for layout in cases:
        _, announced = menus(layout, full=False)
        local = LocalProof(layout)
        for extra, fee in product((3, 4), (0, READ_FEE, PREMIUM)):
            cash = layout.price + extra - fee
            for tag, _, actual in scenarios(layout, announced):
                arms = project(layout, actual, cash)
                proof = Proofs(layout, (actual,))
                truth = tuple(proof.truth(0, hold, cash) for hold in range(3))
                for name, reply in arms.items():
                    answer = local.assess(name, reply, cash)
                    if (name != "fixed_scopes" and answer != truth) or any(t and not x for t, x in zip(answer, truth, strict=True)):
                        raise ValueError(f"Projection changed authorized feasibility in {layout.case.name}/{tag}/{name}")
                    selected = hold_for(answer)
                    totals[layout.case.group, extra, fee, name].update(
                        cases=1, feasible_actions=sum(answer), settled=truth[selected], reserved=bool(selected),
                        advance=fee + PREMIUM * bool(selected), payload_bytes=len(reply.encode()),
                        oracle_misses=any(truth) and not truth[selected],
                    )
                for name, selected in (("portfolio", select_hold("portfolio", portfolio_surviving(actual, layout.old))),
                                       ("whole_scope", hold_for(bounded_actions(actual, layout, cash)))):
                    totals[layout.case.group, extra, fee, name].update(
                        cases=1, settled=truth[selected], reserved=bool(selected), advance=fee + PREMIUM * bool(selected),
                        oracle_misses=any(truth) and not truth[selected],
                    )
    return {"layouts": len(cases), "summary": {f"{group}/cash-{extra}/fee-{fee}/{name}": counts
                                                for (group, extra, fee, name), counts in totals.items()}}


def changed_contexts(layout):
    obligation = Obligation(layout)
    for tag, paid in paid_variants(layout):
        snapshot = replace(layout.snapshot, state=paid)
        worlds = Worlds(snapshot)
        required = sum(1 << i for i, row in enumerate(worlds.worlds) if row in obligation.protected)
        yield tag, LocalProof(replace(layout, snapshot=snapshot, worlds=worlds, required=required))


def measure_contexts(cases):
    totals = defaultdict(Counter)
    for layout in cases:
        _, announced = menus(layout, full=False)
        contexts = tuple(changed_contexts(layout))
        for extra, (release, _, actual) in product((3, 4), scenarios(layout, announced)):
            cash = layout.price + extra - READ_FEE
            standalone = priced_reply(layout, actual)
            scoped_cache, verdict_cache = {}, {}
            start_tag, first = contexts[0]
            first_reply = priced_reply(layout, actual, known=first.paid)
            totals[release, start_tag].update(public_supplier_reads=1, public_bytes=len(standalone.encode()))
            for change, current in contexts:
                row = totals[release, change]
                full = encode(tuple(term.body for term in actual))
                truth = current.assess("full", full, cash)
                bytes_received = new_reads = 0
                prior = next((reply for known, reply in scoped_cache.items() if known & current.paid == known), None)
                if prior is None:
                    prior = priced_reply(layout, actual, known=current.paid)
                    scoped_cache[current.paid] = prior
                    bytes_received, new_reads = len(prior.encode()), 1
                reusable = current.assess("priced_scopes", standalone, cash)
                guarded = current.assess("priced_scopes", prior, cash)
                stale = current.assess("priced_scopes", first_reply, cash)
                blind = verdict_cache.setdefault(current.paid, truth)
                if guarded != truth or reusable != truth:
                    raise ValueError(f"Scoped disclosure changed feasibility after {change} in {layout.case.name}")
                row.update(contexts=1, scoped_supplier_reads=new_reads, scoped_bytes=bytes_received,
                           disclosed_known_field_names=current.paid.bit_count() if new_reads else 0,
                           vector_changes_under_same_field_set=blind != truth,
                           stale_projection_errors=stale != truth,
                           stale_action_losses=any(truth) and not truth[hold_for(stale)],
                           blind_action_losses=any(truth) and not truth[hold_for(blind)],
                           blind_unfunded_choices=any(blind) and not truth[hold_for(blind)])
    return {"layouts": len(cases), "groups": {f"{release}/{change}": row for (release, change), row in totals.items()}}


def execute(wire, layout, local, announced, extra, scenario, mode, announcements):
    tag, branch, actual = scenario
    cash = layout.price + extra
    proof = Proofs(layout, (actual,))
    forecast = project(layout, actual, cash - READ_FEE)[mode]
    oracle = tuple(proof.truth(0, hold, cash - READ_FEE) for hold in range(3))
    identity = f"{layout.case.name}-{tag}-{extra}-{mode.replace('_', '-')}"
    query = {mode: {"fee": READ_FEE, "labels": announcements}}
    outside = (actual, {mode: forecast}) if branch is None else None
    h, episode, manifest = prepare_release_case(wire, identity, layout, announced, cash, branch, PREMIUM, 1,
                                                 full=False, signals=query, outside=outside)
    offer, = h.scoped("catalogue_release_signal_offers")["offers"]
    if offer[0][0] != SIGNAL_OFFER or offer[0][-5:] != [list(manifest), mode, list(announcements), READ_FEE, episode.ceiling]:
        raise ValueError("The issued projection query did not match the wallet and announcement")
    receipt = h.scoped("read_catalogue_release_signal", name=mode, offer=offer)["receipt"][0]
    if receipt[:3] != [SIGNAL_RECEIPT, commitment(offer), mode] or receipt[-1] != READ_FEE:
        raise ValueError("The projection read did not match its signed quote")
    answer = local.assess(mode, receipt[3], cash - READ_FEE)
    hold = hold_for(answer)
    names = (layout.old[hold - 1].name,) if hold else ()
    advance = READ_FEE + PREMIUM * bool(hold)
    result, business = settle_release_case(h, episode, names, advance)
    actual_digest = commitment(tuple(p.body for p in actual))
    settled = audit_release_case(h, episode, layout, result, business, (actual_digest,), 0, names, PREMIUM, advance, oracle[hold])
    with closing(sqlite3.connect(f"{(wire.root / (identity + '.db')).as_uri()}?mode=ro", uri=True)) as db:
        rows = db.execute("SELECT name,label,fee FROM catalogue_release_signal_reads ORDER BY rowid").fetchall()
    if rows != [(mode, forecast, READ_FEE)] or receipt[3] != forecast or (mode != "fixed_scopes" and answer != oracle):
        raise ValueError("The signed projection disagreed with the planned publication or exact reference")
    return {"settled": settled, "reserve": hold, "advance": advance, "total_fee": advance + business,
            "payload_bytes": len(receipt[3].encode()), "oracle_misses": any(oracle) and not settled,
            "purchases": len(result["purchases"])}


def replay(root, dialects, cases):
    rows, totals = {}, defaultdict(Counter)
    public = provision(root)
    for i, layout in enumerate(cases):
        _, announced = menus(layout, full=False)
        local = LocalProof(layout)
        for j, extra in enumerate((3, 4)):
            cash = layout.price + extra - READ_FEE
            quotes = tuple(project(layout, menu, cash) for menu in announced)
            dialect = dialects[(i + j) % len(dialects)]
            with Wire(root, f"frontier-{i}-{extra}-{dialect}", dialect, public, response_timeout=60) as wire:
                for scenario, mode in product(scenarios(layout, announced), MODES):
                    labels = tuple(quote[mode] for quote in quotes)
                    entry = execute(wire, layout, local, announced, extra, scenario, mode, labels)
                    rows[f"{layout.case.name}/{extra}/{scenario[0]}/{mode}"] = entry
                    totals[extra, mode].update(cases=1, settled=entry["settled"], advance=entry["advance"],
                                               total_fee=entry["total_fee"], payload_bytes=entry["payload_bytes"],
                                               oracle_misses=entry["oracle_misses"])
    return {"cases": [layout.case.name for layout in cases], "rows": rows,
            "summary": {f"cash-{extra}/{mode}": counts for (extra, mode), counts in totals.items()}}


def native(cases):
    selected = {}
    for layout in cases:
        selected.setdefault(layout.case.group, layout)
    selected.update((layout.case.name, layout) for layout in cases if layout.case.name in ("renewal-10", "rebate-08"))
    dialects = tuple(DIALECTS)
    with TemporaryDirectory(prefix="signed-release-frontier-") as scratch, ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(replay, Path(scratch) / order[0], order, tuple(selected.values()))
                for order in (dialects, dialects[::-1])]
        first, second = [job.result() for job in jobs]
    if first != second:
        raise ValueError("Frontier replay depended on the signed dialect")
    return first


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--native", action="store_true")
    modes.add_argument("--contexts", action="store_true")
    parser.add_argument("--filings", action="store_true", help="Use the frozen filing-derived source quotes")
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    if args.contexts and args.filings:
        parser.error("--contexts uses the fixed matched publication cohort")
    cases = tuple(filing_layouts()) if args.filings else (*layouts(), switch_layout())
    if args.contexts:
        report, dest = measure_contexts(cases), CONTEXTS
    elif args.native:
        report, dest = native(cases), FILINGS_NATIVE if args.filings else NATIVE
    else:
        report, dest = offline(cases), FILINGS if args.filings else OUT
    if args.filings:
        report["provenance"] = {layout.case.name: {"quote": layout.case.bundle.quote.name,
                                                  "sources": layout.case.bundle.provenance}
                                for layout in cases if not args.native or layout.case.name in report["cases"]}
    save_or_check(dest, report, args.record)
    print(encode(report.get("summary", report.get("groups"))))
