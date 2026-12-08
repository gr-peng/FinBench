"""Run signed release checks when a live catalogue can fall outside the announcement."""

import argparse
import json
import sqlite3
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

from financial_choice_catalog_shocks import republish
from financial_choice_client import Wire
from financial_choice_market import Product
from financial_choice_paid_proof_transfer import Obligation, feasible_refines
from financial_choice_release_option_native import audit_release_case, layouts, prepare_release_case, settle_release_case
from financial_choice_release_signal_native import PREMIUM, SIGNALS, Proofs, Signal, menus, policy, run_signal_path
from financial_choice_reservation_ledger import SIGNAL_OFFER, SIGNAL_RECEIPT
from financial_choice_route_transfer import save_or_check
from financial_choice_rpc_experiment import ROOT
from financial_choice_supplier import DIALECTS, provision
from finch_release_revalidation import commitment

OUT = ROOT / "financial_choice_release_drift_native.json"
TRANSPORT_OUT = ROOT / "financial_choice_release_drift_transport_native.json"
READS = tuple(s for s in SIGNALS if s.name != "full")
MEMBERSHIP = Signal("membership", 1, ("listed",) * 4)
OPTIONS = (*READS, MEMBERSHIP)
MODES = ("blind", "publication_guard", "membership")
TRANSPORT_MODES = ("publication_guard", "semantic_guard")


def variants(layout, announced):
    for i, terms in enumerate(announced):
        yield f"listed-{i}", i, terms, None
    no_release = {"affected": "a", "rebuild": "withdrawn", "membership": "unlisted"}
    yield "unlisted-withdrawn", None, (), no_release
    yield "unlisted-alias", None, republish((layout.old[1],), ()), no_release
    yield "unlisted-reissued", None, republish(layout.old, ()), {**no_release, "rebuild": "rebuilt"}


def read_membership(h, offer):
    receipt = h.scoped("read_catalogue_release_signal", name=MEMBERSHIP.name, offer=offer)["receipt"]
    body = receipt[0]
    if (body[:3] != [SIGNAL_RECEIPT, commitment(offer), MEMBERSHIP.name]
            or body[-1] != MEMBERSHIP.fee or body[3] not in ("listed", "unlisted")):
        raise ValueError("Catalogue membership answer did not match the signed query")
    return MEMBERSHIP.name, body[3], MEMBERSHIP.fee


def transfer(terms, evidence, published, forecast, hold, cash):
    layout = evidence.layout
    paid = layout.snapshot.state
    cap = evidence.residual(hold, cash)
    target = terms.request(paid, published.terms[0][hold], cap)
    for branch, feasible in forecast.items():
        source = terms.request(paid, evidence.terms[branch][hold], cap)
        easier, harder = (target, source) if feasible else (source, target)
        if feasible_refines(harder, easier):
            return feasible
    return None


def play_case(wire, layout, announced, cash_extra, variant, mode):
    tag, branch, actual, outside = variant
    cash = layout.price + cash_extra
    identity = f"{layout.case.name}-{tag}-{cash_extra}-{mode.replace('_', '-')}"
    terms = {signal.name: {"fee": signal.fee, "labels": signal.labels} for signal in OPTIONS}
    setup = (actual, outside) if outside is not None else None
    h, episode, manifest = prepare_release_case(wire, identity, layout, announced, cash, branch, PREMIUM, 1,
                                                 full=False, signals=terms, outside=setup)
    offers = {body[4]: (body, mark) for body, mark in h.scoped("catalogue_release_signal_offers")["offers"]}
    if set(offers) != set(terms) or any(
        offers[s.name][0][0] != SIGNAL_OFFER or offers[s.name][0][-5:] !=
        [list(manifest), s.name, list(s.labels), s.fee, episode.ceiling] for s in OPTIONS
    ):
        raise ValueError("The observations were not priced against the advertised catalogue set")

    paid = [read_membership(h, offers[MEMBERSHIP.name])] if mode == "membership" else []
    known = not paid or paid[0][1] == "listed"
    if known:
        model, evidence = policy(layout, announced, cash - sum(price for _, _, price in paid), "exact", signals=READS)
        hold, reads = run_signal_path(h, model, offers, READS)
        paid.extend(reads)
        observed = {name: label for name, label, _ in reads}
        survivors = tuple(i for i in range(len(announced))
                          if all(s.name not in observed or s.labels[i] == observed[s.name] for s in READS))
        balance = cash - sum(price for _, _, price in paid)
        forecasts = {i: evidence.exact(i, hold, balance) for i in survivors}
        predicted = all(forecasts.values())
    else:
        hold, survivors, predicted = 0, (), None
        balance = cash - sum(price for _, _, price in paid)

    monitor = {}

    def observe(agent):
        if mode == "blind":
            return
        live = agent.scoped("catalogue_publication")
        if live["epoch"] != 1 or live["digest"] != commitment(live["catalogue"]):
            raise ValueError("The signed catalogue snapshot was inconsistent")
        if live["digest"] in {manifest[i] for i in survivors}:
            monitor.update(outside=0, reverify=0, forecast=predicted)
        else:
            published = tuple(Product(name, kind, tuple(roles), cost) for name, kind, roles, cost in live["catalogue"])
            rebuilt = Proofs(layout, (published,))
            carried = None
            if mode == "semantic_guard":
                carried = transfer(Obligation(layout), evidence, rebuilt, forecasts, hold, balance)
            if carried is None:
                monitor.update(outside=1, reverify=1, forecast=rebuilt.truth(0, hold, balance))
            else:
                monitor.update(outside=1, reverify=0, forecast=carried)

    names = (layout.old[hold - 1].name,) if hold else ()
    premiums = PREMIUM * len(names)
    advance = cash - balance + premiums
    result, business = settle_release_case(h, episode, names, advance, after_publication=observe)
    raw_digest = commitment(tuple(p.body for p in actual))
    outside_survivors = raw_digest not in {manifest[i] for i in survivors}
    if mode != "blind" and monitor["outside"] != outside_survivors:
        raise ValueError("Publication reconciliation disagreed with the physical release")
    forecast = monitor.get("forecast", predicted)
    verified = Proofs(layout, (actual,)).truth(0, hold, balance)
    if mode != "blind" and outside_survivors and forecast != verified:
        raise ValueError("Post-release reconciliation disagreed with an independent recheck")
    path = wire.root / f"{identity}.db"
    with closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)) as db:
        rows = db.execute("SELECT name,label,fee FROM catalogue_release_signal_reads ORDER BY rowid").fetchall()
    if rows != paid or any((outside[name] if outside is not None else next(
        s for s in OPTIONS if s.name == name).labels[branch]) != label for name, label, price in rows):
        raise ValueError("Signed partial answers disagreed with the evaluator's release")
    settled = audit_release_case(h, episode, layout, result, business, (raw_digest,), 0, names, PREMIUM, advance, verified)
    return {"settled": settled, "reverify": monitor.get("reverify", 0), "read_fee": cash - balance,
            "premiums": premiums, "total_fee": advance + business, "unsafe_forecast": int(forecast is True and not verified),
            "missed_forecast": int(forecast is False and verified), "invalidated": int(outside_survivors),
            "outside_detected_early": int(not known), "reads": len(paid)}


def replay(root, order, selected, modes):
    public = provision(root)
    rows, totals = {}, defaultdict(Counter)
    for i, layout in enumerate(selected):
        _, announced = menus(layout, full=False)
        for j, cash in enumerate((3, 4)):
            dialect = order[(i + j) % len(order)]
            with Wire(root, f"drift-{i}-{cash}-{dialect}", dialect, public, response_timeout=60) as wire:
                for variant, mode in product(variants(layout, announced), modes):
                    tag = variant[0]
                    row = play_case(wire, layout, announced, cash, variant, mode)
                    rows[f"{layout.case.name}/{cash}/{tag}/{mode}"] = row
                    totals[cash, tag if tag.startswith("unlisted") else "listed", mode].update(branches=1, **row)
    return {"layouts": [layout.case.name for layout in selected], "rows": rows,
            "summary": {f"cash-{cash}/{tag}": {mode: totals[cash, tag, mode] for mode in modes}
                        for cash, tag, _ in totals}}


def run(cases, modes=MODES):
    selected = {}
    for layout in cases:
        selected.setdefault(layout.case.group, layout)
    dialects = tuple(DIALECTS)
    with TemporaryDirectory(prefix="signed-release-drift-") as scratch, ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(replay, Path(scratch) / order[0], order, tuple(selected.values()), modes)
                for order in (dialects, dialects[::-1])]
        first, second = [job.result() for job in jobs]
    if first != second:
        raise ValueError("Release drift replay depended on which signed interface was used")
    return first


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--transport", action="store_true", help="Pair exact and directional release reconciliation")
    args = parser.parse_args()
    report = run(tuple(layouts()), TRANSPORT_MODES if args.transport else MODES)
    save_or_check(TRANSPORT_OUT if args.transport else OUT, report, args.record)
    print(json.dumps(report["summary"]))
