"""Replay indistinguishable releases with incompatible reservations and a priced way to tell them apart."""

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

from financial_choice_catalog_shocks import republish
from financial_choice_client import Wire
from financial_choice_release_availability import READ_FEE
from financial_choice_release_frontier import LocalProof, execute as execute_projection, project
from financial_choice_release_option_native import audit_release_case, layouts, prepare_release_case, settle_release_case
from financial_choice_release_signal_native import PREMIUM, Proofs, menus
from financial_choice_reservation_ledger import SIGNAL_RECEIPT
from financial_choice_route_transfer import save_or_check
from financial_choice_rpc_experiment import ROOT
from financial_choice_supplier import DIALECTS, provision
from finch_release_revalidation import commitment

OUT = ROOT / "financial_choice_release_information_bound.json"
NATIVE = ROOT / "financial_choice_release_information_bound_native.json"
MODES = ("fixed", "count", "priced_scopes")


def releases(layout):
    for missing, survivor in enumerate(layout.old[::-1], 1):
        yield f"lost-{missing}", None, republish((survivor,), ())


def outcomes(layout, release, cash):
    proof = Proofs(layout, (release,))
    return tuple(proof.truth(0, hold, cash) for hold in range(3))


def offline(cases):
    totals = defaultdict(Counter)
    for layout, extra in product(cases, (2, 3, 4)):
        menus_now = tuple(offers for _, _, offers in releases(layout))
        cash = layout.price + extra
        before = tuple(outcomes(layout, actual, cash) for actual in menus_now)
        after = tuple(outcomes(layout, actual, cash - READ_FEE) for actual in menus_now)
        if before != ((False, True, False), (False, False, True)):
            raise ValueError(f"Paired releases did not require different reservations for {layout.case.name}")
        feasible_after = tuple(any(result) for result in after)
        if feasible_after != (extra >= PREMIUM + READ_FEE,) * 2:
            raise ValueError(f"Paired releases did not cross the prepaid fee boundary for {layout.case.name}")
        group = totals[extra]
        group.update(pairs=1, releases=2, no_read_max=max(sum(x) for x in zip(*before, strict=True)),
                     count_max=max(sum(x) for x in zip(*after, strict=True)),
                     priced_scope_max=sum(feasible_after), free_full=sum(any(result) for result in before))
    return {"layouts": len(cases), "summary": {f"cash-{extra}": row for extra, row in totals.items()}}


def execute(wire, layout, announced, extra, scenario, mode):
    tag, branch, actual = scenario
    cash = layout.price + extra
    if mode == "priced_scopes":
        labels = tuple(project(layout, menu, cash - READ_FEE)[mode] for menu in announced)
        return execute_projection(wire, layout, LocalProof(layout), announced, extra, scenario, mode, labels)["settled"]
    signals = {"count": {"fee": READ_FEE, "labels": tuple(str(len(menu)) for menu in announced)}}
    identity = f"{layout.case.name}-shared-signal-{tag}-{extra}-{mode}"
    h, episode, _ = prepare_release_case(wire, identity, layout, announced, cash, branch, PREMIUM, 1,
                                         full=False, signals=signals, outside=(actual, {"count": str(len(actual))}))
    paid = 0
    if mode == "count":
        offer, = h.scoped("catalogue_release_signal_offers")["offers"]
        receipt = h.scoped("read_catalogue_release_signal", name="count", offer=offer)["receipt"][0]
        if receipt != [SIGNAL_RECEIPT, commitment(offer), "count", "1", READ_FEE]:
            raise ValueError("The ambiguous release observation was not the same under both revisions")
        paid = READ_FEE
    names = (layout.old[0].name,)
    advance = paid + PREMIUM
    result, business = settle_release_case(h, episode, names, advance)
    digest = commitment(tuple(term.body for term in actual))
    truth = outcomes(layout, actual, cash - paid)[1]
    return audit_release_case(h, episode, layout, result, business, (digest,), 0, names, PREMIUM, advance, truth)


def replay(root, dialects, cases):
    totals = defaultdict(Counter)
    rows, public = {}, provision(root)
    for i, layout in enumerate(cases):
        _, announced = menus(layout, full=False)
        for j, extra in enumerate((2, 3)):
            dialect = dialects[(i + j) % len(dialects)]
            with Wire(root, f"observations-{i}-{extra}-{dialect}", dialect, public, response_timeout=60) as wire:
                for scenario, mode in product(releases(layout), MODES):
                    settled = execute(wire, layout, announced, extra, scenario, mode)
                    rows[f"{layout.case.name}/{extra}/{scenario[0]}/{mode}"] = settled
                    totals[extra, mode].update(releases=1, settled=settled)
    return {"cases": [layout.case.name for layout in cases], "rows": rows,
            "summary": {f"cash-{extra}/{mode}": row for (extra, mode), row in totals.items()}}


def native(cases):
    selected = {}
    for layout in cases:
        selected.setdefault(layout.case.group, layout)
    dialects = tuple(DIALECTS)
    with TemporaryDirectory(prefix="signed-release-information-") as scratch, ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(replay, Path(scratch) / order[0], order, tuple(selected.values()))
                for order in (dialects, dialects[::-1])]
        first, second = [job.result() for job in jobs]
    if first != second:
        raise ValueError("The information bound differed under the two signed interfaces")
    return first


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", action="store_true")
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    cases = tuple(layouts())
    report = native(cases) if args.native else offline(cases)
    save_or_check(NATIVE if args.native else OUT, report, args.record)
    print(json.dumps(report["summary"]))
