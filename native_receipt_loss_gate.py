"""Use executable financial receipts inside the open-registry monetary guard."""

import argparse
from collections import Counter, defaultdict
from dataclasses import replace
from itertools import product
import json
from math import prod

import finch_financial_loss_experiment as invoices
from finch_financial_open_registry import UNAVAILABLE
from finch_symbolic_exposure import Exposure
import native_receipt_billing as meter
import native_receipt_quantstats as quant


REPORT = quant.REPORT.with_name("native_receipt_loss_gate.json")
ENGINE = invoices.engine
METHODS = {
    "fresh/raw": ("raw", None),
    "fresh/witness": ("witness", None),
    "guard/raw": ("raw", None),
    "guard/verdict": ("verdict", None),
    "guard/coarse_meter": ("verdict", 2),
    "guard/exact_meter": ("verdict", 1),
    "guard/witness": ("witness", None),
}


def offers_for(samples, invoice_rows, unit, cohort):
    eligible = [item for item in invoice_rows if cohort == "archival" or item[1]["saving"] > 0]
    tape = sorted(eligible, key=lambda item: quant.r.commitment(("receipt-gate-invoice", item[0])))
    components = [tape[i % len(tape)] for i in range(len(samples))]
    built = invoices.offers(components, quant.BUNDLES, unit)
    return tuple(replace(offer, name=case + "/" + offer.name) for offer, (case, _) in zip(built, samples))


def quote_actions(offer, eligible):
    cost = offer.skip, offer.supported if eligible else offer.skip + offer.fee
    return tuple(action for action, charge in zip(ENGINE.ACTIONS, cost) if charge == min(cost))


def settle(namespace, index, offer, action, cost):
    body = ("native-tool-settlement/v1", namespace, index, quant.r.commitment(offer.body), action, cost)
    return body, quant.r.sign(quant.KEY, body)


def choose(offer, allowed, ranking, audited):
    if audited is None:
        p = prod((sum(ranking.recent[family]) + 1) / (len(ranking.recent[family]) + 2)
                 for family in offer.required)
    else:
        p = int(audited)
    expected = {"skip": offer.skip, "claim": p * offer.supported + (1 - p) * (offer.skip + offer.fee)}
    return min(allowed, key=expected.__getitem__)


def episode(namespace, jobs, witnesses, route, ranking, effort, cap, method):
    book = Exposure(quant.FAMILIES, cap)
    shape, tariff = METHODS[method]
    sums = Counter(views=0, paid_ticks=0, diagnostic_calls=0, audits=0, regret_ticks=0, worst_spell_regret=0,
                   claims=0, wrong=0)
    last_release, spell_loss = None, 0
    events = []
    for index, (offer, expected, version) in enumerate(zip(jobs, witnesses, route)):
        if version != last_release:
            last_release, spell_loss = version, 0
        possible = all(expected[family]["ok"] for family in offer.required)
        book.start(offer)
        allowed = book.admissible()
        observed = None
        if method.startswith("fresh/") or not allowed:
            request = ranking.order(offer.required, index)
            scope = quant.r.commitment(offer.body)
            signed, calls = quant.issued(namespace, index, scope, offer.required, request, shape, expected.__getitem__)
            observed, public = quant.consumed(signed, namespace, index, scope, offer.required, request, shape)
            if tariff is not None:
                payment = meter.signed_meter(signed, calls, tariff, effort)
                _, public = meter.verified_meter(signed, payment, request, effort, observed, tariff)
            for check, ok in public:
                book.observe(("point", check), ENGINE.OK if ok else UNAVAILABLE)
            book.observe(("decision", None), quote_actions(offer, observed))
            allowed = book.admissible()
            ranking.update(public)
            sums.update(audits=1, diagnostic_calls=calls)
        action = choose(offer, allowed, ranking, observed)
        book.authorize(action)
        cost = offer.skip, offer.supported if possible else offer.skip + offer.fee
        invoice = settle(namespace, index, offer, action, cost[ENGINE.ACTIONS.index(action)])
        paid, = quant.r.verify(quant.KEY, invoice, "native-tool-settlement/v1", namespace, index,
                              quant.r.commitment(offer.body), action)
        book.observe(("settle", action), paid)
        if action == "claim" and paid == offer.supported and offer.supported != offer.skip + offer.fee:
            ranking.update(tuple((family, True) for family in offer.required))
        regret = paid - min(cost)
        spell_loss += regret
        sums.update(views=1, paid_ticks=paid, regret_ticks=regret, claims=action == "claim", wrong=regret > 0)
        sums["worst_spell_regret"] = max(sums["worst_spell_regret"], spell_loss)
        if spell_loss > cap:
            raise AssertionError("A native tool release exceeded the public decision-loss limit")
        if index < 5:
            events.append(dict(view=index, source=offer.name, action=action, audited=observed,
                               paid=paid, regret=regret, physical_release=version))
    return dict(sums), events


def measure():
    dev, groups = quant.datasets()
    atlas = quant.captured(dev + [pair for collection in groups.values() for pair in collection])
    settings, _, archives, _ = invoices.inputs()
    data = [pair for rows in archives.values() for pair in rows]
    prior = {name: [atlas[quant.DEV_VERSION][case][name]["ok"] for case, _ in dev] for name in quant.FAMILIES}
    effort = {name: check.effort for name, check in quant.checks(dev[0][1]).items()}
    all_rows, traces = defaultdict(list), {}
    for cohort, schedule, name, cap in product(("archival", "profitable_only"), quant.SCHEDULES, groups, (0, 4)):
        samples = groups[name]
        profile = [quant.SCHEDULES[schedule][min(2, 3*i // len(samples))][1] for i in range(len(samples))]
        evidence = [atlas[v][label] for v, (label, _) in zip(profile, samples)]
        by_release = defaultdict(set)
        for version, actual in zip(profile, evidence):
            by_release[version].add(tuple(actual[f]["ok"] for f in quant.FAMILIES))
        if any(len(observed) != 1 for observed in by_release.values()):
            raise ValueError("A source's eligibility signature varies inside the tested release")
        jobs = offers_for(samples, data, settings["invoice_ticks_per_unit"], cohort)
        namespace = f"{cohort}/{schedule}/{name}/{cap}"
        for method in METHODS:
            rank = quant.Ranking(prior, effort, "decay")
            scores, events = episode(namespace + "/" + method, jobs, evidence, profile, rank, effort, cap, method)
            all_rows[(cohort, schedule, cap, method)].append(scores)
            if cohort == "profitable_only" and schedule == "rollback" and name == next(iter(groups)):
                traces[f"{namespace}/{method}"] = events
    result = {"/".join(map(str, key)): invoices.rollup(rows) for key, rows in all_rows.items()}
    for scenario, schedule, limit in product(("archival", "profitable_only"), quant.SCHEDULES, (0, 4)):
        prefix = f"{scenario}/{schedule}/{limit}/guard/"
        if result[prefix + "exact_meter"] != result[prefix + "witness"]:
            raise AssertionError("Exact cost and first-failure evidence diverged in the loss gate")
    return dict(schedules=quant.SCHEDULES, archive_cases_per_scenario=sum(map(len, groups.values())),
                invoice_source_sha256=quant.r.commitment(quant.load(invoices.billing.REPORT)),
                metrics=result, selected_traces=traces)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    results = json.loads(quant.r.encoding(measure()))
    if args.record:
        quant.save(REPORT, results)
    elif results != quant.load(REPORT):
        raise ValueError("The native receipt loss-gate replay changed")
    for key, info in results["metrics"].items():
        if any(f"/{schedule}/" in key for schedule in ("upgrade", "rollback")):
            print(key, info["diagnostic_calls"], info["regret_ticks"], info["worst_spell_regret"])
