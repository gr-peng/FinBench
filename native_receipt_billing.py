"""Separate diagnostic information furnished by proof payloads and billing meters."""

import argparse
from collections import Counter
from itertools import product
import json

import native_receipt_edgar as edgar
import native_receipt_quantstats as quant


REPORT = quant.REPORT.with_name("native_decision_receipt_billing.json")


def compatible_failures(order, effort, bill, width):
    if type(width) is not int or width < 1 or type(bill) is not int or bill < 1:
        raise ValueError("Use a positive integer charge and bucket")
    cumulative = 0
    matches = []
    for check in order:
        cumulative += effort[check]
        if (cumulative + width - 1) // width == bill:
            matches.append(check)
    if not matches:
        raise ValueError("Charge is inconsistent with the quote and order")
    return tuple(matches)


def decode_meter(order, effort, accepted, bill, width):
    if accepted:
        expected = (sum(effort[name] for name in order) + width - 1) // width
        if bill != expected:
            raise ValueError("The bill does not cover all passing checks")
        return tuple((name, True) for name in order)
    candidates = compatible_failures(order, effort, bill, width)
    prefix = tuple((name, True) for name in order[:order.index(candidates[0])])
    return (*prefix, (candidates[0], False)) if len(candidates) == 1 else prefix


def meter_observation(order, effort, accepted, amount, width):
    return decode_meter(order, effort, accepted, (amount + width - 1) // width, width)


def rates_for(ticket, effort):
    rates = tuple((f, effort[f]) for f in ticket[0][5])
    if any(type(value) is not int or value < 1 for _, value in rates):
        raise ValueError("Expected positive integer call prices")
    return quant.r.commitment(rates)


def signed_meter(ticket, amount, width, effort):
    if type(amount) is not int or type(width) is not int or amount < 1 or width < 1:
        raise ValueError("Invalid meter or billing width")
    bill = (amount + width - 1) // width
    body = ("native-audit-bill/v1", quant.r.commitment(ticket), width, rates_for(ticket, effort), bill)
    return body, quant.r.sign(quant.KEY, body)


def verified_meter(ticket, payment, order, effort, accepted, width):
    _, namespace, view, scope, required, _, mode, _ = ticket[0]
    verdict, _ = quant.consumed(ticket, namespace, view, scope, tuple(required), order, mode)
    if mode not in ("verdict", "witness") or verdict != accepted:
        raise ValueError("Expected a matching short-circuit decision")
    body, signature = payment
    bill, = quant.r.verify(quant.KEY, (tuple(body), signature), "native-audit-bill/v1", quant.r.commitment(ticket),
                           width, rates_for(ticket, effort))
    return bill, decode_meter(order, effort, accepted, bill, width)


def pack_witness(order, effort, verdict, amount, width, failed):
    bill = (amount + width - 1) // width
    if verdict:
        if failed is not None or amount != sum(effort[name] for name in order):
            raise ValueError("Pass must have paid every check")
        return verdict, bill
    candidates = compatible_failures(order, effort, bill, width)
    if failed not in candidates:
        raise ValueError("The failure is inconsistent with the bill")
    if len(candidates) == 1:
        return verdict, bill
    return verdict, bill, candidates.index(failed)


def unpack_witness(order, effort, payload, width):
    verdict, bill, *rank = payload
    if type(verdict) is not bool or type(bill) is not int:
        raise ValueError("Invalid metered proof")
    if verdict:
        if rank or (sum(effort[name] for name in order) + width - 1) // width != bill:
            raise ValueError("A passing bill must cover every check")
        return tuple((name, True) for name in order)
    candidates = compatible_failures(order, effort, bill, width)
    if len(candidates) == 1 and not rank:
        failed, = candidates
    elif len(candidates) > 1 and len(rank) == 1 and type(rank[0]) is int and 0 <= rank[0] < len(candidates):
        failed = candidates[rank[0]]
    else:
        raise ValueError("Missing or unexpected failure index")
    return tuple((name, name != failed) for name in order[:order.index(failed)+1])


def adaptive(episodes, seed, effort):
    modes = ("verdict", "meter/1", "meter/2", "meter/4", "witness")
    receipts, information = {m: Counter() for m in modes}, Counter()
    for stages in episodes:
        ranks = {mode: quant.Ranking(seed, effort, "decay") for mode in modes}
        for index, (required, facts) in enumerate(stages):
            for mode, heuristic in ranks.items():
                order = heuristic.order(required, index)
                failed = next((name for name in order if not facts[name]), None)
                executed = order if failed is None else order[:order.index(failed) + 1]
                accepted = failed is None
                charge = sum(effort[name] for name in executed)
                witness = tuple((name, name != failed) for name in executed)
                if mode == "witness":
                    for width in (1, 2, 4):
                        packed = pack_witness(order, effort, accepted, charge, width, failed)
                        if unpack_witness(order, effort, packed, width) != witness:
                            raise AssertionError("Compact payload changed the observed prefix")
                        bill = (charge + width - 1)//width
                        reference = accepted, bill, failed
                        information.update({f"full_payload_bytes/{width}": len(quant.r.encoding(reference)),
                                            f"packed_payload_bytes/{width}": len(quant.r.encoding(packed)),
                                            f"batches_without_extra_witness/{width}": len(packed) == 2})
                        if not accepted:
                            possibilities = compatible_failures(order, effort, (charge + width - 1) // width, width)
                            information.update({f"rejects/{width}": 1, f"ambiguous/{width}": len(possibilities) > 1,
                                                f"fixed_bits/{width}": (len(possibilities) - 1).bit_length()})
                    evidence = witness
                elif mode == "verdict":
                    evidence = witness if accepted or len(required) == 1 else ()
                else:
                    width = int(mode.split("/")[-1])
                    evidence = meter_observation(order, effort, accepted, charge, width)
                    if width == 1 and evidence != witness:
                        raise AssertionError("An exact deterministic meter failed to decode the rejection witness")
                heuristic.update(evidence)
                receipts[mode].update(calls=charge, batches=1, observed_checks=len(evidence),
                                      accepted=int(accepted))
    if receipts["witness"] != receipts["meter/1"]:
        raise AssertionError("Exact billing and witnesses should lead to the same executions")
    return dict(totals=receipts, failure_information=information)


def quantstats():
    dev, groups = quant.datasets()
    valued = quant.captured(dev + [pair for rows in groups.values() for pair in rows])
    prior = {f: [valued[quant.DEV_VERSION][case][f]["ok"] for case, _ in dev] for f in quant.FAMILIES}
    effort = {name: check.effort for name, check in quant.checks(dev[0][1]).items()}
    result = {}
    for schedule, phases in quant.SCHEDULES.items():
        sequences = []
        for cases in groups.values():
            orders = [quant.BUNDLES[i % len(quant.BUNDLES)] for i in range(len(cases))]
            releases = [phases[min(2, 3*i // len(cases))][1] for i in range(len(cases))]
            sequences.append([(required, {f: valued[version][case][f]["ok"] for f in required})
                              for required, version, (case, _) in zip(orders, releases, cases)])
        result[schedule] = adaptive(sequences, prior, effort)
    return result


def edgartools_rows():
    original = quant.load(edgar.panel.OUT)
    recorded = quant.load(edgar.REPORT)
    if quant.r.commitment(original) != recorded["source_digest"]:
        raise ValueError("EdgarTools receipts refer to a different native release panel")
    return original["rows"]


def indistinguishability(rows):
    before, after = edgar.EARLY, edgar.RELEASE_BEFORE_FIX

    def succeeds(row, release):
        return row["outputs"][release]["value"] == row["expected"]

    annual = [row for row in rows if row["period"] == "annual" and not succeeds(row, before) and succeeds(row, after)]
    quarter = [row for row in rows if row["period"] == "quarterly" and succeeds(row, before) and not succeeds(row, after)]
    pairs = [(a, q) for a, q in product(annual, quarter) if a["ticker"] == q["ticker"]]
    if not pairs:
        raise ValueError("Expected matching issuer reports with opposite rejection causes")
    evidence = [dict(issuer=a["ticker"], annual=a["accession"], quarterly=q["accession"],
                     native_expected=[a["expected"], q["expected"]],
                     actual={version: [row["outputs"][version]["value"] for row in (a, q)]
                             for version in (before, after)}) for a, q in pairs]
    horizon = 12
    # A rejected-only trace is the same in both worlds at every order.
    def costs(first, releases):
        return sum(1 + int(chosen != failed) for chosen, failed in zip(first, releases))

    before_failure, after_failure = ("annual",) * horizon, ("quarterly",) * horizon
    schedules = tuple(product(("annual", "quarterly"), repeat=horizon))
    minimax_extra = min(max(costs(s, before_failure), costs(s, after_failure)) for s in schedules) - horizon
    adaptive_results = {}
    for label, route in (("before", before_failure), ("after", after_failure),
                         ("switch", before_failure[:horizon//2] + after_failure[horizon//2:])):
        methods = {}
        for feedback in ("verdict", "meter/2", "meter/1", "witness"):
            initial = "annual"
            meter = 0
            for failing in route:
                other = "annual" if initial == "quarterly" else "quarterly"
                order = initial, other
                cost = 1 + int(initial != failing)
                meter += cost
                if feedback == "witness":
                    initial = failing
                elif feedback.startswith("meter/"):
                    width = int(feedback.split("/")[-1])
                    observed = meter_observation(order, dict.fromkeys(order, 1), False, cost, width)
                    if observed and observed[-1][1] is False:
                        initial = observed[-1][0]
            methods[feedback] = dict(calls=meter, excess=meter-horizon)
        adaptive_results[label] = methods
    return dict(paired_actual_edgar_reports=evidence, releases=[before, after], horizon=horizon,
                stable_verdict_only_worst_case_excess=minimax_extra, strategies=adaptive_results)


def measure():
    return dict(quantstats=quantstats(), edgartools_counterexample=indistinguishability(edgartools_rows()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    result = json.loads(quant.r.encoding(measure()))
    if args.record:
        quant.save(REPORT, result)
    elif result != quant.load(REPORT):
        raise ValueError("The metered-receipt experiment changed")
    for schedule, row in result["quantstats"].items():
        print(schedule, {m: counts["calls"] for m, counts in row["totals"].items()}, row["failure_information"])
    brief = result["edgartools_counterexample"]
    print("EdgarTools pairs", len(brief["paired_actual_edgar_reports"]),
          "horizon", brief["horizon"], "worst excess under verdict-only", brief["stable_verdict_only_worst_case_excess"])
