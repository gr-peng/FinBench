"""Cross replay paired invoices with measured FINCH signatures and hidden profile drift."""

import argparse
from collections import Counter, defaultdict
from itertools import product
import json
from pathlib import Path

import finch_drift_renewal_experiment as finch
import finch_financial_loss as engine
import vintage_queue_interactive_claim_pairs as billing


load = finch.history.study.load
save = finch.study.save
ROOT = Path(__file__).resolve().parent
SPEC = ROOT / "data/market_receipts/finch_financial_loss_protocol.json"
REPORT = finch.history.RESULTS / "finch_financial_loss_summary.json"
TRACES = finch.history.RESULTS / "finch_financial_loss_traces.json"
SEAL = finch.history.RESULTS / "finch_financial_loss_sha256.json"
FIXTURE_KEY = b"finch-financial-loss-archive"


def inputs():
    spec = load(SPEC)
    _, _, signatures, _ = finch.facts()
    pair_source = load(billing.REPORT)
    if pair_source["source"] != billing.benchmark.files.sha(billing.benchmark.SEAL.read_bytes()):
        raise ValueError("Paired invoices are detached from their source replay")
    by_archive = defaultdict(list)
    for index, row in enumerate(pair_source["rows"]):
        if row["matched"]:
            by_archive[row["archive"]].append((index, row))
    return spec, signatures, by_archive, pair_source["counts"]


def offers(rows, layout, unit):
    def ticks(amount):
        value = unit * amount
        if value != int(value):
            raise ValueError("A measured invoice is not on the declared billing grid")
        return int(value)

    return tuple(engine.Offer(f'{row["archive"]}/{index}', tuple(layout[ordinal % len(layout)]),
                              ticks(row["paid_without"]), ticks(row["paid_with"]), row["fee"])
                 for ordinal, (index, row) in enumerate(rows))


def policies(spec, max_wrong):
    ablate = spec["policy_ablations_at"]
    result = {
        "fresh": engine.Policy("fresh"),
        "raw_exact": engine.Policy("raw"),
        "sticky": engine.Policy("sticky", feedback=True),
        "count/1": engine.Policy("count", 1, decision_quote=True, feedback=True),
        "myopic/" + str(ablate): engine.Policy("myopic", ablate, decision_quote=True, feedback=True),
        "loss_raw/" + str(ablate): engine.Policy("loss", ablate, feedback=True),
        "loss_no_feedback/" + str(ablate): engine.Policy("loss", ablate, decision_quote=True),
    }
    for limit in spec["limits"]:
        result[f"loss/{limit}"] = engine.Policy("loss", limit, decision_quote=True, feedback=True)
        if limit:
            result[f"economic/{limit}"] = engine.Policy("loss", limit, decision_quote=True, feedback=True, economic=True)
        result[f"equal_bound_count/{limit}"] = engine.Policy("count", limit // max_wrong,
                                                           decision_quote=True, feedback=True)
    return result


def rollup(rows):
    total = Counter()
    peak = 0
    for values in rows:
        total.update(values)
        peak = max(peak, values["worst_spell_regret"])
    total["worst_spell_regret"] = peak
    return dict(total)


def measure():
    spec, signatures, archives, pair_counts = inputs()
    all_offers = {archive: {label: offers(rows, layout, spec["invoice_ticks_per_unit"])
                            for label, layout in spec["layouts"].items()}
                  for archive, rows in archives.items()}
    max_wrong = max(max(abs(left - right) for left, right in (offer.costs(sig) for sig in signatures.values()))
                    for layouts in all_offers.values() for rows in layouts.values() for offer in rows)
    methods = policies(spec, max_wrong)
    table, details, trace = defaultdict(dict), {}, {}
    for archive, layout, schedule, price_label in product(archives, spec["layouts"], spec["schedules"], spec["prices"]):
        tasks = all_offers[archive][layout]
        switches = [(percent * len(tasks) // 100, world) for percent, world in spec["schedules"][schedule]]
        actual = finch.expand(switches, len(tasks))
        prices = engine.Prices(**spec["prices"][price_label])
        name = "/".join((archive, layout, schedule, price_label))
        baseline_oracle = sum(min(offer.costs(signatures[world])) for offer, world in zip(tasks, actual))
        details[name] = {"oracle_paid_ticks": baseline_oracle, "policies": {}}
        captures = archive == "edgar" and layout == "mixed" and schedule == "interleaved" and price_label == "cheap_action_quote"
        for label, policy in methods.items():
            capture = captures and label in ("raw_exact", "count/1", "loss/0", "loss/4", "loss_raw/4")
            provider = engine.Provider(name, signatures, tasks, actual, prices, key=FIXTURE_KEY)
            result, events = engine.run(provider, policy, capture)
            if result["paid_ticks"] - baseline_oracle != result["regret_ticks"]:
                raise AssertionError("Charged regret does not reproduce against the full-information oracle")
            if label.startswith(("loss/", "loss_raw/", "loss_no_feedback/", "equal_bound_count/", "economic/")):
                limit = int(label.split("/")[-1])
                if result["worst_spell_regret"] > limit:
                    raise AssertionError("A profile spell exceeded its public monetary limit")
            details[name]["policies"][label] = result
            table[price_label].setdefault(label, []).append(result)
            if events:
                trace[f"{name}/{label}"] = events
    return dict(views_per_policy_and_price=sum(len(rows) for rows in archives.values()) *
                                               len(spec["schedules"]) * len(spec["layouts"]),
                paired_invoice_counts=pair_counts, input_archives={a: len(rows) for a, rows in archives.items()},
                single_error_upper_bound=max_wrong, protocol=spec, sessions=details,
                totals={price: {label: rollup(rows) for label, rows in values.items()} for price, values in table.items()}), trace


def hashes():
    sources = (Path(__file__), ROOT / "finch_financial_loss.py", SPEC, REPORT, TRACES, billing.REPORT,
               finch.history.SEAL, finch.SPEC, billing.benchmark.SEAL)
    return {str(path.relative_to(ROOT)): billing.benchmark.files.sha(path.read_bytes()) for path in sources}


def checked():
    if load(SEAL) != hashes():
        raise ValueError("The FINCH financial-loss replay has changed")
    return load(REPORT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    result, trace = json.loads(json.dumps(measure()))
    if args.record:
        save(REPORT, result)
        save(TRACES, trace)
        save(SEAL, hashes())
    elif checked() != result or load(TRACES) != trace:
        raise ValueError("FINCH financial-loss replay did not reproduce")
    for name, results in result["totals"].items():
        print(name)
        print(json.dumps({label: [row["evidence_ticks"], row["regret_ticks"], row["worst_spell_regret"],
                                  row["avoidable_ticks"]]
                          for label, row in results.items()}, sort_keys=True))
