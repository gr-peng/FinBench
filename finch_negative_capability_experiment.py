"""Replay typed negative capabilities and optimize package-level procurement."""

import argparse
from collections import Counter
import json
from pathlib import Path

import finch_effect_discovery_experiment as study
import finch_negative_capability as cap
import finch_capability_procurement as purchase

r = study.rules
PROTOCOL = study.DATA / "finch_negative_capability_protocol.json"
NATIVE = study.study.RESULTS / "finch_negative_provider_probes.json"
REPORT = study.study.RESULTS / "finch_negative_capability_summary.json"
TRACES = study.study.RESULTS / "finch_negative_capability_traces.json"
SEAL = study.study.RESULTS / "finch_negative_capability_sha256.json"


def preparations():
    old_protocol, epochs, develop, held = study.data()
    probes, new = study.load(NATIVE), study.load(PROTOCOL)
    if study.load(study.SEAL) != study.hashes():
        raise ValueError("The earlier provider observations changed")
    if (epochs["calc"] != probes["calc"]["version"]
            or epochs["hyperformula"] != probes["hyperformula"]["version"]):
        raise ValueError("Independent calibration used a different engine generation")
    by_order = {}
    linux = set()
    for name, sample in probes["calc"]["workbooks"].items():
        order = int(name.split("/")[1])
        if (sample["xlsx"]["sheet_here"] != {"error": "calc:525"}
                or sample["native"]["sheet_here"] != order):
            raise ValueError("The Calc adapters did not agree with the capability contract")
        by_order[order] = sample["native"]["sheet_here"]
        linux.add(sample["xlsx"]["system_metadata"])
    if len(linux) != 1:
        raise ValueError("The controlled Calc platform metadata changed")
    actual_hf = probes["hyperformula"]["outputs"]
    if (set(probes["hyperformula"]["available"]) != {"SHEET"}
            or any(actual_hf[k] != {"error": "hf:NAME"} for k in ("filename", "system_metadata"))):
        raise ValueError("The pinned HyperFormula capability changed")
    declarations = {(epochs["calc"], "xlsx", "sheet_here"): {"error": "calc:525"},
                    (epochs["hyperformula"], "gpl", "filename"): actual_hf["filename"],
                    (epochs["hyperformula"], "gpl", "system_metadata"): actual_hf["system_metadata"]}
    training = [dict(row, step=-1) for row in develop if row["name"] == "base"]
    order = old_protocol["variants"]
    split = len(order) // 2
    cases = sorted({row["case"] for row in held})
    streams = {name: [] for name in ("natural", "route_change", "adapter_change", "timeout", "lease")}
    for step, row in enumerate(held):
        public = dict(row, step=step)
        late = order.index(row["name"]) >= split
        for name in streams:
            entry = public.copy()
            if name == "route_change" and late:
                entry["route"] = {"calc": "hyperformula"}
            elif name == "adapter_change" and late:
                entry["adapter"] = {"calc": "native"}
                answers = {p: a.copy() for p, a in row["answers"].items()}
                answers["calc"]["sheet_here"] = by_order[row["context"]["sheet_order"]]
                entry["answers"] = answers
            elif name == "timeout" and row["name"] == "base" and row["case"] in cases:
                entry["timeout"] = {"calc": "filename", "hyperformula": "reference_value"}
            streams[name].append(entry)
    keys = study.load(study.REPORT)["metrics"]["batched_audit/13"]["rules"]
    historical = [r for r in develop if r["name"] in ("base", "correlated")]
    eligible = r.trusted_support(historical, old_protocol["families"])
    return new, epochs, training, streams, keys, eligible, declarations, next(iter(linux)), actual_hf["system_metadata"]


def registry(keys, eligible, eras):
    return {k: r.freeze(k, fields, eligible[k], eras) for k, fields in keys.items()}


def baseline(source, catalogue, train, families, mode):
    cache = r.Cache(source, catalogue)
    model = cap.Policy(source, cache, mode)
    for row in train:
        for provider in r.PROVIDERS:
            for family in families:
                model.run(row["id"], provider, family, row["context"])
    source.paid = 0
    cache.stats.clear()
    return model


def replay(all_streams, eras, training, catalogue, declarations, prices):
    families = tuple(catalogue)
    output, failures = {}, {}
    for name, workload in all_streams.items():
        output[name], failures[name] = {}, {}
        length = len(workload)
        for bundled in (False, True):
            unit = "bundle" if bundled else "formula"
            table, trace = {}, {}
            for strategy in ("fresh", "positive_only", "any_error", "epoch_only", "typed"):
                authority = cap.Provider(training + workload, eras, families, declarations, bundled=bundled,
                                         price=prices["catalogue_quote"], lease=32 if name == "lease" else length,
                                         stop=length)
                policy = baseline(authority, {} if strategy == "fresh" else catalogue, training, families, strategy)
                results, errors = Counter(), []
                for row in workload:
                    for provider in r.PROVIDERS:
                        for family in families:
                            answer = policy.run(row["id"], provider, family, row["context"])
                            expected = r.value_from(row, family, provider)
                            results.update(queries=1, wrong=answer != expected,
                                           suppressed_success=r.failed(answer) and not r.failed(expected),
                                           false_success=not r.failed(answer) and r.failed(expected))
                            if expected != answer and len(errors) < 16:
                                errors.append(dict(query=row["id"], provider=provider, family=family,
                                                   returned=answer, expected=expected))
                table[strategy] = dict(results, provider_attempts=authority.paid,
                                       diagnostic_ticks=authority.capability_ticks, events=policy.stats,
                                       total_ticks={str(p): p * authority.paid + authority.capability_ticks
                                                    for p in prices[unit]})
                trace[strategy] = errors
            output[name][unit], failures[name][unit] = table, trace
    return output, failures


def with_extra(rows, linux, hf_error):
    expanded = []
    for item in rows:
        answers = {provider: answers.copy() for provider, answers in item["answers"].items()}
        answers["calc"]["system_metadata"] = linux
        answers["hyperformula"]["system_metadata"] = hf_error
        expanded.append(dict(item, answers=answers))
    return expanded


def forecast(workload, source, cache, catalogue, ledger):
    """Predict avoidable packages with only the currently verified inventory."""
    offers, groups, missing = {}, {}, []
    for row in workload:
        for provider in r.PROVIDERS:
            route = source.metadata(row["id"], provider)
            epoch = source.epoch(row["id"], provider)
            deps, unresolved, rest = set(), False, {}
            for family, contract in catalogue.items():
                positive = r.scope_key(contract, family, provider, epoch, row["context"])
                if positive in cache.data or ledger.lookup(route, family) is not None:
                    continue
                candidate = source.offer(route, family)
                if candidate is None:
                    unresolved = True
                    rest[family] = None
                else:
                    aid = r.commitment(candidate.key)
                    offers.setdefault(aid, (candidate, route))
                    deps.add(aid)
                    rest[family] = aid
            if rest:
                identity = f"{row['id']}:{provider}"
                groups[identity] = row, provider, route, rest
                missing.append((identity, frozenset(deps), not unresolved))
    return offers, groups, missing


def plan_case(workload, era, catalogue, declarations, quote, pricing, *, warm, lease):
    families = tuple(catalogue)
    sample = cap.Provider(workload, era, families, declarations, bundled=True, price=quote,
                          lease=lease, stop=len(workload))
    positive = r.Cache(sample, catalogue)
    if warm:
        for row in workload:
            for provider in r.PROVIDERS:
                for family in families:
                    positive.run(row["id"], provider, family, row["context"])
    offers, groups, candidates = forecast(workload, sample, positive, catalogue, cap.Ledger())
    missing = [purchase.Demand(name, deps, pricing, resolves) for name, deps, resolves in candidates]
    values = {k: offer.price for k, (offer, _) in offers.items()}
    choices = {"pay_as_needed": frozenset(), "independent_marginals": purchase.marginal(values, missing),
               "joint": purchase.maximum_closure(values, missing), "always_buy": frozenset(values)}
    out = {}
    for strategy, chosen in choices.items():
        provider = cap.Provider(workload, era, families, declarations, bundled=True, price=quote,
                                lease=lease, stop=len(workload))
        ledger = cap.Ledger()
        acquired = set()
        errors = 0
        for row, name, route, required in groups.values():
            for family, key in required.items():
                if key in chosen:
                    if key not in acquired:
                        offer, _ = offers[key]
                        ledger.admit(offer, provider.buy(offer, route), route)
                        acquired.add(key)
                    answer = ledger.lookup(route, family)
                else:
                    answer, = r.verify(cap.KEYS[name], provider.read(row["id"], name, family), "read", name,
                                       provider.epoch(row["id"], name), row["id"], family, r.commitment(row["context"]))
                errors += answer != r.value_from(row, family, name)
        cost = provider.paid * pricing + provider.capability_ticks
        predicted = len(groups) * pricing - purchase.net(chosen, missing, values)
        if cost != predicted or errors:
            raise ValueError("The public package plan and independently metered responses diverged")
        out[strategy] = dict(bundles=provider.paid, wrong=errors, quotes=len(chosen), total_ticks=cost)
    return dict(billed_without_reuse=len(groups),
                potential_groups=sum(m.resolvable for m in missing), quotes=len(offers),
                jointly_blocked=sum(m.resolvable and len(m.blockers) > 1 for m in missing), metrics=out)


def portfolios(workload, era, rules, compatibility, declarations, linux, hf_error, prices):
    enriched = with_extra(workload, linux, hf_error)
    full = registry(rules, compatibility, era)
    expanded = registry(dict(rules, system_metadata=[]), dict(compatibility, system_metadata={"calc": "calc"}), era)
    cases = {
        "natural_warm": (workload, full, prices["catalogue_quote"], True, len(workload)),
        "complementary_warm": (enriched, expanded, prices["extended_quote"], True, len(enriched)),
        "overlapping_leases": (enriched, expanded, prices["extended_quote"], True, 24),
        "short_horizon": (enriched[:2], expanded, prices["extended_quote"], True, 2),
        "cold_unknown": (enriched, expanded, prices["extended_quote"], False, len(enriched)),
    }
    return {label: {str(p): plan_case(rows, era, catalogue, declarations, quote, p, warm=warm, lease=lease)
                    for p in prices["bundle"]} for label, (rows, catalogue, quote, warm, lease) in cases.items()}


def rolling(workload, training, era, catalogue, declarations, quote, price, policy):
    families = tuple(catalogue)
    source = cap.Provider(training + workload, era, families, declarations, bundled=True, price=quote,
                          lease=len(workload), stop=len(workload))
    positive = baseline(source, catalogue, training, families, "positive_only").positive
    ledger = cap.Ledger()
    decisions, errors = [], 0
    for i, row in enumerate(workload):
        for provider in r.PROVIDERS:
            route = source.metadata(row["id"], provider)
            if policy in ("joint", "independent"):
                offers, _, candidates = forecast(workload[i:], source, positive, catalogue, ledger)
                options = {k: v[0].price for k, v in offers.items()}
                demands = [purchase.Demand(name, deps, price, resolves) for name, deps, resolves in candidates]
                select = purchase.maximum_closure if policy == "joint" else purchase.marginal
                planned = select(options, demands)
                current = next((d for d in demands if d.key == f"{row['id']}:{provider}"), None)
                buy = (current.blockers if current and current.resolvable and current.blockers <= planned
                       else frozenset())
                for key in sorted(buy):
                    quote_obj, _ = offers[key]
                    ledger.admit(quote_obj, source.buy(quote_obj, route), route)
                    decisions.append(dict(query=row["id"], provider=provider, family=quote_obj.family,
                                          step=quote_obj.issued, price=quote_obj.price))
            elif policy == "always_acquire":
                for family in families:
                    quote_obj = source.offer(route, family)
                    if quote_obj is not None and ledger.lookup(route, family) is None:
                        ledger.admit(quote_obj, source.buy(quote_obj, route), route)
                        decisions.append(dict(query=row["id"], provider=provider, family=family,
                                              step=quote_obj.issued, price=quote_obj.price))
            for family in families:
                answer = ledger.lookup(route, family)
                if answer is None:
                    answer = positive.run(row["id"], provider, family, row["context"])
                errors += answer != r.value_from(row, family, provider)
    return dict(wrong=errors, bundles=source.paid, negative_leases=len(decisions),
                diagnostic_ticks=source.capability_ticks, total_ticks=source.paid * price + source.capability_ticks), decisions


def live_portfolios(workload, training, eras, rules, compatibility, declarations, linux, hf_error, prices):
    streams = {
        "natural": (workload, training, registry(rules, compatibility, eras), prices["catalogue_quote"]),
        "complementary": (with_extra(workload, linux, hf_error), with_extra(training, linux, hf_error),
                          registry(dict(rules, system_metadata=[]), dict(compatibility, system_metadata={"calc": "calc"}),
                                   eras), prices["extended_quote"]),
    }
    rows, prior, catalogue, quote = streams["complementary"]
    streams["short"] = (rows[:2], prior, catalogue, quote)
    tables, decisions = {}, {}
    for name, (rows, prior, catalogue, quote) in streams.items():
        tables[name], decisions[name] = {}, {}
        for price in prices["bundle"]:
            result, trace = {}, {}
            for mode in ("positive_only", "always_acquire", "independent", "joint"):
                result[mode], trace[mode] = rolling(rows, prior, eras, catalogue, declarations, quote, price, mode)
            tables[name][str(price)], decisions[name][str(price)] = result, trace
    return tables, decisions


def measure():
    cfg, eras, train, streams, keys, eligible, declaration, linux, hf_error = preparations()
    prices = cfg["pricing"]
    table, traces = replay(streams, eras, train, registry(keys, eligible, eras), declaration, prices)
    procure = portfolios(streams["natural"], eras, keys, eligible, declaration, linux, hf_error, prices)
    live, leases = live_portfolios(streams["natural"], train, eras, keys, eligible, declaration, linux, hf_error, prices)
    return dict(states=table, portfolios=procure, rolling=live, epochs=eras,
                holdout_views=len(streams["natural"])), dict(failures=traces, procurement=leases)


def hashes():
    paths = (PROTOCOL, NATIVE, REPORT, TRACES, study.SEAL, Path(__file__), Path(cap.__file__),
             Path(purchase.__file__), study.study.ROOT / "finch_negative_engine_probe.py")
    return {str(p.relative_to(study.study.ROOT)): r.commitment(p.read_text()) for p in paths}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--record", action="store_true")
    modes.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    result, trace = json.loads(json.dumps(measure()))
    if args.record:
        study.study.save(REPORT, result)
        study.study.save(TRACES, trace)
        study.study.save(SEAL, hashes())
    elif not args.pilot and (study.load(SEAL) != hashes() or (study.load(REPORT), study.load(TRACES)) != (result, trace)):
        raise ValueError("The FINCH negative-capability experiment changed")
    for name, modes in result["states"].items():
        print(name, {unit: {k: (v["wrong"], v["provider_attempts"], v["diagnostic_ticks"])
                            for k, v in row.items()} for unit, row in modes.items()})
    for name, trials in result["portfolios"].items():
        print(name, {price: {k: v["total_ticks"] for k, v in row["metrics"].items()}
                     for price, row in trials.items()})
    for name, trials in result["rolling"].items():
        print(name + "_rolling", {price: {k: v["total_ticks"] for k, v in row.items()}
                                  for price, row in trials.items()})
