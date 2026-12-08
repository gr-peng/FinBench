"""Train price-reusable proof-depth predictions and test them on held workflows."""

import argparse
from collections import Counter
import json

import numpy as np

from campus_api import Campus, FLASH, cost
import vintage_queue_certificate_curve as curve

joint, methods = curve.evidence, curve.prior
ROOT, files, archive, record = methods.ROOT, methods.files, methods.archive, methods.record
NAME = "vintage_queue_certificate_curve"
PROTOCOL = methods.PROTOCOL.with_name(f"{NAME}_protocol.json")
MANIFEST = methods.MANIFEST.with_name(f"{NAME}_sources.json")
BANK = methods.TRACE.with_name(f"{NAME}_bank.json.gz")
REQUESTS = methods.REQUESTS.with_name(f"{NAME}_requests.json")
RESPONSES = methods.RESPONSES.with_name(f"{NAME}_responses.json")
SUMMARY = methods.SUMMARY.with_name(f"{NAME}_summary.json")
TRACE = methods.TRACE.with_name(f"{NAME}_traces.json.gz")
SEAL = methods.SEAL.with_name(f"{NAME}_sha256.json")
POLICIES = ("incumbent", "quote_forecast", "always", "fixed_score", "curve", "adaptive", "residual",
            "low_rate_score", "virtual")


def registration():
    paths = (PROTOCOL, BANK, methods.SEAL, methods.prior.SEAL, ROOT / f"{NAME}.py",
             ROOT / f"{NAME}_experiment.py")
    return {str(p.relative_to(ROOT)): files.sha(p.read_bytes()) for p in paths}


def acquire(cfg):
    assets = dict(archive.philly.acquire(item) for item in cfg["receivers"].items())
    record(MANIFEST, dict(registration=registration(), assets=assets))
    print(f"Pinned {len(assets)} proof-depth workbooks", flush=True)


def new_pair(receiver, slots, groups):
    return joint.paired.Pair(receiver.compiled, slots, tuple(receiver.policies[s] for s in ("fifo", "reorder")), groups)


def actual_gain(case, tariff):
    return float(case.base[0] - case.base[1] + tariff.fee(case.delays[0]) - tariff.fee(case.delays[1]))


def develop(cfg):
    paths, sources = [], {}
    truth = methods.tariffs_for(cfg)
    for study in (methods.prior, methods):
        manifest = files.load(study.MANIFEST)
        context = cfg | {"seed": files.load(study.PROTOCOL)["seed"]}
        for name, layout, receiver, market, slots, groups, _ in methods.prior.prior.panel_data(context, manifest):
            if name == "edgar":
                continue
            sources[study.NAME] = files.sha(study.SEAL.read_bytes())
            for i, case in enumerate(market):
                if not methods.prior.forecast(case, tuple(truth.values()))[0]:
                    continue
                pair = new_pair(receiver, slots[i], groups)
                try:
                    service = joint.Planner(pair, 1., cfg["quote_price"], 100, "none", 1, cfg["seed"])
                    read = methods.prior.make_reader(receiver.batches[i])
                    for style, actual in truth.items():
                        x, bounds = curve.observed_path(case, service, service.new((actual,)), read)
                        gain = actual_gain(case, actual)
                        if bounds[-1] != (gain, gain):
                            raise ValueError("Full development shadow failed to reproduce the paired settled cost")
                        paths.append(dict(origin=f"{study.NAME}/{layout}/{case.authority}",
                                          source=study.NAME, profile=name, style=style, gain=gain,
                                          bounds=bounds, features=x))
                finally:
                    pair.close()
            print(f"develop {study.NAME}/{name}/{layout}", flush=True)
    normalized = json.loads(json.dumps(dict(sources=sources, rows=paths)))
    record(BANK, normalized)
    print(f"Archived {len(paths)} development paths and {sum(len(x['bounds']) for x in paths)} prefixes", flush=True)


def prompt(menu, rate, already):
    return ("Return only JSON with the integer key invoice and a horizon in paid task steps. "
            "Select the horizon with largest expected certified gross savings minus expected paid steps times price. "
            "Use zero if no positive net option. Historical forecasts are listed per horizon. "
            f"Price per future paid task {rate}. Prior payments {already} are already incurred. "
            + json.dumps([dict(h=h, p=round(row.probability, 5), gross=round(row.benefit, 5),
                               paid_steps=round(row.depth, 5)) for h, row in enumerate(menu)]))


def outcome(accept=False, paid=0.0, steps=(), bound=None, **extras):
    return dict(accept=bool(accept), paid=float(paid), steps=list(steps), bound=bound, **extras)


def scorecase(case, actual, result):
    gain = actual_gain(case, actual)
    bound = result["bound"]
    if bound is not None and not bound[0] - joint.EPS <= gain <= bound[1] + joint.EPS:
        raise ValueError("The certificate is inconsistent with the adjudicated financial workflow")
    value = gain if result["accept"] else 0.
    return dict(result, gain=gain, net=value - result["paid"], gross=value, day=case.day, authority=case.authority)


def infer(case, planner, state, bank, prefix, budget, price, strategy):
    effective = .25 if strategy == "low_rate_score" else price
    estimate = bank.estimate(curve.features(case, planner, state), prefix, effective, state.paid,
                             budget, residual=strategy == "residual")
    depth, net = curve.best_depth(estimate, effective, fixed=strategy == "fixed_score")
    return estimate, depth, net


def guarded(case, planner, bank, initial, read, price, cap, method, quote, buy, choose_model=None):
    intervals, operations = [], []
    state, free = curve.free_prefix(planner, initial)
    operations.extend(free)
    lo, hi = planner.bounds_for(state)
    if lo > state.paid + joint.EPS or hi <= state.paid + joint.EPS:
        return outcome(lo > state.paid + joint.EPS, bound=(lo, hi))
    sealed = joint.by_reply(initial.tariffs, quote.quote) if quote is not None else {None: initial.tariffs}
    projected = {}
    futures = int((cap - state.paid - (quote.cost if quote is not None else 0)) // price)
    for amount, candidates in sealed.items():
        after = planner.priced(state, quote, amount) if quote is not None else state
        projected[amount] = infer(case, planner, after, bank, 0, futures, price, method)
    expected = sum(len(sealed[k]) * max(0, x[2]) for k, x in projected.items()) / len(initial.tariffs)
    if quote is not None:
        expected -= quote.cost
    if method != "always" and expected <= joint.EPS:
        return outcome(bound=(lo, hi), predicted=expected)
    reply = buy(quote.quote) if quote is not None else None
    if quote is not None:
        state = planner.priced(state, quote, reply)
        operations.append(dict(quote=quote.quote.delay, reply=reply, cost=quote.cost))
    menu, depth, estimated_net = projected[reply]
    if method == "always":
        depth = futures
    elif choose_model is not None and estimated_net > joint.EPS:
        selection = choose_model(menu, price, state.paid)
        if selection is not None and 0 <= selection < len(menu):
            depth = selection
    start_budget = depth
    prefix = 0
    while True:
        state, free = curve.free_prefix(planner, state)
        operations.extend(free)
        bound = planner.bounds_for(state)
        if intervals:
            bound = joint.paired.intersection(intervals[-1], bound)
        intervals.append(bound)
        if bound[0] > state.paid + joint.EPS:
            return outcome(True, state.paid, operations, bound, horizon=start_budget, predicted=expected,
                           proof_probability=menu[start_budget].probability, paid_depth=prefix)
        if (bound[1] <= state.paid + joint.EPS or prefix >= depth
                or not any(c.mask for c in state.cursors)):
            break
        if prefix and method in ("adaptive", "residual"):
            _, more, value = infer(case, planner, state, bank, prefix, depth - prefix, price, method)
            depth = min(depth, prefix + more) if value > joint.EPS else prefix
            if prefix >= depth:
                break
        _, free, step = curve.advance_one(planner, state, read, True)
        operations.extend(free)
        if step is None:
            break
        state, charged = step
        if state.paid > cap + joint.EPS:
            raise ValueError("Live acquisition exceeded the declared paid horizon")
        operations.append(charged)
        prefix += 1
    return outcome(False, state.paid, operations, intervals[-1], horizon=start_budget, predicted=expected,
                   proof_probability=menu[start_budget].probability, paid_depth=prefix)


def totals(rows):
    output = Counter(batches=len(rows))
    for row in rows:
        output.update({k: row[k] for k in ("paid", "net", "gross")})
        output["offered"] += row["offered"]
        output["positive"] += row["accept"] and row["gain"] > 0
        output["harmful"] += row["accept"] and row["gain"] < 0
        output["quotes"] += sum("quote" in x for x in row["steps"])
        output["paid_steps"] += sum(x["cost"] > 0 and "arm" in x for x in row["steps"])
        output["entered"] += bool(row.get("paid_depth"))
        if "proof_probability" in row:
            output["brier_sum"] += (row["proof_probability"] - row["accept"]) ** 2
            output["brier_count"] += 1
    return dict(output)


def panel_results(panel, cfg, bank, stage, ask):
    name, term, receiver, market, slots, groups, _ = panel
    tariffs = methods.tariffs_for(cfg)
    registry = tuple(tariffs.values())
    result, asked = {}, False
    model_slice = name == "dispersed" and term == "late"
    if stage == "prepare" and not model_slice:
        return result
    for i, case in enumerate(market):
        eligible, _ = methods.prior.forecast(case, registry)
        if stage == "prepare" and (asked or not eligible):
            continue
        pair = new_pair(receiver, slots[i], groups)
        read = methods.prior.make_reader(receiver.batches[i])
        try:
            for price in cfg["rates"]:
                service = joint.Planner(pair, price, cfg["quote_price"], cfg["cap"], "menu",
                                        cfg["virtual_samples"], cfg["seed"] + i)
                initial = service.new(registry)
                quote = next(iter(service.quotes(initial)), None)
                for style, actual in tariffs.items():
                    key = f"{name}/{term}/{style}/price{price}"
                    model_case = model_slice and style == cfg["tariffs"][0] and price == cfg["rates"][1]
                    settings = POLICIES if stage == "replay" else ()
                    if model_case:
                        settings += ("model",)
                    for policy in settings:
                        request = None
                        def choose(rows, rate, paid):
                            nonlocal request, asked
                            if asked or len(rows) < 2:
                                return None
                            picked, request = ask(prompt(rows, rate, paid))
                            asked = True
                            return picked
                        def buy(order):
                            return actual.fee(order.delay)
                        if policy == "incumbent" or not eligible:
                            scored = outcome()
                        elif policy == "quote_forecast":
                            after = service.priced(initial, quote, buy(quote.quote)) if quote is not None else initial
                            _, deploy = methods.prior.forecast(case, after.tariffs)
                            steps = () if quote is None else (dict(quote=quote.quote.delay, cost=quote.cost),)
                            scored = outcome(deploy, after.paid, steps)
                        elif policy == "virtual":
                            service.random = np.random.default_rng(cfg["seed"] + i)
                            result0 = joint.follow(service, registry, read, buy, "joint")
                            steps = [dict(quote=x["delay"], cost=x["cost"]) if x["kind"] == "quote"
                                     else dict(arm=x["arm"], cost=x["cost"]) for x in result0["actions"]]
                            scored = outcome(result0["accept"], result0["paid"], steps, result0["bound"],
                                             paid_depth=sum(x.get("arm") is not None and x["cost"] > 0 for x in steps))
                        else:
                            gate = policy if policy != "model" else "curve"
                            scored = guarded(case, service, bank, initial, read, price, cfg["cap"], gate, quote, buy,
                                             choose if policy == "model" else None)
                        if stage == "replay":
                            row = scorecase(case, actual, scored)
                            row.update(offered=eligible, request=request)
                            result.setdefault(key, {}).setdefault(policy, []).append(row)
        finally:
            pair.close()
    return result


def collect(cfg, stage):
    manifest = files.load(MANIFEST)
    if registration() != manifest["registration"]:
        raise ValueError("Held sources do not match the registered proof-depth bank")
    bank = curve.PathBank(files.load(BANK)["rows"], cfg["neighbors"])
    responses = files.load(RESPONSES) if stage == "replay" else {}
    prepared, outputs = {}, {}

    def ask(query):
        return methods.prior.prior.previous.request(query, stage, prepared, responses)

    for panel in methods.prior.prior.panel_data(cfg, manifest):
        outputs.update(panel_results(panel, cfg, bank, stage, ask))
        print(f"{stage} {panel[0]}/{panel[1]}", flush=True)
    answer, handle = ask(prompt((curve.Estimate(0, 0, 0), curve.Estimate(.2, 1.2, 1),
                                 curve.Estimate(.5, 3, 1.7), curve.Estimate(.53, 3.18, 2.6)), 1, .25))
    if stage == "prepare":
        record(REQUESTS, prepared)
        print(f"Prepared {len(prepared)} proof depth choices", flush=True)
        return None, None
    if prepared != files.load(REQUESTS):
        raise ValueError("A held language model request was not reproduced")
    api = {key: cost(row["response"]["usage"]["prompt_tokens"], row["response"]["usage"]["completion_tokens"], FLASH)
           for key, row in responses.items()}
    return dict(profiles={k: {p: totals(r) for p, r in methods.items()} for k, methods in outputs.items()},
                api_rmb=api, analytic=dict(answer=answer, handle=handle)), outputs


def live():
    requests = files.load(REQUESTS)
    responses = files.load(RESPONSES) if RESPONSES.exists() else {}
    client = Campus(FLASH)
    for key, prompt in requests.items():
        if key not in responses:
            response = client.complete(prompt, "vintage-queue-certificate-curve", limit=512)
            responses[key] = dict(prompt=prompt, response=response)
            files.save(RESPONSES, responses)
            print(f"Archived proof-depth answers {len(responses)}/{len(requests)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    flags = parser.add_mutually_exclusive_group()
    for option in ("fit", "download", "prepare", "live", "record"):
        flags.add_argument(f"--{option}", action="store_true")
    args = parser.parse_args()
    settings = files.load(PROTOCOL)
    if args.fit:
        develop(settings)
    elif args.download:
        acquire(settings)
    elif args.prepare:
        collect(settings, "prepare")
    elif args.live:
        live()
    else:
        summary, trace = collect(settings, "replay")
        record(SUMMARY, json.loads(json.dumps(summary)))
        record(TRACE, json.loads(json.dumps(trace)))
        paths = (MANIFEST, REQUESTS, RESPONSES, SUMMARY, TRACE, *(ROOT / x for x in registration()),
                 *(archive.philly.archive.RAW / x["file"] for x in files.load(MANIFEST)["assets"].values()))
        hashes = {str(p.relative_to(ROOT)): files.sha(p.read_bytes()) for p in paths}
        if args.record:
            record(SEAL, hashes)
        elif hashes != files.load(SEAL):
            raise ValueError("The held proof-depth replay did not reproduce")
        print(f"Verified {sum(x['curve']['batches'] for x in summary['profiles'].values())} paired conditions")
