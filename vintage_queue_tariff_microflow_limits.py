"""Compare observational and pilot bounds on the same frozen production prefix."""

import argparse
from dataclasses import replace
from itertools import groupby, product

import numpy as np

import vintage_queue_tariff_microflow_experiment as study

OUT = study.SUMMARY.with_name(f"{study.NAME}_limits.json")


def action_bound(regrets, indices):
    return float(regrets[:, indices].max(axis=1).min())


def grouped_losses(costs, model, scope, frames, prices, cfg, histories):
    """All-history answers partition feasible joint models before the pilot choice."""
    regrets = costs - costs.min(axis=0)
    _, labels = np.unique(histories, axis=0, return_inverse=True)
    original = action_bound(regrets, np.arange(len(model)))
    history, after, net = [], [], []
    for label in np.unique(labels):
        matching = labels == label
        baseline = action_bound(regrets, matching)
        gross_best = net_best = baseline
        for frame in frames:
            if prices.charge(len(frame.order), cfg["trial_max_bill"]) > cfg["max_payment"]:
                continue
            query = study.micro.Query("pilot", frame.delay, frame.order)
            answers = study.micro.evaluate(query, costs[:, matching], model[matching], scope[matching],
                                           prices, 0, cfg["max_payment"])
            gross_best = min(gross_best, max(x["regret"] for x in answers))
            net_best = min(net_best, max(x["paid"] + x["regret"] for x in answers))
        history.append(baseline)
        after.append(gross_best)
        net.append(net_best)
    return dict(before=original, complete_history=max(history), complete_history_then_pilot=max(after),
                complete_history_then_paid_pilot=max(net), history_branches=len(history))


def first(market, frames, rows, tariff, cfg):
    model = study.original_bank()
    widths = cfg["width"]
    costs_forecast_oracle = dict(forecast_optimal_loses=0, forecast_optimal_loss=0.0, batches=0)
    tested = None
    attempted = False
    visible = []
    recorded = set()
    exact_tariff = np.array([study.previous.language.semantic_vector(tariff)])
    prices = study.micro.Pricing(cfg["trial_setups"][0], cfg["trial_per_task"], cfg["trial_rate"])
    for _, today in groupby(zip(market, frames, rows, strict=True), key=lambda item: item[0].day):
        staged = []
        for case, available, trace in today:
            projected = study.previous.sets.action_costs(case.public, exact_tariff)
            selected = int(np.argmin(projected[:, 0]))
            realized = [c + tariff.fee(d) for c, d in zip(case.base, case.delays, strict=True)]
            loss = float(realized[selected] - min(realized))
            costs_forecast_oracle["batches"] += 1
            costs_forecast_oracle["forecast_optimal_loses"] += int(loss > 1e-9)
            costs_forecast_oracle["forecast_optimal_loss"] += loss
            if trace["repaired"] and len(model) and tested is None:
                projection = study.previous.sets.action_costs(case.public, model)
                if study.micro.choose(projection)[1] > 1e-9:
                    scope = np.tile(cfg["waivers"], len(model))
                    tables = np.repeat(model, len(cfg["waivers"]), axis=0)
                    costs = np.repeat(projection, len(cfg["waivers"]), axis=1)
                    indices = [study.previous.sets.INDEX[d] for d in sorted(recorded)]
                    tested = grouped_losses(costs, tables, scope, available, prices, cfg, tables[:, indices])
                    tested.update(day=case.day, authority=case.authority, historical_exposures=len(indices),
                                  pilot_exposures=len(available), production_models=len(model))
            delay = case.delays[trace["selected"]]
            staged.append(study.previous.audit.Invoice(delay, tariff.fee(delay) // widths))
        for charge in staged:
            recorded.add(charge.delay)
            visible.append(charge)
            model = study.previous.sets.restrict(model, charge.delay, charge.bucket, widths)
        if not len(model) and not attempted and len(recorded) >= cfg["minimum_inputs"]:
            attempted = True
            model = study.repair(tuple(dict.fromkeys(visible)), widths)
    return costs_forecast_oracle, tested


def first_fork(receiver, index, initial, adapted):
    """Recover the held evaluator's first differing task decision and its paired cost."""
    arms = ("fifo", "reorder")
    original = receiver.run(index, arms[initial])["tasks"]
    changed = receiver.run(index, arms[adapted])["tasks"]
    for left, right in zip(original, changed, strict=True):
        if (left["index"], left["policy"]) != (right["index"], right["policy"]):
            return dict(shared_completed=left["time"] - 1, initial_task=left["index"], adapted_task=right["index"],
                        initial_cost=left["result"]["objective"], adapted_cost=right["result"]["objective"])
        if left["result"] != right["result"]:
            raise ValueError("Equal deterministic task decisions diverged before the first action fork")
    return None


def switches(receiver, market, rows, tariff, cfg):
    """Hold the realized prefix fixed while auditing paid changes of dispatch."""
    sets = study.previous.sets
    model = study.original_bank()
    scope = np.tile(cfg["waivers"], len(model))
    model = np.repeat(model, len(cfg["waivers"]), axis=0)
    kept = np.ones(len(model), dtype=bool)
    exact = np.array([study.previous.language.semantic_vector(tariff)])
    width = cfg["width"]
    visible, recorded, result = [], set(), []
    repaired = False
    for _, today in groupby(enumerate(zip(market, rows, strict=True)), key=lambda p: p[1][0].day):
        staged = []
        for i, (case, logged) in today:
            if logged["repaired"] != repaired:
                raise ValueError("Scope audit diverged from the recorded repair timing")
            pre, after = logged["pre_action"], logged["selected"]
            acquired = logged["observed"]
            if acquired:
                query = study.micro.Query(acquired["source"], tuple(acquired["delay"]), tuple(acquired.get("order", ())))
                kept &= study.micro.replies(query, model, scope) == acquired["bill"]
                if not kept.any() or logged["rollback"] or logged["released_rollback"]:
                    raise ValueError("Scope audit expects representable tariff and scope")
            if pre != after:
                observed_tables = model[kept]
                nominal = sets.action_costs(case.public, observed_tables)
                if study.micro.choose(nominal)[0] != after:
                    raise ValueError("Scope audit diverged from the committed action")
                endpoints = np.concatenate([sets.action_costs(replace(case.public, q=q), observed_tables)
                                            for q in (0, 1)], axis=1)
                nominal_oracle = int(np.argmin(sets.action_costs(case.public, exact)[:, 0]))
                robust_action, _ = study.micro.choose(endpoints)
                realized = [b + tariff.fee(d) for b, d in zip(case.base, case.delays, strict=True)]
                gain = float(realized[pre] - realized[after])
                result.append(dict(day=case.day, authority=case.authority, acquisition=query.source,
                                   gain=gain, same_as_known_tariff=nominal_oracle == after,
                                   change_under_both_endpoint_models=robust_action == after,
                                   dominates_in_all_endpoint_worlds=bool(np.all(endpoints[after] <= endpoints[pre] + 1e-9)),
                                   paid=acquired["charge"], first_fork=first_fork(receiver, i, pre, after)))
            delay = case.delays[after]
            staged.append(study.previous.audit.Invoice(delay, tariff.fee(delay) // width))
        for charge in staged:
            recorded.add(charge.delay)
            visible.append(charge)
            kept &= model[:, sets.INDEX[charge.delay]] // width == charge.bucket
        if not np.any(kept) and not repaired and len(recorded) >= cfg["minimum_inputs"]:
            expanded = study.repair(tuple(dict.fromkeys(visible)), width)
            if len(expanded):
                model = np.repeat(expanded, len(cfg["waivers"]), axis=0)
                scope = np.tile(cfg["waivers"], len(expanded))
                kept = np.ones(len(model), dtype=bool)
                repaired = True
    return result


def run():
    for path, digest in study.files.load(study.SEAL).items():
        if study.files.sha((study.ROOT / path).read_bytes()) != digest:
            raise ValueError(f"Replay input changed: {path}")
    cfg = study.files.load(study.PROTOCOL)
    traces = study.files.load(study.TRACE)
    manifest = study.files.load(study.MANIFEST)
    oracle, bounds, switches_by_panel = {}, {}, {}
    for name, term, receiver, market, _, _, frames in study.panel_data(cfg, manifest):
        for style in cfg["tariffs"]:
            key = f"{name}/{term}/{style}/waiver0/setup{cfg['trial_setups'][0]}"
            oracle[key], tested = first(market, frames, traces[key]["coarse"], study.previous.TRUTH[style], cfg)
            if tested is not None:
                bounds[key] = tested
        for style, waiver, setup in product(("mixed", "product"), cfg["waivers"], cfg["trial_setups"]):
            key = f"{name}/{term}/{style}/waiver{waiver}/setup{setup}"
            switches_by_panel[key] = switches(receiver, market, traces[key]["scoped"], study.previous.TRUTH[style], cfg)
    return dict(bound=bounds, exact_tariff_forecast=oracle, switches=switches_by_panel,
                source=study.files.sha(study.SEAL.read_bytes()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    score = run()
    if args.record:
        if OUT.exists():
            initial = study.files.load(OUT)
            if any(initial[k] != score[k] for k in ("bound", "exact_tariff_forecast")):
                raise ValueError("The preexisting identifiability or forecast results changed")
        study.files.save(OUT, score)
    elif score != study.files.load(OUT):
        raise ValueError("Observed and pilot identifiability bounds did not reproduce")
    print(f"Verified {len(score['bound'])} ambiguous first decisions")
