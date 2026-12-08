"""Compare operational exploration policies through release-ordered benchmark execution."""

import argparse
from collections import Counter
from contextlib import contextmanager
from itertools import groupby
import json

import numpy as np

import vintage_queue_active_invoice_experiment as ancestor
import vintage_queue_execution_learning as learning

bench, control, prior = ancestor.bench, ancestor.control, ancestor.prior
NAME = "vintage_queue_execution_learning"
PROTOCOL = bench.PROTOCOL.with_name(f"{NAME}_protocol.json")
SUMMARY = bench.SUMMARY.with_name(f"{NAME}_summary.json")
TRACE = bench.TRACE.with_name(f"{NAME}_traces.json.gz")
SEAL = bench.SEAL.with_name(f"{NAME}_sha256.json")


def catalogue():
    cfg = bench.files.load(bench.parent.PROTOCOL)
    data = bench.parent.parent.parent.parent.old.prior
    chain = data.prior
    archives = bench.files.load(data.MANIFEST)
    tariffs = chain.methods.tariffs_for(cfg)
    plans = []
    for name, layout, receiver, market, slots, groups, _ in chain.methods.prior.prior.panel_data(cfg, archives):
        for local, case in enumerate(market):
            if chain.methods.prior.forecast(case, tuple(tariffs.values()))[0]:
                scope = (name, layout, case.day, case.authority)
                plans.append((len(plans), scope, receiver, local, slots[local], groups))
    plans.sort(key=lambda p: (control.period(p[1][2]), p[1][3], p[0]))
    return cfg, chain, tariffs, plans


@contextmanager
def open_fixture(plan, cfg, chain, tariffs):
    index, scope, receiver, local, slots, groups = plan
    pair = chain.new_pair(receiver, slots, groups)
    batch = receiver.batches[local]
    exact = chain.methods.prior.make_reader(batch)
    provider = bench.parent.parent
    compiler = provider.anchor.Compiler(pair, cfg["receipt_ticks"], cfg["verification_ticks"],
                                        {"parity": cfg["relation_ticks"]}, ("parity",))
    planner = bench.parent.run.joint.Planner(pair, cfg["shadow_ticks"] / cfg["clock"], cfg["binding_price"],
                                            cfg["budget"], "menu", 1, cfg["seed"] + local)
    phase = int(bench.files.sha(repr(scope).encode())[-1], 16)
    tools = provider.tools_for(batch, scope, provider.placement(slots, "striped4", phase))
    gains = bench.parent.parent.parent.parent.old.run_costs(pair, exact, tuple(tariffs.values()))
    try:
        yield bench.Fixture(index, scope, planner, compiler, exact, tools,
                            tariffs, dict(zip(tariffs, gains, strict=True)), cfg)
    finally:
        compiler.close()
        pair.close()


def training(cfg, plans, original, chain, tariffs):
    specs = [(width, rule) for width in cfg["billing_widths"] for rule in cfg["training_controllers"]]
    fit = {key: np.zeros(8) for key in specs}
    examples = {key: [] for key in specs}
    history = {key: {} for key in specs}
    books = {key: learning.Budget(cfg["worst_case_exploration_budget_ticks"],
                                  cfg["worst_case_per_action_ticks"]) for key in specs}
    totals, traces = {key: Counter() for key in specs}, {}
    earlier = bench.files.load(bench.PROTOCOL)["conditions"]["train"]
    for _, date_plans in groupby(plans, key=lambda p: control.period(p[1][2])):
        pending = {key: {} for key in specs}
        before = {key: len(records) for key, records in examples.items()}
        for plan in date_plans:
            with open_fixture(plan, original, chain, tariffs) as fixture:
                exposed = {}
                for j, tariff in enumerate(tariffs):
                    ready = dict(earlier, fee=cfg["current_quotes"][j])
                    output = traces.setdefault(f"{fixture.index}/{tariff}", {})
                    for key in specs:
                        width, rule = key
                        session = fixture.session(ready, tariff, (fixture.index, tariff, key))
                        group = prior.cal.workflow(fixture.scope[2], fixture.scope[3])
                        observed, actions, designs = learning.rollout(
                            session, fit[key], group, width, cfg["future_quotes"], rule, books[key],
                            list(history[key].values())[-12:])
                        row = fixture.grade(session, tariff, exposed)
                        totals[key].update(rows=1, **row, feedback=len(actions),
                                           switches=sum(a["greedy"] != a["action"] for a in actions),
                                           hard_loss=sum(a["cap"] for a in actions),
                                           immediate_extra=sum(a["extra"] for a in actions),
                                           newly_resolved=sum(a["resolved"] for a in actions))
                        output[f"{width}/{rule}"] = dict(outcome=row, feedback=actions)
                        examples[key].extend(observed)
                        for cells, fee in designs:
                            pending[key][(cells, fee)] = (cells, fee)
        for key in specs:
            history[key].update(pending[key])
            if len(examples[key]) > before[key]:
                fit[key] = prior.method.fit(examples[key])
    return fit, totals, traces


def deployment(fit, cfg, plans, original, chain, tariffs):
    totals, traces, contrasts = {}, {}, {}
    contracts = bench.files.load(control.CFG)["contracts"]
    for plan in plans:
        with open_fixture(plan, original, chain, tariffs) as fixture:
            exposed = {}
            for regime in cfg["deployment_contracts"]:
                for tariff in tariffs:
                    key = f"{fixture.index}/{regime}/{tariff}"
                    output = traces.setdefault(key, {})
                    results = totals.setdefault(regime, {})
                    laws = {f"{width}/{rule}": law for (width, rule), law in fit.items()}
                    laws["prior"] = np.zeros(8)
                    for name, theta in laws.items():
                        session = fixture.session(contracts[regime], tariff, (key, name))
                        bench.play(session, lambda obs: prior.method.choose(session, obs, theta, "likelihood"))
                        row = fixture.grade(session, tariff, exposed)
                        results.setdefault(name, Counter()).update(rows=1, **row)
                        output[name] = dict(net=row["net"], paid=row["paid"], claim=row["claim"])
                    board = contrasts.setdefault(regime, Counter())
                    for name, row in output.items():
                        if "/" in name:
                            width = name.split("/")[0]
                            difference = row["net"] - output[f"{width}/greedy"]["net"]
                            board[f"{name}/different"] += int(bool(difference))
                            board[f"{name}/delta"] += difference
    return totals, traces, contrasts


def replay(cfg):
    original, chain, tariffs, plans = catalogue()
    boundary = tuple(bench.files.load(ancestor.REPORT)["boundary"])
    before, after = ([plan for plan in plans if (control.period(plan[1][2]) < boundary) == flag]
                     for flag in (True, False))
    fit, logging, train_trace = training(cfg, before, original, chain, tariffs)
    evaluation, test_trace, comparisons = deployment(fit, cfg, after, original, chain, tariffs)
    total = {f"{width}/{rule}": row for (width, rule), row in logging.items()}
    return dict(boundary=boundary, training=total, deployment=evaluation, contrasts=comparisons,
                fits={f"{width}/{rule}": values.tolist() for (width, rule), values in fit.items()}), dict(
                    training=train_trace, deployment=test_trace)


def hashes():
    sources = (PROTOCOL, ancestor.SEAL, bench.ROOT / f"{NAME}.py", bench.ROOT / f"{NAME}_experiment.py",
               SUMMARY, TRACE)
    return {str(path.relative_to(bench.ROOT)): bench.files.sha(path.read_bytes()) for path in sources}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    if ancestor.hashes() != bench.files.load(ancestor.SEAL):
        raise ValueError("Earlier factual training environment changed")
    if not args.record and hashes() != bench.files.load(SEAL):
        raise ValueError("Operational exploration registration changed")
    result, traces = json.loads(json.dumps(replay(bench.files.load(PROTOCOL))))
    if args.record:
        bench.record(SUMMARY, result)
        bench.record(TRACE, traces)
        bench.record(SEAL, hashes())
    elif (result, traces) != (bench.files.load(SUMMARY), bench.files.load(TRACE)):
        raise ValueError("Online execution feedback did not reproduce")
    print(f"Verified {sum(group['prior']['rows'] for group in result['deployment'].values())} held-out conditions")
