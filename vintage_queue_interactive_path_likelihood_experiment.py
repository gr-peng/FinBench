"""Run the branch-likelihood and minimax alternatives with the same release splits."""

import argparse
from collections import Counter
import json

import vintage_queue_interactive_calibration_experiment as control
import vintage_queue_interactive_path_likelihood as method

bench, pair, cal = control.bench, control.pair, control.cal
BASE = bench.SUMMARY
PATHS = BASE.with_name("vintage_queue_interactive_invoice_paths.json.gz")
REPORT = BASE.with_name("vintage_queue_interactive_path_likelihood.json")


def prepare():
    source = bench.files.load(control.FEATURED)
    items = []
    config = bench.files.load(bench.PROTOCOL)["conditions"]
    for fixture in bench.fixtures():
        for condition in ("train", "price", "joint"):
            for tariff in fixture.fees:
                session = fixture.session(config[condition], tariff, (fixture.index, condition, tariff))
                while not session.done:
                    observation = session.observe()
                    default, task = cal.first_paid(session, observation)
                    if task is not None:
                        action = next(a for a in observation["actions"] if a["id"] == default)
                        before = cal.world_costs(session, task, session.state, session._mask)
                        for offer in (a for a in observation["actions"] if a["kind"] == "claim"):
                            paths = method.cells(session, task, offer, before)
                            if paths is None:
                                continue
                            paid = pair.run_paired(session, action, offer)
                            actual = (round(paid["paid_without"] * session.clock),
                                      round(paid["paid_with"] * session.clock) - offer["fee"])
                            if not any(tuple(x[8:10]) == actual for x in paths):
                                raise ValueError("Paired costs escaped legal world branches")
                            row = source[len(items)]
                            co = (row["index"], row["tariff"], row["contract"], row["revision"], row["fee"])
                            if co != (fixture.index, tariff, condition, observation["revision"], offer["fee"]):
                                raise ValueError("Mismatched path evidence in input")
                            items.append({**row, "cells": paths, "invoice": actual})
                    session.step(bench.env.scripted(observation, "adaptive"))
    if len(items) != len(source):
        raise ValueError("Path preparation omitted archived offers")
    return json.loads(json.dumps(items))


def measure():
    targets = bench.files.load(PATHS)
    for row in targets:
        predicted = method.estimate(row["cells"], [0.] * 8)
        if abs(predicted - row["feature"]["planned"]) > 1e-9:
            raise ValueError("Uniform paths fail to recover the reference estimator")
    config = bench.files.load(control.CFG)
    train = [row for row in targets if row["contract"] == config["training_contract"]]
    theta_by_release, scores, logged, cases = {}, {}, {}, {}

    def theta(group):
        if group not in theta_by_release:
            theta_by_release[group] = method.fit([r for r in train if r["group"] != group])
        return theta_by_release[group]

    for row in targets:
        predicted = method.estimate(row["cells"], theta(row["group"]))
        action = predicted > row["fee"] + cal.bp.joint.EPS
        values = logged.setdefault(row["contract"], Counter())
        values.update(rows=1, error=abs(predicted - row["gross"]), bought=action,
                      harmful=action and row["next_gain"] < 0, payoff=row["next_gain"] if action else 0.)
    for fixture in bench.fixtures():
        exposed = {}
        target = cal.workflow(fixture.scope[2], fixture.scope[3])
        law = theta(target)
        for contract, settings in config["contracts"].items():
            for tariff in fixture.fees:
                key = f"{fixture.index}/{contract}/{tariff}"
                cases[key] = {}
                for mode in ("likelihood", "minimax"):
                    session = fixture.session(settings, tariff, (key, mode))
                    bench.play(session, lambda obs: method.choose(session, obs, law, mode))
                    result = fixture.grade(session, tariff, exposed)
                    cases[key][mode] = {k: result[k] for k in ("net", "paid", "claim", "gross")}
                    scores.setdefault(contract, {}).setdefault(mode, Counter()).update(rows=1, **result)
        if (fixture.index + 1) % 50 == 0:
            print(f"Compared conditional path acquisition on {fixture.index + 1} financial jobs", flush=True)
    return dict(totals=scores, cases=cases, logged=logged,
                fits={key: vals.tolist() for key, vals in theta_by_release.items()},
                source={path.name: bench.files.sha(path.read_bytes()) for path in (control.SEAL, PATHS)})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    commands = ap.add_mutually_exclusive_group()
    commands.add_argument("--prepare", action="store_true")
    commands.add_argument("--record", action="store_true")
    args = ap.parse_args()
    if args.prepare:
        rows = prepare()
        bench.record(PATHS, rows)
        print(f"Verified the joint support of {len(rows)} paid claim and skip invoices")
    else:
        if control.hashes() != bench.files.load(control.SEAL):
            raise ValueError("Calibration inputs differ from the registered experiment")
        result = measure()
        if args.record:
            bench.record(REPORT, result)
        elif result != bench.files.load(REPORT):
            raise ValueError("Path likelihood evaluation did not reproduce")
        print(json.dumps(result["totals"], indent=2))
