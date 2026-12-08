"""Test horizon and belief calibration on the matched financial cost shift."""

import argparse
from collections import Counter
import json

import vintage_queue_interactive_acquisition as control
import vintage_queue_interactive_experiment as env

REPORT = env.SUMMARY.with_name(f"{env.NAME}_acquisition.json")
METHODS = {"two_uniform": (False, 2), "one_calibrated": (True, 1), "two_calibrated": (True, 2)}


def measure():
    if env.hashes() != env.files.load(env.SEAL):
        raise ValueError("Reference interactive benchmark changed")
    cases = env.files.load(env.TRACE)
    contracts = env.files.load(env.PROTOCOL)["conditions"]
    totals, rows = {}, {}
    for fixture in env.fixtures():
        exposed = {}
        for condition in ("price", "joint"):
            for tariff in fixture.fees:
                key = f"{fixture.index}/{condition}/{tariff}"
                rows[key] = {}
                previous = cases[key]["adaptive"]["metrics"]
                for method, (calibrated, horizon) in METHODS.items():
                    session = fixture.session(contracts[condition], tariff, (key, method))
                    env.play(session, lambda obs: control.choose(session, obs, calibrated=calibrated, horizon=horizon))
                    result = fixture.grade(session, tariff, exposed)
                    d = result["net"] - previous["net"]
                    totals.setdefault(condition, {}).setdefault(method, Counter()).update(
                        rows=1, wins=d > 0, losses=d < 0, delta=d, **result)
                    rows[key][method] = dict(net=result["net"], paid=result["paid"], claim=result["claim"])
    return dict(conditions=totals, cases=rows, source=env.files.sha(env.SEAL.read_bytes()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    report = measure()
    if args.record:
        env.record(REPORT, report)
    elif report != env.files.load(REPORT):
        raise ValueError("Acquisition ablation failed to reproduce")
    print(json.dumps(report["conditions"], indent=2))
