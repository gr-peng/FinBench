"""Replay receipt-policy learning with a known informative, shifted or irrelevant report."""

import argparse
from collections import Counter
from random import Random

import vintage_queue_receipt_policy_experiment as study

OUT = study.SUMMARY.with_name("vintage_queue_receipt_policy_control.json")
REPETITIONS = 24
HORIZON = 240


class KnownReport:
    def __init__(self, seed, scenario):
        rng = Random(seed)
        self.direct = tuple(rng.randrange(2) for _ in range(HORIZON))
        self.side = tuple(rng.randrange(2) for _ in range(HORIZON))
        independent = tuple(rng.randrange(2) for _ in range(HORIZON))
        self.gaps = []
        for i, z in enumerate(self.direct):
            sign = independent[i] if scenario == "irrelevant" else 1 - z
            if scenario == "reversal" and i >= HORIZON // 2:
                sign = z
            self.gaps.append(8 if sign else -8)

    def hypothetical(self, _):
        match, stale = study.gate.evidence.MATCH, study.gate.evidence.STALE
        return 0, (
            (None, ((match, 0.5, 0), (stale, 0.5, 0)), 1),
            ((0, 0), ((match, 0.5, -3), (stale, 0.5, 3)), 1),
        )

    def buy(self, i, site):
        bit = self.side[i] if site is None else self.direct[i]
        return (study.gate.evidence.MATCH, study.gate.evidence.STALE)[bit]

    def run(self, i, mode):
        visible = mode == "reorder" or self.direct[i] == 1
        observed = [{"i": 0, "observed": self.buy(i, (0, 0))}] if visible else []
        task = dict(index=0, slot={"exports": True}, result={"history": observed})
        return dict(authority=f"control/{i}", objective=25 - int(mode == "reorder") * self.gaps[i], tasks=[task])

    def audit(self, i, mode, budget, method):
        gap = self.gaps[i]
        slack = 2 if i % 3 else 0
        return {"bounds": (gap - slack, gap + slack)}


def experiment():
    cfg = study.files.load(study.PROTOCOL) | {"shadows": False}
    gate_cfg = study.prior.configs()[3]
    rules = {k: v for k, v in study.controls().items() if not v.free_before}
    result = {}
    for scenario in ("informative", "reversal", "irrelevant"):
        table = {name: Counter() for name in rules}
        for rep in range(REPETITIONS):
            fixed = KnownReport(697175 + rep, scenario)
            tuning = cfg | {"seed": cfg["seed"] + rep}
            baseline = None
            for name, rule in rules.items():
                judged = study.prequential(fixed, tuning, gate_cfg, rule, range(HORIZON))
                totals = study.summarize(judged)
                if name == "no_read":
                    baseline = totals["cost"]
                counts = table[name]
                counts.update(totals)
                if baseline is not None:
                    counts["episodes_cheaper_than_no_read"] += totals["cost"] < baseline
                for period, rows in (("last_60", judged[-60:]), ("pre_reversal_60", judged[60:120])):
                    counts.update({f"{period}_{k}": v for k, v in study.summarize(rows).items()})
        baseline_cost = table["no_read"]["cost"]
        result[scenario] = {
            name: dict(totals, average_savings_vs_no_read=(baseline_cost - totals["cost"]) / REPETITIONS)
            for name, totals in table.items()
        }
    return dict(repetitions=REPETITIONS, horizon=HORIZON, scenarios=result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    result = experiment()
    if args.record:
        study.record(OUT, result)
    elif result != study.files.load(OUT):
        raise ValueError("Known-report calibration comparison did not reproduce")
    print(f"Verified {len(result['scenarios']) * REPETITIONS} known-report scenarios")
