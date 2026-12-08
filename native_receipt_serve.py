"""Expose the replay of real QuantStats transitions as a JSONL evidence-planning task."""

import argparse
from collections import Counter
import json
from secrets import token_hex
import sys

import native_receipt_billing as meter
import native_receipt_quantstats as experiment


class Session:
    def __init__(self, stream, schedule, mode, billing, limit=None):
        dev, holdout = experiment.datasets()
        if stream not in holdout or schedule not in experiment.SCHEDULES or mode not in experiment.MODES:
            raise ValueError("Choose a registered stream, release schedule, and receipt mode")
        if billing is not None and (type(billing) is not int or billing < 1):
            raise ValueError("The bill width must be a positive integer")
        self.namespace = "quantstats-live-replay/" + token_hex(10)
        self.mode = mode
        self.billing = billing
        full = holdout[stream]
        self.cases = full if limit is None else full[:limit]
        if limit is not None and not 1 <= limit <= len(full):
            raise ValueError("Choose a positive horizon within the stream")
        self.route = [experiment.SCHEDULES[schedule][min(2, 3*i // len(full))][1] for i in range(len(self.cases))]
        self.effort = {name: check.effort for name, check in experiment.checks(dev[0][1]).items()}
        self.atlas = experiment.captured(dev + self.cases)
        self.prior = {name: [self.atlas[experiment.DEV_VERSION][label][name]["ok"] for label, _ in dev]
                      for name in experiment.FAMILIES}
        self.index = 0
        self.score = Counter(batches=0, native_calls=0, oracle_calls=0, accepted=0, wire_bytes=0)

    @property
    def done(self):
        return self.index >= len(self.cases)

    def observation(self):
        if self.done:
            return dict(done=True, score=dict(self.score))
        label, levels = self.cases[self.index]
        required = experiment.BUNDLES[self.index % len(experiment.BUNDLES)]
        return dict(done=False, view=self.index, source=experiment.scoped_object(label, levels), required=required,
                    effort=self.effort, mode=self.mode, billed_in_blocks=self.billing, calibration=self.prior)

    def step(self, request):
        if self.done or not isinstance(request, dict) or set(request) != {"order"} or not isinstance(request["order"], list):
            raise ValueError("Supply one check order as a JSON list while the task is running")
        order = tuple(request["order"])
        if any(not isinstance(check, str) for check in order):
            raise ValueError("A check identifier must be a string")
        obs = self.observation()
        required = obs["required"]
        label, _ = self.cases[self.index]
        facts = self.atlas[self.route[self.index]][label]
        source = obs["source"]
        ticket, calls = experiment.issued(self.namespace, self.index, source, required, order, self.mode, facts.__getitem__)
        worked, facts_visible = experiment.consumed(ticket, self.namespace, self.index, source, required, order, self.mode)
        failures = [self.effort[f] for f in required if not facts[f]["ok"]]
        oracle = min(failures) if failures else sum(self.effort[f] for f in required)
        self.score.update(batches=1, native_calls=calls, accepted=worked, oracle_calls=oracle,
                          wire_bytes=len(experiment.r.encoding(ticket)))
        self.index += 1
        result = dict(receipt=ticket, approved=worked, disclosed=facts_visible)
        if self.billing is not None:
            payment = meter.signed_meter(ticket, calls, self.billing, self.effort)
            result.update(bill=payment[0][-1], meter_receipt=payment)
            if self.mode == "verdict":
                _, result["meter_implies"] = meter.verified_meter(ticket, payment, order, self.effort, worked, self.billing)
        result["observation"] = self.observation()
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stream", default="DEXJPUS")
    parser.add_argument("--schedule", choices=tuple(experiment.SCHEDULES), default="upgrade")
    parser.add_argument("--mode", choices=experiment.MODES, default="witness")
    parser.add_argument("--billing", type=int)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    session = Session(args.stream, args.schedule, args.mode, args.billing, args.limit)
    print(json.dumps(session.observation()), flush=True)
    for line in sys.stdin:
        try:
            result = session.step(json.loads(line))
        except (TypeError, ValueError) as error:
            result = dict(error=str(error), observation=session.observation())
        print(json.dumps(result), flush=True)
        if session.done:
            break


if __name__ == "__main__":
    main()
