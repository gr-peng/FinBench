"""Deploy compiled Flash predicates in the SQLite worker on unseen filing bundles."""

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

from financial_threshold_guard_experiment import PROFILES, replay, states
from financial_threshold_guard_model import OUT as MODEL
from financial_threshold_guard_model import model_trial, panel, proposal
from sqlite_financial_contract_transfer import billing

OUT = MODEL.with_name("financial_threshold_guard_model_native.json")


def run():
    native = {}
    # Distinct issuer groups and both held-out quote widths, never used in synthesis.
    audited = panel()
    by_width = {width: [item for item in audited if len(item.quote.required) == width] for width in (6, 8)}
    inputs = [item for group in by_width.values() for item in group[::8]]
    compiled = billing.load(MODEL)
    with (TemporaryDirectory(prefix="model-threshold-native-") as tmp, ThreadPoolExecutor(max_workers=4) as worker,
          ThreadPoolExecutor(max_workers=4) as runner):
        futures = {}
        for mode, row in compiled.items():
            descriptor = row["compiled"]
            program = descriptor["program"]
            predicate = partial(proposal, program, exclusive=descriptor["exclusive"])
            for i, item in enumerate(inputs):
                for profile in PROFILES:
                    for schedule, (before, after) in states(item).items():
                        path = Path(tmp) / f"{mode}-{i}-{profile}-{schedule}.db"
                        task = runner.submit(replay, path, worker, item, profile, program["order"],
                                             before, after, predicate=predicate)
                        futures[task] = (mode, item, profile, before, after)
        for task, (mode, item, profile, before, after) in futures.items():
            seen = task.result()
            policy = compiled[mode]["compiled"]["program"]
            expected = model_trial(policy, item, profile, before, after, verified=True)
            if {key: seen[key] for key in expected} != expected:
                raise ValueError("The validated model program diverged in the durable worker")
            counter = native.setdefault(mode, Counter())
            counter.update(jobs=1, **expected)
    return json.loads(json.dumps({
        "quotes": [{"id": item.quote.name, "width": len(item.quote.required)} for item in inputs],
        "modes": native,
    }))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    report = run()
    if args.record:
        billing.save(OUT, report)
    elif billing.load(OUT) != report:
        raise ValueError("The model-native deployment replay changed")
    print(json.dumps(report))
