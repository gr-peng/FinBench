"""Challenge each portable authority requirement through an actual SQLite trace."""

import argparse
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import financial_contract_model_transfer as learned
import sqlite_financial_contract_transfer as sqlite


OUT = sqlite.OUT.with_name("sqlite_contract_minimal_guards.json")
CHALLENGE = {
    "session_match": "reconnect_after_revision",
    "peer_counter_match": "peer_revision",
    "owner_counter_match": "local_revision",
    "coverage_attested": "uncovered_local",
    "commit_bound": "after_prepare",
}
ADDITIONAL = ("after_uncovered_prepare",)


def record(path, case, offer, event):
    broker = sqlite.Provider(path, case, offer)
    try:
        delayed = event in ("after_prepare", "after_uncovered_prepare")
        if not delayed:
            broker.mutate(event)
        broker.atomic()
        observed_coverage = broker.covered
        prepared, proof = broker.stamp(), broker.scope()
        if delayed:
            broker.release()
            broker.mutate(event)
            broker.atomic()
        final = broker.scope()
        accurate = sqlite.decide(offer, broker.current())
        broker.release()
        return dict(session_match=prepared.connection == broker.initial.connection,
                    peer_counter_match=prepared.peer == broker.initial.peer,
                    owner_counter_match=prepared.local == broker.initial.local,
                    coverage_attested=observed_coverage, commit_bound=proof == final), accurate
    finally:
        broker.close()


def measure():
    cases, _ = sqlite.panel()
    config, _, sources, _ = sqlite.billing.inputs()
    data = [x for group in sources.values() for x in group if x[1]["saving"] > 0]
    quotes = sqlite.billing.offers(data, [sqlite.ROWS], config["invoice_ticks_per_unit"])
    candidates = {f: tuple(k for k in learned.FIELDS if k != f) for f in learned.FIELDS}
    candidates["complete_contract"] = learned.FIELDS
    observed_rules = {mode: learned.parse(sqlite.billing.load(path)) for mode, path in learned.RAW.items()}
    candidates |= {f"model/{name}": action for name, action in observed_rules.items()}
    results = {label: Counter(tasks=0, wrong_reuse=0, reads=0) for label in candidates}
    examples = {}
    independence = Counter()
    with TemporaryDirectory(prefix="sqlite-coverage-challenge-") as scratch:
        path = Path(scratch)
        for number, case in enumerate(cases):
            for label, event in ((*CHALLENGE.items(), *(("combined", a) for a in ADDITIONAL))):
                offer = replace(quotes[number % len(quotes)], name=f"coverage/{number}/{event}")
                values, expected = record(path / f"{number}-{event}.sqlite", case, offer, event)
                if label in CHALLENGE:
                    failures = tuple(key for key, value in values.items() if not value)
                    if failures != (label,) or expected != "skip":
                        raise AssertionError("The native run did not isolate the missing guard")
                    independence[label] += 1
                    examples.setdefault(label, dict(case=case.issuer, period=case.period, operation=event,
                                                    values=values, native_settlement=expected))
                for policy, requirements in candidates.items():
                    safe_to_reuse = all(values[k] for k in requirements)
                    results[policy].update(tasks=1, wrong_reuse=safe_to_reuse and expected != "claim",
                                           reads=0 if safe_to_reuse else 2)
                if label in ("coverage_attested", "combined"):
                    native = sqlite.trial(path / f"{number}-{event}-full.db", case, offer, event, "contract_authority")
                    if native["wrong"] or native["deferred"]:
                        raise ValueError("Declared loss of clock coverage needs a fresh atomic witness")
    return json.loads(sqlite.billing.engine.r.encoding(dict(conditions=independence, scores=results,
                      proof_pairs=examples, model_proposals=observed_rules,
                      premise="A challenged guard is necessary for unconditional zero-read reuse under the registered projection.")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    result = measure()
    if args.record:
        sqlite.billing.save(OUT, result)
    elif result != sqlite.billing.load(OUT):
        raise ValueError("The SQLite scope ablation no longer reproduces")
    print(json.dumps({"conditions": result["conditions"], "scores": result["scores"]}))
