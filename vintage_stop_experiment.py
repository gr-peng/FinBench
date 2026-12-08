"""Replay induced stopping rules on unseen vintage gaps and later British GDP periods."""

import argparse
from collections import Counter
from functools import lru_cache

from openpyxl import load_workbook
from openpyxl.utils import get_column_letter

import vintage_probe as bench
import vintage_probe_data as data
import vintage_probe_experiment as evaluation
import vintage_probe_uk as uk
import vintage_probe_writer as writers
import vintage_stop_induction as induction

PROTOCOL = writers.PROTOCOL.with_name("vintage_probe_induction.json")
OUT = writers.OUT / "vintage_stop_induction.json"
SEAL = writers.OUT / "vintage_stop_sha256.json"
LONG_GAPS = (3, 5, 6, 7, 9, 10, 12)


def latest_uk():
    meta = writers.files.load(uk.MANIFEST)
    path = data.vint.RAW / meta["file"]
    if data.vint.codec.itch.digest(path) != meta["sha256"]:
        raise ValueError("UK snapshot differs")
    w = load_workbook(path, data_only=True, read_only=True)
    result = data.Panel()
    try:
        sheet = w[meta["sheets"][-1]]
        rows = iter(sheet.values)
        for _ in range(3):
            next(rows)
        _, *headers = next(rows)
        months = [uk.release_month(h) for h in headers]
        if any(b <= a for a, b in zip(months, months[1:])):
            raise ValueError("Outside registered chronological order")
        for row, (period, *raw_values) in enumerate(rows, 5):
            if period not in {f"Q{q} {y}" for q in range(1, 5) for y in (2024, 2025)}:
                continue
            values = list(map(data.vint.value, raw_values))
            start = next((j for j, v in enumerate(values) if v is not None), None)
            if not start:
                continue
            stop = next((i for i in range(start, len(values)) if values[i] is None), len(values))
            stop = min(stop, start + 13)
            for i in range(start, stop):
                for g in LONG_GAPS:
                    if i + g >= stop:
                        continue
                    xs = values[i:i + g + 1]
                    world = sum(1 << j for j, x in enumerate(xs[:-1]) if x != xs[-1])
                    result.periods[period][g, world] += 1
                    if world and not world & 1 and str(g) not in result.witnesses:
                        result.witnesses[str(g)] = dict(
                            period=period, levels=[str(x) for x in xs],
                            locations=[f"{sheet.title}!{get_column_letter(i + j + 2)}{row}"
                                       for j in range(g + 1)])
    finally:
        w.close()
    return result


def compiled(rules):
    def stop(alert):
        return "CASE " + " ".join(rule.sql() for rule in rules[alert]) + " ELSE NULL END"

    return {"action": ("COALESCE(CASE WHEN :kind=0 THEN " + stop(False) + " ELSE " + stop(True)
                       + " END,CASE WHEN :kind=0 AND :hi>0 THEN :hi WHEN :kind=1 AND :lo>0 THEN :lo ELSE 200 END)")}


def synthesize():
    policies = {}
    fit_counts = {}
    for tag, gaps, one in (("gap_two", (1, 2), False),
                           ("all_completions", (1, 2, 3), False),
                           ("single_completion", (1, 2, 3), True)):
        policies[tag] = {}
        fit_counts[tag] = {}
        for alert in (False, True):
            rows = induction.rows(gaps, alert, one)
            rules, missed = induction.fit(rows, alert)
            policies[tag][alert] = rules
            fit_counts[tag][str(int(alert))] = dict(examples=len(rows), uncovered=missed)
    history = {}
    for alert in (False, True):
        repaired, random_rules, log = induction.repair(alert)
        policies.setdefault("counterexample_repair", {})[alert] = repaired
        policies.setdefault("random_repair", {})[alert] = random_rules
        history[str(int(alert))] = log
    return policies, fit_counts, history


def warehouse_metrics(panel, policy, rules=None):
    @lru_cache(maxsize=None)
    def play(g, world, q, fee):
        trace = []
        counts = bench.run(policy, g, world, q, fee, trace=trace)
        if rules:
            missed = 0
            for step in trace:
                s = bench.state(g, q, step["known"], step["different"], fee)
                asked = induction.answer(rules[bool(q)], s) is None
                if policy(s) != induction.action(rules, s):
                    raise ValueError("Compiled rule disagrees with learned policy")
                missed += asked and bench.certificate(s) is not None
            counts["missed_stop_at_steps"] = missed
        return counts

    out = {}
    for (g, world), n in panel.patterns().items():
        for q in bench.cutoffs(g):
            caller = "alert" if q else "exact"
            for fee in evaluation.FEES:
                evaluation.counts(out.setdefault(f"{fee}/{caller}", Counter()), play(g, world, q, fee), n)
    return out


def evaluate():
    policies, fit_counts, history = synthesize()
    panel = latest_uk()
    controls = {"analytic": lambda s: bench.exact_or_probe(s, ascending=True),
                "buy_full": lambda s: bench.FULL}
    scores = {name: warehouse_metrics(panel, policy) for name, policy in controls.items()}
    compiled_programs = {}
    for label, rules in policies.items():
        submission = compiled(rules)
        policy = bench.SqlPolicy(submission)
        try:
            if policy.error:
                raise ValueError(policy.error)
            scores[label] = warehouse_metrics(panel, policy, rules)
        finally:
            policy.close()
        compiled_programs[label] = submission
    states = {}
    for label, rules in policies.items():
        states[label] = {"gaps_5_to_8": induction.held_state_metrics(rules, (5, 6, 7, 8))}
        if label in ("all_completions", "single_completion", "gap_two"):
            states[label]["gaps_4_to_8"] = induction.held_state_metrics(rules, (4, 5, 6, 7, 8))
    writers.files.save(OUT, dict(
        coverage=panel.coverage(), periods={k: sum(v.values()) for k, v in panel.periods.items()},
        by_gap={str(g): sum(n for (k, _), n in panel.patterns().items() if k == g) for g in LONG_GAPS},
        published_archive=scores, held_partial_states=states, programs=compiled_programs,
        examples_at_fit=fit_counts, repair_trace=history))
    return scores


def signatures():
    paths = [OUT, PROTOCOL, uk.SEAL, writers.ROOT / "vintage_stop_induction.py",
             writers.ROOT / "vintage_stop_experiment.py"]
    return {str(p.relative_to(writers.ROOT)): data.vint.codec.itch.digest(p) for p in paths}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--record", action="store_true")
    args = p.parse_args()
    scores = evaluate()
    sig = signatures()
    if args.record:
        if SEAL.exists():
            raise ValueError("Induction reference already exists")
        writers.files.save(SEAL, sig)
    elif SEAL.exists() and sig != writers.files.load(SEAL):
        raise ValueError("Induction replay differs")
    print(f"Verified {len(scores)} stopping policies and {len(sig)} fingerprints")
