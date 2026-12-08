"""Freeze cost triggers on development replay and verify transfer to new economic archives."""

import argparse
from collections import Counter, defaultdict
import csv
from decimal import Decimal
from fractions import Fraction
from itertools import islice, product
import sqlite3

from receipt_interface_repair import scalar
import vintage_budget_engine as engine
import vintage_budget_writer as authored
import vintage_paired_sources as corpus
import vintage_stream_data as workload
import vintage_stream_engine as stream
import vintage_stream_experiment as experiment

writers = authored.writers
MANIFEST = writers.PROTOCOL.with_name("vintage_budget_receivers.json")
FITTED = writers.OUT / "vintage_budget_frozen_selection.json"
OUT = writers.OUT / "vintage_budget_learning.json.gz"
SUMMARY = writers.OUT / "vintage_budget_summary.json"
SEAL = writers.OUT / "vintage_budget_sha256.json"


class SqlPreference:
    def __init__(self, output):
        self.db = sqlite3.connect(":memory:")
        self.error = None
        try:
            if not isinstance(output, dict) or set(output) != {"buy"}:
                raise ValueError("Expected one buy predicate")
            expr = "".join(scalar(output["buy"], {":" + k for k in authored.FIELDS}))
            self.query = "SELECT (" + expr + ")"
            self.db.execute("EXPLAIN " + self.query, dict.fromkeys(authored.FIELDS, 0))
        except (ValueError, sqlite3.Error) as exc:
            self.error = str(exc)

    def __call__(self, inputs):
        if self.error is None:
            try:
                return self.db.execute(self.query, inputs).fetchone()[0]
            except sqlite3.Error:
                pass
        return None

    def close(self):
        self.db.close()


def thresholds():
    yield "break_even", lambda _: 0
    yield "halfway", lambda _: 1
    for name, values in (("regions", (2, 3, 4, 6, 8)),
                         ("span", (8, 12, 16, 24, 32, 48, 64)),
                         ("points", (1, 2, 4, 8))):
        for x in values:
            yield f"{name}/{x}", lambda f, name=name, x=x: int(f[name] >= x)


def family_rows(releases):
    for key, old, current, candidates in releases:
        for family, seed in product(workload.FAMILIES, workload.SEEDS):
            requests, audit = workload.schedule(candidates, family, seed)
            if not requests:
                raise ValueError("Missing benchmark workload")
            earlier = workload.earlier_reads(old, audit)
            source = stream.Source(old, current)
            yield key, family, seed, source, earlier, requests


def traces(rows):
    for key, family, seed, source, earlier, requests in rows:
        for price, fees in experiment.MENUS.items():
            simulator = engine.TraceStream(source, earlier, fees)
            prefix = engine.scan(simulator, requests)
            yield f"{key}/{family}/{seed}/{price}", source, earlier, requests, fees, prefix, simulator.opportunities


def fit_proposals(models):
    weights = defaultdict(Fraction)
    options = {**dict(thresholds()), **{"model/" + k: v for k, v in models.items()}}
    for _, _, _, _, fees, prefix, opportunities in traces(family_rows(islice(workload.editions(), 2))):
        for key, pred in options.items():
            outcome, _, _ = engine.counterfactual(opportunities, prefix, pred, guarded=True)
            for n, rent in prefix.items():
                best = min(rent, fees.snapshot)
                if best:
                    weights[key] += Fraction(outcome[n] - best, best)
    picked = min(dict(thresholds()), key=lambda k: (weights[k], k))
    eligible = [k for k, p in models.items() if p.error is None]
    selected_model = min(eligible, key=lambda k: (weights["model/" + k], k)) if eligible else None
    record = dict(fitted_threshold=picked, promoted_model=selected_model,
                  training_prefix_regret={k: str(v) for k, v in weights.items()},
                  protocol_sha256=writers.files.sha(authored.PROTOCOL.read_bytes()))
    if FITTED.exists() and writers.files.load(FITTED) != record:
        raise ValueError("Counterfactual fit differs from its frozen result")
    writers.files.save(FITTED, record)
    return record


def available_series(item, series):
    path = corpus.verify(item)
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f))
    if (rows[1] != ["CDID", series] or rows[2] != ["Source dataset ID", "QNA"]
            or rows[5] != ["Release date", item["label"]]):
        raise ValueError("Fixed receiver source is not the specified release and series")
    quarterly = {}
    for i, (period, value) in enumerate(rows, 1):
        key = corpus.quarter(period)
        if key is None or key < 1997 * 4 or not value:
            continue
        raw = Decimal(value)
        if key in quarterly or not raw.is_finite():
            raise ValueError("Duplicate or invalid receiver quarter")
        quarterly[key] = corpus.Observation(raw, f"{path.name}:{i}")
    keys = tuple(sorted(quarterly))
    if not keys or any(b != a + 1 for a, b in zip(keys, keys[1:])):
        raise ValueError("Missing quarterly history in fixed receiver")
    return corpus.Archive(item["date"], keys, {series: quarterly}, False)


def receivers():
    yield from islice(workload.editions(), 2, None)
    meta = writers.files.load(MANIFEST)
    for family, items in meta["series"].items():
        base, later = (available_series(x, family) for x in items)
        a = {k: x.value for k, x in base.series[family].items()}
        b = {k: x.value for k, x in later.series[family].items()}
        candidates = []
        for _, keys, _, _, end in workload.source.windows(base, later):
            candidates.append((keys, keys))
            if end is not None:
                candidates.append((keys, keys + (keys[-1] + 1,)))
        yield f"{family.lower()}/{base.release}/{later.release}", a, b, candidates


def evaluate(models, selection):
    options = {"break_even": (lambda _: 0, True), "halfway": (lambda _: 1, True),
               "fitted": (dict(thresholds())[selection["fitted_threshold"]], True)}
    for name, pred in models.items():
        options["model/" + name] = pred, True
        options["unclamped/" + name] = pred, False
    chosen = selection["promoted_model"]
    if chosen is not None:
        options["promoted"] = models[chosen], True
    report = {}
    aggregate = defaultdict(Counter)
    validations = 0
    for label, source, earlier, requests, fees, prefix, opportunities in traces(family_rows(receivers())):
        receiver, _, _, family, _, menu = label.split("/")
        summaries = {"rent": dict(costs=prefix), "snapshot": dict(costs=dict.fromkeys(prefix, fees.snapshot))}
        for name, (pred, guard) in options.items():
            outcome, first, invalid = engine.counterfactual(opportunities, prefix, pred, guard)
            if guard:
                engine.check_bound(prefix, outcome, fees.snapshot, 2 if name == "break_even" else 3)
            if name in ("promoted", "fitted", "break_even"):
                execution = engine.scan(engine.PolicyStream(source, earlier, fees, pred, guard), requests)
                if execution != outcome:
                    raise ValueError("Replay and executable cost-controller disagree")
                validations += 1
            summaries[name] = dict(costs=outcome, invalid=invalid,
                                   purchased_at=first.request if first else None,
                                   spent_before=first.public["spent"] if first else None)
        for n in prefix:
            for name, stats in summaries.items():
                for key in (f"{receiver}/{family}/{menu}/{n}", f"all/{family}/{menu}/{n}"):
                    a = aggregate[key]
                    cost = stats["costs"][n]
                    a[name] += cost
                    if stats.get("purchased_at") and stats["purchased_at"] <= n:
                        a[name + "/bought"] += 1
            for key in (f"{receiver}/{family}/{menu}/{n}", f"all/{family}/{menu}/{n}"):
                aggregate[key]["traces"] += 1
                aggregate[key]["binary_hindsight"] += min(prefix[n], fees.snapshot)
        report[label] = dict(policies=summaries, prior_raw=len(earlier.raw), state_events=len(opportunities),
                             true_requests=len(requests))
    return dict(per_stream=report, totals=aggregate, direct_executions=validations)


def signatures():
    manifest = writers.files.load(MANIFEST)
    raw = [corpus.RAW / meta["file"] for entries in manifest["series"].values() for meta in entries]
    paths = [MANIFEST, authored.PROTOCOL, authored.FROZEN, authored.CACHE, FITTED, OUT, SUMMARY, experiment.SEAL,
             *(writers.ROOT / f for f in ("vintage_budget_writer.py", "vintage_budget_engine.py", "vintage_budget_learning.py")),
             *raw]
    return {str(p.relative_to(writers.ROOT)): writers.files.sha(p.read_bytes()) for p in paths}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    stage = p.add_mutually_exclusive_group()
    stage.add_argument("--fit", action="store_true")
    stage.add_argument("--record", action="store_true")
    args = p.parse_args()
    authored.freeze(False)
    replies = writers.files.load(authored.FROZEN)["policies"]
    models = {k: SqlPreference(v["source"]) for k, v in replies.items()}
    try:
        chosen = fit_proposals(models)
        print(f"Frozen threshold {chosen['fitted_threshold']} and model candidate {chosen['promoted_model']}")
        if not args.fit:
            checks = engine.verify_thresholds()
            result = evaluate(models, chosen)
            writers.files.save(OUT, dict(selection=chosen, threshold_checks=checks, **result))
            compact = {key: result[key] for key in ("totals", "direct_executions")}
            writers.files.save(SUMMARY, dict(selection=chosen, threshold_checks=checks, **compact,
                                             errors={k: m.error for k, m in models.items()}))
            hashes = signatures()
            if args.record:
                if SEAL.exists():
                    raise ValueError("Budget-policy reference already exists")
                writers.files.save(SEAL, hashes)
            elif SEAL.exists() and writers.files.load(SEAL) != hashes:
                raise ValueError("Budget-policy replay differs")
            print(f"Verified {checks:,} guard cases and {result['direct_executions']} direct reevaluations")
    finally:
        for m in models.values():
            m.close()
