"""Retrospective test of querying exact copies of already executed coarse invoices."""

import argparse
from itertools import groupby, product
import json

import numpy as np

import vintage_queue_tariff_falsification as audit
import vintage_queue_tariff_falsification_diagnostic as derivation
import vintage_queue_tariff_falsification_experiment as study
import vintage_queue_tariff_open_grammar as language
import vintage_queue_tariff_synthesis as synth

OUT = study.SUMMARY.with_name("vintage_queue_tariff_falsification_precision.json")
QUERY_CAP = 3
WIDTH = 4


def causal_prefix(rows, grammar, cfg):
    invoices = []
    for _, date in groupby(rows, key=lambda row: row["day"]):
        invoices.extend(audit.Invoice(tuple(x["delay"]), x["invoice"]) for x in date)
        if study.ready(invoices, cfg) and not len(audit.supported(grammar, invoices, WIDTH)):
            return invoices
    return []


def proposed_programs(invoices):
    """Fit at most two-operation terms and retain all distinct compatible fee tables."""
    i = [derivation.INDEX[row.delay] for row in invoices]
    y = np.array([row.bucket for row in invoices])
    x0, x1 = np.array(language.DOMAIN, dtype=np.int16).T
    bases = np.array([d + a * x0 + b * x1 for d, a, b in product(range(3), range(4), range(4))])
    prefixes = bases[:, i]
    signals = {}
    for layer in derivation.expressions():
        for _, feature in layer:
            for rate in (1, 2):
                fitted = np.flatnonzero(np.all(((prefixes + rate * feature[i]) // WIDTH) == y, axis=1))
                for offset in fitted:
                    values = bases[offset] + rate * feature
                    signals.setdefault(values.tobytes(), values)
    return np.array(list(signals.values()), dtype=np.int16).reshape(-1, len(language.DOMAIN))


def information(values):
    counts = np.bincount(values)
    mass = counts[counts > 0] / len(values)
    return float(-(mass * np.log(mass)).sum())


def audit_precision(candidates, invoices, actual, mode):
    remaining = candidates
    available = list(dict.fromkeys(x.delay for x in reversed(invoices)))
    selected = []
    for _ in range(min(QUERY_CAP, len(available))):
        if not len(remaining):
            break
        if mode == "none":
            break
        if mode == "entropy":
            x = max(available, key=lambda item: information(remaining[:, derivation.INDEX[item]]))
        else:
            x = available[0]
        available.remove(x)
        exact = actual.fee(x)
        selected.append([*x, exact])
        remaining = remaining[remaining[:, derivation.INDEX[x]] == exact]
    target = np.array(language.semantic_vector(actual))
    present = bool(np.any(np.all(remaining == target, axis=1)))
    return dict(remaining=len(remaining), true_present=present, exact=present and len(remaining) == 1,
                queries=selected, charge=len(selected))


def evaluate():
    for path, checksum in study.files.load(study.SEAL).items():
        if study.files.sha((study.ROOT / path).read_bytes()) != checksum:
            raise ValueError(f"Invoice precision replay input changed: {path}")
    profiles = study.files.load(study.TRACE)
    cfg = study.files.load(study.PROTOCOL)
    grammar = synth.Grammar(synth.library())
    result = {}
    for tag, policies in profiles.items():
        _, _, width, path = tag.split("/")
        if width != f"band{WIDTH}":
            continue
        invoices = causal_prefix(policies["passive_no_repair"], grammar, cfg)
        if not invoices:
            continue
        models = proposed_programs(invoices)
        options = {method: audit_precision(models, invoices, study.TRUTH[path], method)
                   for method in ("none", "latest", "entropy")}
        result[tag] = dict(invoices=len(invoices), candidates=len(models), methods=options)
    return dict(source=study.files.sha(study.SEAL.read_bytes()), cap=QUERY_CAP, profiles=result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    result = json.loads(json.dumps(evaluate()))
    if args.record:
        study.record(OUT, result)
    elif result != study.files.load(OUT):
        raise ValueError("The exact-invoice diagnostic did not reproduce")
    print(f"Verified exact-invoice selection on {len(result['profiles'])} factual conflict prefixes")
