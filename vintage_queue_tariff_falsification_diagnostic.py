"""Separate available falsification evidence from a formula proposer's errors."""

import argparse
from collections import Counter
from functools import lru_cache
from itertools import groupby, product
import json

import numpy as np

import vintage_queue_growth_window as growth
import vintage_queue_tariff_falsification as audit
import vintage_queue_tariff_falsification_experiment as study
import vintage_queue_tariff_open_grammar as language
import vintage_queue_tariff_synthesis as synth

OUT = study.SUMMARY.with_name("vintage_queue_tariff_falsification_diagnostic.json")
DOMAIN = language.DOMAIN
INDEX = {point: i for i, point in enumerate(DOMAIN)}
PRIMITIVES = {
    "add": np.add, "subtract": np.subtract, "multiply": np.multiply, "min": np.minimum, "max": np.maximum,
}


@lru_cache(maxsize=1)
def expressions():
    """Deduplicate expressions with at most two operations over the complete public input grid."""
    roots = {k: np.full(len(DOMAIN), k, dtype=np.int16) for k in range(9)}
    roots["x"], roots["y"] = np.array(DOMAIN, dtype=np.int16).T
    one = {(name, a, b): fn(x, y) for name, fn in PRIMITIVES.items()
           for (a, x), (b, y) in product(roots.items(), repeat=2)}
    closest = {}
    for tree, values in sorted(one.items(), key=lambda item: repr(item[0])):
        closest.setdefault(values.tobytes(), (tree, values))
    two = {}
    for (leaf, v), (branch, w), (name, fn) in product(roots.items(), closest.values(), PRIMITIVES.items()):
        two[(name, leaf, branch)] = fn(v, w)
        two[(name, branch, leaf)] = fn(w, v)
    seen, layers = set(), []
    for level in (roots, one, two):
        forms = []
        for expr, values in sorted(level.items(), key=lambda item: repr(item[0])):
            signature = values.tobytes()
            if signature not in seen and np.all((values >= 0) & (values <= 256)):
                forms.append((expr, values))
                seen.add(signature)
        layers.append(forms)
    return layers


def find_term(bills, width):
    """Fit coefficients for every proposed feature against the same factual prefix."""
    points = np.array([row.delay for row in bills])
    positions = [INDEX[row.delay] for row in bills]
    labels = np.array([row.bucket for row in bills])
    base = np.array([d + a * points[:, 0] + b * points[:, 1]
                     for d, a, b in product(range(3), range(4), range(4))])
    for layer in expressions():
        for term, values in layer:
            selected = values[positions]
            for c in (1, 2):
                if np.any(np.all(((base + c * selected) // width) == labels, axis=1)):
                    return term
    return None


def opportunities(cases, models, grammar, observed, actual, width, cfg):
    """Audit single alternate schedules at the actual passive history, using private scores only."""
    previous = grammar.candidates("full")
    report = Counter()
    for _, day in groupby(zip(cases, models, observed, strict=True), key=lambda v: v[0].day):
        updated = []
        for row, model, logged in day:
            a = logged["action"]
            b = 1 - a
            real = audit.Invoice(row.delays[a], logged["invoice"])
            updated.append(real)
            possible = audit.Invoice(row.delays[b], actual.fee(row.delays[b]) // width)
            factual_compatible = np.any(grammar.fees(real.delay)[previous] // width == real.bucket)
            alternate_compatible = np.any(grammar.fees(possible.delay)[previous] // width == possible.bucket)
            report["before_conflict"] += 1
            if factual_compatible and not alternate_compatible:
                report["extra_witness"] += 1
                predicted_extra = (model.costs[b, previous] - model.costs[a, previous]).max()
                report["inside_cap"] += int(predicted_extra <= cfg["projected_extra_cap"] + 1e-9)
                real_extra = row.base[b] + actual.fee(possible.delay) - logged["cost"]
                report["costlier_than_cap"] += real_extra > cfg["projected_extra_cap"]
        previous = grammar.compatible(previous, [(x.delay, x.bucket) for x in updated], width)
        if not len(previous):
            break
    return dict(report)


def run():
    for rel, checksum in study.files.load(study.SEAL).items():
        if study.files.sha((study.ROOT / rel).read_bytes()) != checksum:
            raise ValueError(f"Falsification diagnostic input changed: {rel}")
    cfg = study.files.load(study.PROTOCOL)
    pconf, cconf, qconf, _, base = study.prior.prior.prior.prior.prior.configs()
    qconf |= {"seed": cfg["seed"]}
    releases = study.files.load(study.prior.queue.prior.PARENT.parent.prior.prior.PROTOCOL)["receiver_vintages"]
    assets = study.files.load(study.MANIFEST)["assets"]
    books = {c: tuple(growth.editions(study.archive.philly.archive, c, row, releases))
             for c, row in assets.items()}
    service = study.prior.queue
    data = {k: tuple(service.archived_batches(qconf, base, books, releases, k)) for k in qconf["macro_profiles"]}
    data["edgar"] = tuple(sorted(service.sec_batches(qconf, base), key=lambda b: b.authority.split("/")[1]))
    original = synth.Grammar(synth.library())
    archived = study.files.load(study.TRACE)
    reference = study.files.load(study.SUMMARY)["profiles"]
    results = {}
    for term, layout in (("early", pconf["early_layout"]), ("late", qconf["layouts"]["elastic"])):
        for name, cases in data.items():
            sec = name == "edgar"
            days = tuple(b.authority.split("/")[1] if sec else b.authority for b in cases)
            receiver = study.prior.prior.prior.prior.prior.Receiver(
                pconf, cconf, qconf, base, layout, cases, (name,) * len(cases),
            )
            market = study.prior.prior.collect(receiver, days, ((0, 1), tuple(layout["exports"])))
            for width in cfg["bucket_widths"]:
                projected = [synth.projected(row.public, original, width) for row in market]
                for style, actual in study.TRUTH.items():
                    tag = f"{name}/{term}/band{width}/{style}"
                    planned = opportunities(market, projected, original, archived[tag]["passive_no_repair"], actual, width, cfg)
                    result = {"opportunities": planned, "fallback": {}}
                    for mode in ("passive", "novelty"):
                        result["fallback"][mode], _ = study.rollout(
                            market, original, projected, actual, width, cfg, mode,
                            lambda invoices, w: (find_term(invoices, w), None),
                        )
                        baseline = reference[tag][f"{mode}_no_repair"]
                        compared = result["fallback"][mode]
                        if baseline["first_conflict"] != compared["first_conflict"]:
                            raise ValueError("Candidate generation changed the pre-repair behavior")
                    results[tag] = result
    return dict(source=study.files.sha(study.SEAL.read_bytes()), layer_sizes=[len(x) for x in expressions()],
                profiles=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    result = json.loads(json.dumps(run()))
    if args.record:
        study.record(OUT, result)
    elif result != study.files.load(OUT):
        raise ValueError("Falsification opportunity analysis did not reproduce")
    print(f"Verified available counterexamples and bounded formula search in {len(result['profiles'])} panels")
