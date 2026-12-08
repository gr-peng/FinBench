"""Propose a surcharge expression and activate it only after a contradictory invoice."""

import argparse
from dataclasses import dataclass
from functools import lru_cache
from itertools import product
import json

import numpy as np

from campus_api import Campus, FLASH, cost
import vintage_queue_growth_window as growth
import vintage_queue_tariff_synthesis as synth
import vintage_queue_tariff_synthesis_experiment as study

NAME = "vintage_queue_tariff_open_grammar"
REPLY = study.RESPONSES.with_name(f"{NAME}_response.json")
OUT = study.SUMMARY.with_name(f"{NAME}.json")
DOMAIN = tuple(product(range(9), repeat=2))
OPS = ("add", "subtract", "multiply", "min", "max")
EXAMPLES = (((0, 0), 1), ((1, 0), 3), ((2, 0), 9), ((3, 0), 19), ((0, 2), 5), ((1, 2), 7))


def tree(node, depth=0):
    if type(node) is str and node in ("x", "y"):
        return node, 1
    if type(node) is int and 0 <= node <= 8:
        return node, 1
    if (type(node) is not list or len(node) != 3 or type(node[0]) is not str
            or node[0] not in OPS or depth >= 3):
        raise ValueError("Unsupported tariff expression")
    left, n = tree(node[1], depth + 1)
    right, m = tree(node[2], depth + 1)
    return (node[0], left, right), 1 + n + m


@lru_cache(maxsize=None)
def amount(expr, delays):
    if expr == "x":
        return delays[0]
    if expr == "y":
        return delays[1]
    if type(expr) is int:
        return expr
    operation, left, right = expr
    a, b = amount(left, delays), amount(right, delays)
    if operation == "add":
        return a + b
    if operation == "subtract":
        return a - b
    if operation == "multiply":
        return a * b
    return min(a, b) if operation == "min" else max(a, b)


def validate(payload):
    if type(payload) is not dict or set(payload) != {"term"}:
        raise ValueError("Expected a single proposed term")
    expr, size = tree(payload["term"])
    if size > 9 or not all(0 <= amount(expr, x) <= 256 for x in DOMAIN):
        raise ValueError("Proposed term exceeds the bounded invoice domain")
    return expr


@dataclass(frozen=True)
class ExtendedTariff:
    flat: int
    intake: int
    exports: int
    increment: int
    expr: tuple
    term: str = "extension"

    def fee(self, delays):
        a, b = delays
        return self.flat + self.intake * a + self.exports * b + self.increment * amount(self.expr, delays)


def semantic_vector(tariff):
    return tuple(tariff.fee(x) for x in DOMAIN)


class ExpandableGrammar(synth.Grammar):
    def __init__(self, expr):
        original = synth.library()
        seen = {semantic_vector(f) for f in original}
        extras = []
        for d, a, b, c in product(range(3), range(4), range(4), (1, 2)):
            candidate = ExtendedTariff(d, a, b, c, expr)
            signature = semantic_vector(candidate)
            if signature not in seen:
                extras.append(candidate)
                seen.add(signature)
        super().__init__(original + tuple(extras))
        self.expanded = False
        self.extra_count = len(extras)
        self.all_candidates = np.arange(len(self.formulas), dtype=np.int32)
        # Semantic equality is evaluated only for scoring the hidden reference formula.
        hidden = semantic_vector(study.OUTSIDE)
        equivalent = next((i for i, f in enumerate(self.formulas) if semantic_vector(f) == hidden), None)
        if equivalent is not None:
            self.indices[study.OUTSIDE] = equivalent

    def update(self, previous, initial, observations, width):
        restart = self.all_candidates if self.expanded else initial
        possible, changed = super().update(previous, restart, observations, width)
        if not len(possible) and not self.expanded:
            proposal = self.compatible(self.all_candidates, observations, width)
            if len(proposal):
                self.expanded = True
            return proposal, changed
        return possible, changed


def ask():
    examples = [[*x, observed] for x, observed in EXAMPLES]
    prompt = (
        "A harness fits a tariff flat + a*x + b*y + c*t with small nonnegative integer coefficients. "
        "The allowed features for t, min(x,y), max(0,x+y-4) and max(0,y-2), cannot fit all example invoices. "
        "Propose one new feature t as a JSON tree. Permitted leaves: x, y or an integer 0 to 8. "
        "Permitted binary nodes: add, subtract, multiply, min, max. "
        "Use arrays [operator,left,right]; the feature must be nonnegative for x,y in [0,8]. "
        "Return only an object with key term and the feature tree. Prefer the smallest feature. "
        "Invoices [x,y,fee]: " + json.dumps(examples)
    )
    answer = Campus(FLASH).complete(prompt, "vintage-queue-tariff-open-grammar/expand", limit=120)
    study.record(REPLY, dict(prompt=prompt, response=answer))


def propose():
    reply = study.files.load(REPLY)["response"]
    raw = (reply["text"] or "").strip()
    fence = chr(96) * 3
    if raw.startswith(f"{fence}json") and raw.endswith(fence):
        raw = raw[7:-3].strip()
    return validate(json.loads(raw)), reply["usage"]


def experiment():
    for path, checksum in study.files.load(study.SEAL).items():
        if study.files.sha((study.ROOT / path).read_bytes()) != checksum:
            raise ValueError(f"Tariff expansion replay input changed: {path}")
    expr, usage = propose()
    grammar = ExpandableGrammar(expr)
    initial = grammar.candidates("full")
    if len(grammar.compatible(initial, EXAMPLES, 1)):
        raise ValueError("Synthetic invoices do not rule out the old grammar")
    trained = grammar.compatible(grammar.all_candidates, EXAMPLES, 1)
    if not len(trained):
        raise ValueError("Model's proposed term cannot explain the synthetic invoices")
    cfg = study.files.load(study.PROTOCOL)
    pconf, cconf, qconf, _, base = study.prior.prior.prior.prior.configs()
    qconf |= {"seed": cfg["seed"]}
    releases = study.files.load(study.queue.prior.PARENT.parent.prior.prior.PROTOCOL)["receiver_vintages"]
    assets = study.files.load(study.MANIFEST)["assets"]
    books = {c: tuple(growth.editions(study.archive.philly.archive, c, row, releases))
             for c, row in assets.items()}
    sources = {k: tuple(study.queue.archived_batches(qconf, base, books, releases, k)) for k in qconf["macro_profiles"]}
    sources["edgar"] = tuple(sorted(study.queue.sec_batches(qconf, base), key=lambda b: b.authority.split("/")[1]))
    baseline = study.files.load(study.SUMMARY)["profiles"]
    results = {}
    for term, layout in (("early", pconf["early_layout"]), ("late", qconf["layouts"]["elastic"])):
        for name, cases in sources.items():
            sec = name == "edgar"
            days = tuple(x.authority.split("/")[1] if sec else x.authority for x in cases)
            receiver = study.prior.prior.prior.prior.Receiver(
                pconf, cconf, qconf, base, layout, cases, (name,) * len(cases),
            )
            market = study.prior.collect(receiver, days, ((0, 1), tuple(layout["exports"])))
            for width in cfg["bucket_widths"]:
                projected = [synth.projected(row.public, grammar, width) for row in market]
                for path in cfg["paths"]:
                    grammar.expanded = False
                    active = study.active_path(market, path)
                    traces = study.rollout(market, projected, grammar, active, width, study.Policy("decision"), cfg)
                    tag = f"{name}/{term}/band{width}/{path}"
                    totals = study.totals(traces)
                    reference = baseline[tag]["decision"]
                    if path != "unsupported" and (grammar.expanded or totals != reference):
                        raise ValueError("Proposal altered a control identified by the old grammar")
                    results[tag] = dict(expanded=grammar.expanded, totals=totals, baseline=reference)
    return dict(source=study.files.sha(study.SEAL.read_bytes()), expression=expr, extra_count=grammar.extra_count,
                matches_test_invoices=len(trained), api_rmb=cost(usage["prompt_tokens"], usage["completion_tokens"], FLASH),
                profiles=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    flags = parser.add_mutually_exclusive_group()
    flags.add_argument("--live", action="store_true")
    flags.add_argument("--record", action="store_true")
    args = parser.parse_args()
    if args.live:
        ask()
    else:
        results = json.loads(json.dumps(experiment()))
        if args.record:
            study.record(OUT, results)
        elif results != study.files.load(OUT):
            raise ValueError("Triggered tariff extension replay differs")
        print(f"Verified triggered formula expansion in {len(results['profiles'])} retrospective replay panels")
