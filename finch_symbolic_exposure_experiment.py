"""Compare symbolic risk certificates to exhaustive authorization and scale the capability vocabulary."""

import argparse
from collections import Counter
from itertools import product
import json
from math import gcd

import finch_financial_loss_experiment as study
from finch_financial_open_registry import UNAVAILABLE, normalize, registry
from finch_symbolic_exposure import DiagramCapacity, Exposure


engine = study.engine
REPORT = study.REPORT.with_name("finch_symbolic_exposure.json")
KEY = b"finch-symbolic-capability-replay"


def validate(symbolic, explicit):
    actual = symbolic.admissible()
    expected = explicit.admissible(explicit.worlds)
    if actual != expected:
        raise ValueError("Symbolic and enumerated action frontiers disagree")
    for w, signature in explicit.signatures.items():
        pattern = tuple(signature[f] == engine.OK for f in symbolic.offsets)
        valid = symbolic.diagram.value(symbolic.worlds, pattern)
        risk = tuple(i for i, mask in enumerate(symbolic.buckets) if symbolic.diagram.value(mask, pattern))
        if valid != (w in explicit.worlds) or risk != (explicit.exposure[w],):
            raise ValueError("Symbolic and enumerated risk state disagree")
    return actual


def signed_outcome(proof, query, current_index, offer, prices, workflow):
    prefix = "financial-loss-evidence", workflow, current_index, engine.r.commitment(offer.body)
    serial, observed, answer, price = engine.r.verify(KEY, proof, *prefix)
    if observed != query or (price != (0 if query[0] == "settle" else prices.charge(query))) or serial <= 0:
        raise ValueError("Unexpected recorded diagnostic")
    return answer


def compare(spec, signatures, archives):
    known = {w: normalize(v) for w, v in signatures.items()}
    worlds = registry(known, "binary")
    families = tuple(next(iter(known.values())))
    prices = engine.Prices(**spec["prices"]["cheap_action_quote"])
    differences = Counter()
    for archive, layout, trace, cap in product(archives, spec["layouts"], spec["schedules"], (0, 2, 4)):
        rows = study.offers(archives[archive], spec["layouts"][layout], spec["invoice_ticks_per_unit"])
        switches = [(percent * len(rows) // 100, w) for percent, w in spec["schedules"][trace]]
        actual = study.finch.expand(switches, len(rows))
        runtime = engine.Provider("symbolic-parity", worlds, rows, actual, prices, key=KEY)
        explicit = engine.Ledger(runtime, runtime.open(), engine.Policy("loss", cap, decision_quote=True, feedback=True))
        symbolic = Exposure(families, cap)
        for view, offer in enumerate(rows):
            runtime.start(view)
            explicit.start(view)
            symbolic.start(offer)
            validate(symbolic, explicit)
            while (query := explicit.next_query()) is not None:
                proof = runtime.request(query)
                outcome = explicit.read(proof, query)
                symbolic.observe(query, outcome)
                validate(symbolic, explicit)
                differences["diagnostics"] += 1
            action = explicit.recommend()
            symbolic.authorize(action)
            explicit.authorize(action)
            query = ("settle", action)
            outcome = explicit.read(runtime.settle(action), query)
            symbolic.observe(query, outcome)
            differences["views"] += 1
        differences["episodes"] += 1
    return dict(differences)


def scalable(spec, archives, widths=(4, 8, 16, 32, 64, 96)):
    original = [pair for rows in archives.values() for pair in rows]
    selected = [next((p for p in original if round(spec["invoice_ticks_per_unit"] * p[1]["saving"]) == gain))
                for gain in (2, 4, 11, -3, 0)]
    count = 48
    prices = engine.Prices(**spec["prices"]["cheap_action_quote"])
    result = {}

    node_limit = 120_000
    layouts = ("nearby", "scattered", "scattered_dependency_order")
    for width, layout in product(widths, layouts):
        families = tuple(f"tool/{number}" for number in range(width))
        physical = {str(side): {f: engine.OK if (i + side) % 5 else UNAVAILABLE for i, f in enumerate(families)}
                    for side in range(4)}
        stride = 1 if layout == "nearby" else max(1, width // 4 - 1)
        tasks = []
        for t in range(count):
            indexes = tuple(dict.fromkeys((t + j * stride) % width for j in range(4)))
            required = tuple(families[i] for i in indexes)
            offer, = study.offers([selected[t % len(selected)]], [required], spec["invoice_ticks_per_unit"])
            tasks.append(offer)
        route = tuple(str(t // 12) for t in range(count))
        provider = engine.Provider("synthetic-width", physical, tasks, route, prices, key=KEY)
        ordering = families
        if layout == "scattered_dependency_order":
            cycles = gcd(width, stride)
            ordering = tuple(families[(origin + j * stride) % width]
                             for origin in range(cycles) for j in range(width // cycles))
        book = Exposure(ordering, 4, max_nodes=node_limit)
        diagnostics, largest, expenditure, worst, spell, done = 0, 0, 0, 0, 0, 0
        stopped = False
        try:
            for t, offer in enumerate(tasks):
                if t % 12 == 0:
                    spell = 0
                provider.start(t)
                book.start(offer)
                if not (allowed := book.admissible()):
                    query = ("decision", None)
                    answer = signed_outcome(provider.request(query), query, t, offer, prices, provider.workflow)
                    diagnostics += 1
                    book.observe(query, answer)
                    allowed = book.admissible()
                action = allowed[0]
                book.authorize(action)
                query = ("settle", action)
                actual = signed_outcome(provider.settle(action), query, t, offer, prices, provider.workflow)
                regret = actual - min(provider.decision.costs[route[t]])
                spell += regret
                worst = max(worst, spell)
                expenditure += regret
                done += 1
                book.observe(query, actual)
                largest = max(largest, book.diagram.reachable(book.buckets))
        except DiagramCapacity:
            stopped = True
        if worst > book.cap:
            raise ValueError("A wide symbolic episode exceeded its monetary limit")
        result[f"{layout}/{width}"] = dict(capabilities=width, assignments=2**width, views=done, scheduled=count,
                                           diagram_node_limit=node_limit, stopped=stopped, live_nodes=largest,
                                           allocated_nodes=len(book.diagram.nodes) - 2,
                                           diagnostics=diagnostics, regret_ticks=expenditure, worst_spell_regret=worst)
    for width in widths:
        baseline = result[f"scattered/{width}"]
        reordered = result[f"scattered_dependency_order/{width}"]
        if not baseline["stopped"] and not reordered["stopped"]:
            metrics = ("views", "diagnostics", "regret_ticks", "worst_spell_regret")
            if any(baseline[k] != reordered[k] for k in metrics):
                raise ValueError("Variable order changed the exact policy")
    return result


def measure():
    spec, signatures, archives, _ = study.inputs()
    return dict(exact_against_enumeration=compare(spec, signatures, archives),
                synthetic_width=scalable(spec, archives))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    result = measure()
    if parser.parse_args().record:
        study.save(REPORT, result)
    elif study.load(REPORT) != result:
        raise ValueError("The symbolic exposure study changed")
    print(json.dumps(result))
