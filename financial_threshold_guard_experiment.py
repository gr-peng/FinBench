"""Replay native partial commit guards over weighted archived filing cohorts."""

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

from financial_async_commit_experiment import inputs
from financial_threshold_guard import GuardProvider, ThresholdOffer
from sqlite_financial_contract_transfer import KEY, billing

OUT = Path(__file__).resolve().parent / "native_route_results" / "financial_threshold_guard.json"
DATA = OUT.with_name("financial_threshold_guard_panel.json")
TRACES = OUT.with_name("financial_threshold_guard_traces.json")
PROFILES = ("full", "quorum_covered", "role_gap", "preview_only")
MODES = ("whole_vector", "provisional_blend", "materialize", "cheap_first", "impact_first", "adaptive")
SCHEDULES = ("stable", "minor_edit", "late_cross", "subthreshold_edit", "approval_restored", "below_floor")
DEVELOPMENT_ISSUERS = {"AAPL", "MSFT", "GOOG", "AMZN"}


@dataclass(frozen=True)
class Instance:
    group: str
    quote: ThresholdOffer
    price: tuple
    chance: tuple
    original: tuple
    revised: tuple
    provenance: tuple

    @property
    def rates(self):
        return dict(zip(self.quote.required, self.price, strict=True))


def prepare_panel():
    cases, _, prices, _ = inputs()
    groups = {
        "development": [case for case in cases if case.issuer in DEVELOPMENT_ISSUERS],
        "heldout": [case for case in cases if case.issuer not in DEVELOPMENT_ISSUERS],
    }
    result = []
    for i, case in enumerate(cases):
        name = "development" if case.issuer in DEVELOPMENT_ISSUERS else "heldout"
        width = 4 if name == "development" else 6 if i % 2 else 8
        rng = Random(832 + i)
        pool = groups[name].copy()
        rng.shuffle(pool)
        selected = [case]
        for candidate in pool:
            if candidate.issuer not in {member.issuer for member in selected}:
                selected.append(candidate)
                if len(selected) == width // 2:
                    break
        role_ids = tuple(chr(65 + x) for x in range(width))
        weights = tuple(rng.randint(1, 5) for _ in role_ids)
        minimum = (sum(weights) * 3 + 4) // 5
        vetoes = () if i % 3 == 0 else (role_ids[-1],) if i % 3 == 1 else (role_ids[0], role_ids[-1])
        invoice = prices[i % len(prices)]
        quote = ThresholdOffer(f"filing-bundle/{i}", role_ids, invoice.skip, invoice.supported, invoice.fee,
                               weights, minimum, vetoes)
        result.append(Instance(name, quote,
                               tuple(rng.randint(1, 7) for _ in role_ids),
                               tuple(rng.choice((0.30, 0.50, 0.70, 0.85)) for _ in role_ids),
                               tuple(cell.payload for pair in selected for cell in pair.original),
                               tuple(cell.payload for pair in selected for cell in pair.revised),
                               tuple((pair.issuer, pair.period) for pair in selected)))
    return result


def states(item):
    offer = item.quote
    n, roles, weights = len(offer.required), offer.required, offer.weights
    perfect, empty = (1,) * n, (0,) * n
    ordinary = [i for i, role in enumerate(roles) if role not in offer.vetoes]
    most = max(ordinary, key=lambda i: weights[i])
    least = min(ordinary, key=lambda i: weights[i])
    veto = [i for i, role in enumerate(roles) if role in offer.vetoes]
    selected = set(veto)
    for i in sorted(ordinary, key=lambda i: (i == n - 1, weights[i]), reverse=True):
        if sum(weights[j] for j in selected) < offer.floor:
            selected.add(i)
    near = tuple(int(i in selected) for i in range(n))
    removed = veto[-1] if veto else max(selected, key=lambda i: weights[i])
    crossed = tuple(bit if i != removed else 0 for i, bit in enumerate(near))
    blocked = tuple(int(i == least) for i in range(n))
    other_block = tuple(int(i == most and weights[i] < offer.floor) for i in range(n))
    return dict(zip(SCHEDULES, ((perfect, perfect), (perfect, tuple(int(i != least) for i in range(n))),
                               (near, crossed), (blocked, other_block), (empty, perfect), (empty, empty)), strict=True))


def coverage(item, profile):
    offer = item.quote
    roles = offer.required
    if profile == "full":
        selected = roles
    elif profile == "preview_only":
        selected = ()
    elif profile == "quorum_covered":
        chosen = set(offer.vetoes)
        for role in sorted(roles, key=lambda key: (-offer.weights[roles.index(key)], item.rates[key])):
            if sum(w for key, w in zip(roles, offer.weights, strict=True) if key in chosen) < offer.floor:
                chosen.add(role)
        selected = tuple(role for role in roles if role in chosen)
    elif profile == "role_gap":
        selected = roles[:-1]
    else:
        raise ValueError("Unknown deployment profile")
    return {role: item.rates[role] for role in selected}


def order_for(mode, item, allowed):
    rates = item.rates
    weights = dict(zip(item.quote.required, item.quote.weights, strict=True))
    if mode == "cheap_first":
        key = lambda role: (rates[role], -weights[role], role)
    elif mode in ("impact_first", "adaptive"):
        key = lambda role: (role not in item.quote.vetoes, -Fraction(weights[role], rates[role]), role)
    else:
        return tuple(allowed)
    return tuple(sorted(allowed, key=key))


def publish(server, item, old, new):
    changed = {role: (item.original if bit else item.revised)[i]
               for i, (role, bit) in enumerate(zip(item.quote.required, new, strict=True)) if bit != old[i]}
    if changed:
        server.publish(changed)


def oracle(quote, state):
    included = {role for role, bit in zip(quote.required, state, strict=True) if bit}
    score = sum(weight for role, weight in zip(quote.required, quote.weights, strict=True) if role in included)
    supported = score >= quote.floor and set(quote.vetoes) <= included
    price = quote.supported if supported else quote.skip + quote.fee
    return ("claim" if price < quote.skip else "skip"), price


def replay(path, worker, item, profile, mode, before, after, *, predicate=None):
    rates = coverage(item, profile)
    plan = order_for(mode, item, rates)
    server = GuardProvider(path, item.quote, KEY, rates, strategy=mode, ordering=plan,
                           probabilities=item.chance if mode == "adaptive" else None, predicate=predicate)
    server.initialize(item.original, item.revised[0])
    publish(server, item, (1,) * len(before), before)
    attempt = server.prepare("earlier")
    ack = server.submit(attempt)
    if server.inspect(attempt, ack)[0] != "queued":
        raise AssertionError("The provider did not stage the job")
    if server.inspect(attempt, server.poll(attempt.identity))[0] != "queued":
        raise AssertionError("The job started before the controlled publication")
    publish(server, item, before, after)
    early = server.inspect(attempt, worker.submit(server.execute, attempt.identity).result())
    reads = list(server.last_reads)
    retried = early[0] == "action_changed"
    terminal = early
    if retried:
        newest = server.prepare("confirmed-refusal")
        server.submit(newest)
        terminal = server.inspect(newest, worker.submit(server.execute, newest.identity).result())
        reads.extend(server.last_reads)
    effects = server.effects()
    if len(effects) != int(terminal[0] == "committed"):
        raise AssertionError("A receipt disagrees with the reopened effect ledger")
    final_action = next(iter(effects.values()), None)
    oracle_action, claim_cost = oracle(item.quote, after)
    regret = 0 if final_action is None else (
        (item.quote.skip if final_action == "skip" else claim_cost) - min(item.quote.skip, claim_cost))
    if len(reads) != early[3] + (terminal[3] if retried else 0):
        raise AssertionError("Reported evidence reads diverge from the actual worker path")
    return {
        "early": early[0], "terminal": terminal[0], "performed": final_action, "ideal": oracle_action,
        "correct": int(final_action == oracle_action), "wrong": int(regret > 0), "unresolved": int(final_action is None),
        "regret": regret, "reissued": int(retried), "checks": len(reads), "fees": sum(rates[role] for role in reads),
        "roles_read": reads,
    }


def summarize(traces):
    totals = defaultdict(Counter)
    maxima = defaultdict(int)
    for row in traces:
        for key, result in row["methods"].items():
            group = f'{row["profile"]}/{key}'
            totals[group].update({name: value for name, value in result.items() if type(value) is int})
            totals[group].update(jobs=1)
            maxima[group] = max(maxima[group], result["regret"])
    return {name: dict(values) | {"max_regret": maxima[name]} for name, values in sorted(totals.items())}


def run_item(item, root, worker, *, modes=MODES):
    traces = []
    for profile in PROFILES:
        for schedule, (before, after) in states(item).items():
            methods = {}
            for mode in modes:
                name = f'{item.quote.name.split("/")[-1]}-{profile}-{schedule}-{mode}.db'
                methods[mode] = replay(root / name, worker, item, profile, mode, before, after)
            traces.append({"quote": item.quote.name, "profile": profile, "scenario": schedule,
                           "before": before, "after": after, "methods": methods})
    return traces


def run():
    panel = [row for row in prepare_panel() if row.group == "heldout"]
    with (TemporaryDirectory(prefix="threshold-guard-") as tmp, ThreadPoolExecutor(max_workers=6) as worker,
          ThreadPoolExecutor(max_workers=6) as scenario):
        tasks = [scenario.submit(run_item, row, Path(tmp), worker) for row in panel]
        traces = [entry for task in tasks for entry in task.result()]
    return json.loads(json.dumps(summarize(traces))), json.loads(json.dumps(traces))


def schema(item):
    return {"quote": item.quote.body, "rates": item.rates, "group": item.group, "original": item.original,
            "revised": item.revised, "provenance": item.provenance, "chance": item.chance}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    if args.prepare:
        billing.save(DATA, [schema(item) for item in prepare_panel()])
    else:
        summary, traces = run()
        if args.record:
            billing.save(OUT, summary)
            billing.save(TRACES, traces)
        elif billing.load(OUT) != summary or billing.load(TRACES) != traces:
            raise ValueError("The native threshold guard replay changed")
        print(json.dumps(summary))
