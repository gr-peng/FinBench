"""Test authenticated bounds on contract amendments, including matched violations."""

import argparse
from collections import Counter
from dataclasses import replace
from itertools import product
import json
from pathlib import Path

import vintage_fork_shared_notice_experiment as prior

files, policy, cache = prior.files, prior.policy, prior.cache
OUT = prior.OUT.with_name("vintage_fork_shared_horizon.json.gz")
SUMMARY = prior.SUMMARY.with_name("vintage_fork_shared_horizon_summary.json")
SEAL = prior.SEAL.with_name("vintage_fork_shared_horizon_sha256.json")
DELAY = 65536


class AmendmentDesk:
    """Skip a stamp only once a previously verified receipt saturates the authenticated cap."""

    def __init__(self, quote_fee, stamp_fee, bound):
        exchange = cache.Exchange(quote_fee, stamp_fee)
        self.checking = cache.Desk(cache.Contract("checking", check_stamp=True), exchange)
        self.saturated = cache.Desk(cache.Contract("saturated"), exchange)
        self.saturated.cache = self.checking.cache
        self.bound = bound

    def decide(self, program, old, event):
        terminal = policy.leaf(program, event.fork.public)
        if self.bound is not None and not isinstance(terminal, int):
            cached = self.checking.cache.get(event.fork.key(terminal["notice"]))
            if cached is not None and cached.revision == self.bound and event.notified_revision <= cached.revision:
                return self.saturated.decide(program, old, event)
        return self.checking.decide(program, old, event)


class ConditionalExchange(cache.Exchange):
    def quote_or_validate(self, event, name, cached):
        """Only the authoritative checkout can see which part of the combined call is needed."""
        if cached is not None and cached.authority_key == event.fork.key(name) and cached.revision == event.revision:
            return cached, 0, self.stamp_fee
        return self.issue(event, name), self.quote_fee, 0


class ConditionalDesk:
    def __init__(self, quote_fee, stamp_fee):
        if not 0 <= stamp_fee <= quote_fee:
            raise ValueError("A valid conditional checkout must cost at most a fresh receipt")
        self.exchange = ConditionalExchange(quote_fee, stamp_fee)
        self.cache = {}

    def decide(self, program, old, event):
        terminal = policy.leaf(program, event.fork.public)
        if isinstance(terminal, int):
            return cache.Decision(terminal)
        name = terminal["notice"]
        key = event.fork.key(name)
        receipt, quote, stamp = self.exchange.quote_or_validate(event, name, self.cache.get(key))
        self.cache[key] = receipt
        return cache.Decision(terminal["one"] if receipt.bit else terminal["zero"], receipt, quote, stamp,
                              "reuse" if stamp else "buy")


def timeline(cohort, starting, ordering_seed, amendments):
    events = tuple(prior.chronology(cohort, starting, DELAY, ordering_seed))
    if amendments == 1:
        yield from events
        return
    seats = Counter((r.fork.archive, r.fork.successor, r.fork.entitlement) for r in events)
    arrived = Counter()
    opposite = {"cheap": "prolonged", "outage": "cheap", "prolonged": "cheap"}
    for event in events:
        f = event.fork
        name = f.archive, f.successor, f.entitlement
        slot = arrived[name]
        arrived[name] += 1
        second = max(2, 2 * seats[name] // 3)
        if slot >= second:
            if event.revision != 1:
                raise ValueError("The second correction preceded the first")
            yield replace(event, tape=opposite[event.tape], revision=2)
        else:
            yield event


def evaluate_policy(events, program, old, desk, baseline):
    data = Counter()
    for event in events:
        f = event.fork
        r = desk.decide(program, old, event)
        prior_action = baseline[f.client]
        relative_ops = (r.action - prior_action.action) * f.deltas[event.tape]
        superseded = r.receipt is not None and r.receipt.revision != event.revision
        wrong = superseded and r.receipt.bit != policy.signal(event.tape, policy.leaf(program, f.public)["notice"])
        data.update(clients=1, stamp_fee=r.stamp_fee, quote_fee=r.quote_fee, needs_an_actual_receipt=int(r.receipt is not None),
                    revised_twice=int(event.revision == 2), superseded=int(superseded), wrong_bit=int(wrong),
                    changed_vs_fresh=int(r.action != prior_action.action), harmful_action_vs_fresh=int(relative_ops > 0),
                    more_cash_than_fresh=int(r.quote_fee + r.stamp_fee > prior_action.quote_fee),
                    ops_change_vs_fresh=relative_ops, saving_vs_fresh=prior_action.quote_fee - r.quote_fee - r.stamp_fee - relative_ops)
    return dict(data)


def evaluate(submitted=None):
    cfg = files.load(prior.PROTOCOL)
    fitted = files.load(prior.FIT)
    manifest = files.load(prior.MANIFEST)
    if manifest["fit"] != files.sha(prior.FIT.read_bytes()) or fitted["registration"] != prior.registration():
        raise ValueError("Amendment holdout is detached from the original freeze")
    books = prior.study.editions(manifest["assets"], cfg["receiver_vintages"])
    layout = files.load(prior.study.market.PROTOCOL)["arrival"]
    totals, measures = {}, {}
    programs = fitted["programs"] if submitted is None else {"submission": submitted}
    for region, fee in cfg["regimes"].items():
        cohort = tuple(prior.forks(books, layout, fee, cfg["seeds"]))
        for amendments, (name, program) in product((1, 2), programs.items()):
            joined = {mode: Counter() for mode in ("all_stamps", "cap_one", "cap_two", "conditional_checkout")}
            for tape, seed in product(cfg["counterfactual_schedules"], cfg["ordering_seeds"]):
                events = tuple(timeline(cohort, tape, seed, amendments))
                direct = cache.Desk(cache.CONTRACTS[0], cache.Exchange(cfg["quote_fee"], cfg["stamp_fee"]))
                baseline = {r.fork.client: direct.decide(program, fitted["old"], r) for r in events}
                for mode, bound in (("all_stamps", None), ("cap_one", 1), ("cap_two", 2), ("conditional_checkout", None)):
                    if mode == "conditional_checkout":
                        desk = ConditionalDesk(cfg["quote_fee"], cfg["stamp_fee"])
                    else:
                        desk = AmendmentDesk(cfg["quote_fee"], cfg["stamp_fee"], bound)
                    result = evaluate_policy(events, program, fitted["old"], desk, baseline)
                    if (bound is None or bound >= amendments) and (result["changed_vs_fresh"] or result["superseded"]):
                        raise ValueError("The authenticated bound failed to preserve the actual decision")
                    if mode == "conditional_checkout" and result["more_cash_than_fresh"]:
                        raise ValueError("Bundled validation and repricing charged more than a fresh receipt")
                    tag = f"{region}/{amendments}/{name}/{mode}/{tape}/{seed}"
                    measures[tag] = result
                    joined[mode].update(result)
            totals[f"{region}/{amendments}/{name}"] = dict(joined)
    return {"summary": totals, "details": measures}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--record", action="store_true")
    options.add_argument("--score", type=Path)
    args = parser.parse_args()
    if args.score is not None:
        submitted = policy.parse(files.load(args.score))
        print(json.dumps(evaluate(submitted)["summary"], indent=2, sort_keys=True), flush=True)
    else:
        result = evaluate()
        files.save(OUT, result)
        files.save(SUMMARY, result["summary"])
        paths = (OUT, SUMMARY, prior.SEAL, prior.ROOT / "vintage_fork_shared_horizon.py")
        hashes = {str(p.relative_to(prior.ROOT)): files.sha(p.read_bytes()) for p in paths}
        if args.record:
            prior.study.valuation.interventions.scope.recorded(SEAL, hashes)
        elif hashes != files.load(SEAL):
            raise ValueError("Shared amendment sensitivity failed to reproduce")
        print(f"Verified certified and breached amendment limits in {len(result['summary'])} cohorts", flush=True)
