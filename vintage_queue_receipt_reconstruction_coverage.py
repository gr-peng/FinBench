"""Measure dependence on availability of the tool's certified reconstruction contract."""

import argparse
from collections import Counter
from itertools import product

import vintage_queue_receipt_reconstruction as recon
import vintage_queue_receipt_reconstruction_experiment as study

OUT = study.SUMMARY.with_name(f"{study.NAME}_coverage.json")
FRACTIONS = (.333333333333, .5, .666666666667)


class PartialCompiler(recon.Compiler):
    def __init__(self, pair, fees, covered):
        self.covered = frozenset(covered)
        super().__init__(pair, fees)

    def _plan(self, job, policy, support, budget, stamps):
        if job not in self.covered:
            return None
        return super()._plan(job, policy, support, budget, stamps)


def held_contracts(workload, size, frac, salt):
    """Assign coverage by a public task identifier, independently of outcomes."""
    ordered = sorted(range(size), key=lambda job: study.files.sha(f"{salt}/{workload}/{job}".encode()))
    return ordered[:round(size * frac)]


def edition_admission(cfg, truth, market, hashed_batches, name, layout, price, frozen, count):
    for frac in FRACTIONS:
        available = set(hashed_batches[:round(frac * len(market))])
        key = f"edition_gate/{round(frac * 100)}%"
        stats = count.setdefault(key, Counter())
        for style in truth:
            recorded = frozen[f"{name}/{layout}/{style}/price{price}"]["reconstruct"]
            for i in available:
                observed = recorded[i]
                if (observed["authority"], observed["day"]) != (market[i].authority, market[i].day):
                    raise ValueError("The coverage-conditioned decision replay is misaligned")
                if not observed["offered"]:
                    continue
                stats.update(entries=1, net=observed["net"], paid=observed["paid"],
                             help=int(observed["accept"]), wrong=int(observed["accept"] and observed["gain"] < 0),
                             reconstructed=observed["verified_reconstructions"])


def replay():
    for path, digest in study.files.load(study.SEAL).items():
        if study.files.sha((study.ROOT / path).read_bytes()) != digest:
            raise ValueError(f"Receipt reconstruction input changed: {path}")
    cfg = study.files.load(study.PROTOCOL)
    assets = study.files.load(study.MANIFEST)
    truth = study.prior.methods.tariffs_for(cfg)
    registry = tuple(truth.values())
    price_ticks = cfg["shadow_ticks"][-1]
    price = price_ticks / cfg["clock"]
    totals, by_profile = {}, {}
    frozen = study.files.load(study.TRACE)
    for name, layout, receiver, market, slots, cohorts, _ in study.prior.methods.prior.prior.panel_data(cfg, assets):
        hashed_batches = sorted(range(len(market)),
                                key=lambda i: study.files.sha(f'{cfg["seed"]}/release/{layout}/{market[i].authority}'.encode()))
        board = {}
        for i, case in enumerate(market):
            if not study.prior.methods.prior.forecast(case, registry)[0]:
                continue
            pair = study.prior.new_pair(receiver, slots[i], cohorts)
            shadow = study.prior.methods.prior.make_reader(receiver.batches[i])
            scope = (name, layout, case.day, case.authority)
            read = recon.canonical_reader(receiver.batches[i], scope)
            oracle = {}
            try:
                planner = recon.joint.Planner(pair, price, cfg["quote_price"], cfg["cap"], "menu", 1, cfg["seed"] + i)
                for frac, kind in product(FRACTIONS, ("job", "edition")):
                    if kind == "job":
                        allowed = held_contracts((layout, case.authority), len(slots[i]), frac, cfg["seed"])
                    else:
                        allowed = (range(len(slots[i])) if i in hashed_batches[:round(frac * len(market))] else ())
                    compiler = PartialCompiler(pair, cfg["receipt_ticks"], allowed)
                    key = f"{kind}/{round(frac * 100)}%"
                    stats = board.setdefault(key, Counter())
                    try:
                        for actual in truth.values():
                            def buy(quote):
                                return actual.fee(quote.delay)
                            output = recon.execute(planner, compiler, planner.new(registry), shadow, buy, read,
                                                   scope, cfg["cap"], price_ticks, cfg["clock"], "reconstruct",
                                                   cfg["seed"] + i)
                            scored = study.prior.scorecase(case, actual, output)
                            count = study.verify_transitions(pair, shadow, output, oracle)
                            stats.update(entries=1, net=scored["net"], paid=scored["paid"], help=int(scored["accept"]),
                                         wrong=int(scored["accept"] and scored["gain"] < 0), reconstructed=count,
                                         eligible_slots=len(slots[i]), covered_slots=len(allowed))
                    finally:
                        compiler.close()
            finally:
                pair.close()
        edition_admission(cfg, truth, market, hashed_batches, name, layout, price, frozen, board)
        for key, point in board.items():
            totals.setdefault(key, Counter()).update(point)
        by_profile[f"{name}/{layout}"] = {key: dict(value) for key, value in board.items()}
    return dict(totals={key: dict(v) for key, v in totals.items()}, profiles=by_profile,
                source=study.files.sha(study.SEAL.read_bytes()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    result = replay()
    if args.record:
        study.record(OUT, result)
    elif result != study.files.load(OUT):
        raise ValueError("Receipt-availability test did not reproduce")
    print(result["totals"])
