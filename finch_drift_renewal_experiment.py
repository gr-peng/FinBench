"""Replay silent backend switches using measured FINCH support signatures."""

import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path

import finch_capability_discovery_experiment as history
import finch_drift_renewal as engine


study = history.study.study
SPEC = history.study.DATA / "finch_drift_renewal_protocol.json"
REPORT = history.RESULTS / "finch_drift_renewal_summary.json"
TRACES = history.RESULTS / "finch_drift_renewal_traces.json"
SEAL = history.RESULTS / "finch_drift_renewal_sha256.json"


def facts():
    if history.study.load(history.SEAL) != history.hashes():
        raise ValueError("The FINCH support discovery benchmark changed")
    config = history.study.load(SPEC)
    _, editions, signatures, recorded = history.prepare()
    width = config["workbook_views"]
    corpus = {key: {world: tuple(rows[i % len(rows)] for i in range(width))
                    for world, rows in values.items()} for key, values in recorded.items()}
    return config, editions, signatures, corpus


def expand(events, width):
    if events[0][0] != 0 or any(a[0] >= b[0] for a, b in zip(events, events[1:])):
        raise ValueError("Silent profiles must form an ordered, complete view schedule")
    return tuple(next(world for start, world in reversed(events) if start <= i) for i in range(width))


def group(layout, width):
    return tuple(tuple(layout[i % len(layout)]) for i in range(width))


def run_case(tag, signatures, groups, world, corpus, bundle, addon, config, kind, cap):
    real = engine.Provider(tag, signatures, groups, world, corpus, bundle, config["prices"]["point"], addon)
    return engine.run(real, kind=kind, cap=cap, cadence=config["periodic_cadence"],
                      lookahead=config["lookahead"], opening="cold")


def report_table(config, signatures, corpus):
    table, examples = {}, {}
    width = config["workbook_views"]
    rows = tuple(config["workloads"].items())
    epochs = tuple(config["schedules"].items())
    modes = [(m, None) for m in ("fresh", "sticky", "periodic", "last_reply", "rotating_probe")]
    modes.extend((policy, limit) for policy, limit in product(("global_exposure", "directional", "piggyback"), config["caps"]))
    for (name, groups), (shift, events), price, addon in product(rows, epochs, config["prices"]["bundle"],
                                                                 config["prices"]["attachment"]):
        tag = f"{name}/{shift}/{price}/{addon}"
        demand = group(groups, width)
        truth = expand(events, width)
        scores = {}
        for kind, cap in modes:
            label = kind if cap is None else f"{kind}/{cap}"
            aggregate, worst = Counter(), Counter()
            for case, values in corpus.items():
                key = f"{tag}/{label}/{case}"
                out, trace = run_case(key, signatures, demand, truth, values, price, addon, config, kind, cap)
                if out.get("wrong", 0) and kind == "fresh":
                    raise ValueError("A paid workflow reply does not match the archived engine result")
                caps = ("worst_spell", "worst_suppressed_spell")
                for field in caps:
                    worst[field] = max(worst[field], out[field])
                aggregate.update(workbooks=1, **{k: v for k, v in out.items() if k not in caps})
                if (case == next(iter(corpus)) and price == 4 and addon == 0
                        and shift in ("same_engine_switch", "alternating_short_spells", "split_composite")
                        and name in ("ordinary_blind", "burst", "mixed_scope")
                        and label in ("sticky", "last_reply", "directional/2", "piggyback/2")):
                    examples[f"{tag}/{label}"] = trace
            scores[label] = dict(aggregate, **worst)
        table[tag] = scores
    return table, examples


def exhaustive(config, signatures, corpus):
    """Check all short adversarial schedules in the three real engine profiles."""
    worlds = ("calc_xlsx", "calc_native", "hyperformula")
    demand = (("sheet_here",), ("row_here", "system_metadata"), ("sheet_here", "sheet_here"),
              ("filename", "system_metadata"), ("sheet_here",))
    local = dict(config, lookahead=3)
    stats = {}
    for policy, bound in product(("directional", "piggyback"), (0, 1, 2)):
        result = Counter()
        for actual in product(worlds, repeat=len(demand)):
            out, _ = run_case(f"exhaustive/{actual}", signatures, demand, actual, corpus,
                              4, 0, local, policy, bound)
            result.update(sequences=1, wrong=out.get("wrong", 0))
            result["maximum_spell"] = max(result["maximum_spell"], out["worst_spell"])
            result["maximum_overall"] = max(result["maximum_overall"], out.get("wrong", 0))
        stats[f"{policy}/{bound}"] = result
    return stats


def measure():
    config, editions, signatures, corpus = facts()
    table, samples = report_table(config, signatures, corpus)
    full = exhaustive(config, signatures, next(iter(corpus.values())))
    return dict(editions=editions, conditions=table, exhaustive=full, workbooks=len(corpus)), samples


def hashes():
    files = (SPEC, REPORT, TRACES, history.SEAL, Path(__file__), Path(engine.__file__))
    return {str(p.relative_to(study.ROOT)): engine.r.commitment(p.read_text()) for p in files}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    switches = parser.add_mutually_exclusive_group()
    switches.add_argument("--record", action="store_true")
    switches.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    result, samples = json.loads(json.dumps(measure()))
    if args.record:
        study.save(REPORT, result)
        study.save(TRACES, samples)
        study.save(SEAL, hashes())
    elif not args.pilot and (history.study.load(SEAL) != hashes()
                             or (result, samples) != (history.study.load(REPORT), history.study.load(TRACES))):
        raise ValueError("The registered drift renewal evaluation changed")
    tab = result["conditions"]
    for k in ("ordinary_blind/same_engine_switch/4/0", "burst/same_engine_switch/4/0",
              "mixed_scope/split_composite/4/0", "ordinary_blind/calc_stable/4/0"):
        print(k, {m: (tab[k][m]["ticks"], tab[k][m].get("wrong", 0), tab[k][m]["worst_spell"])
                  for m in ("fresh", "sticky", "periodic", "rotating_probe", "last_reply", "global_exposure/2", "directional/2", "piggyback/2")})
    print(result["exhaustive"])
