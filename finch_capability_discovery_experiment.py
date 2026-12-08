"""Compare paid discovery, passive business evidence, and unsafe scope guessing."""

import argparse
from collections import Counter
from fractions import Fraction
from itertools import product
import json
from pathlib import Path

import finch_capability_discovery as learner
import finch_negative_capability_experiment as base

study, r = base.study, base.r
RESULTS = study.study.RESULTS
SPEC = study.DATA / "finch_capability_discovery_protocol.json"
NATIVE = RESULTS / "finch_discovery_native_probe.json"
REPORT = RESULTS / "finch_capability_discovery_summary.json"
TRACES = RESULTS / "finch_capability_discovery_traces.json"
SEAL = RESULTS / "finch_capability_discovery_sha256.json"


def prepare():
    if study.load(base.SEAL) != base.hashes():
        raise ValueError("The registered negative capability source changed")
    protocol, native, probes = study.load(SPEC), study.load(NATIVE), study.load(base.NATIVE)
    handle = native["probes"]
    if (native["engine"] != probes["calc"]["version"]
            or any(not n["filename_shape"] or any(n["errors"]) for n in handle.values())):
        raise ValueError("The native Calc location and layout fixture changed")
    old, versions, _, held = study.data()
    if old["source_revision"] != "FinWorkBench/Finch 530700c":
        raise ValueError("The workbook source is not the calibrated revision")
    native_layout = {int(row["sheet"]): row["sheet"] for row in handle.values()}
    native_system = handle["source_one"]["system"]
    hf_system = probes["hyperformula"]["outputs"]["system_metadata"]
    families = protocol["families"]
    truth_profiles = {}
    for case in old["holdout_cases"]:
        tables = {name: [] for name in (*protocol["registered_profiles"], "split_sheet", "split_info")}
        for raw in (row for row in held if row["case"] == case):
            xl = {**raw["answers"]["calc"], "system_metadata": native_system}
            hf = {**raw["answers"]["hyperformula"], "system_metadata": hf_system}
            current = {"calc_xlsx": xl, "hyperformula": hf,
                       "calc_native": dict(xl, sheet_here=native_layout[raw["context"]["sheet_order"]]),
                       "split_sheet": dict(hf, sheet_here=xl["sheet_here"]),
                       "split_info": dict(hf, system_metadata=native_system)}
            for name, row in current.items():
                tables[name].append({family: row[family] for family in families})
        truth_profiles[case] = tables
    signatures = {profile: {family: learner.status(answer) for family, answer in table[0].items()}
                  for profile, table in next(iter(truth_profiles.values())).items()}
    for tables in truth_profiles.values():
        for profile, rows in tables.items():
            if any({k: learner.status(value) for k, value in scope.items()} != signatures[profile] for scope in rows):
                raise ValueError("The cohort did not have a consistent family-level support class")
    return protocol, versions, signatures, truth_profiles


def play(tag, full_signatures, known, demands, profiles, corpus, price, spec, mode, *, weights=None,
         pin=True, timeout=False, unsafe=False, admission=()):
    priors = dict(zip(known, weights if weights is not None else (1,) * len(known), strict=True))
    registered = {name: full_signatures[name] for name in known}
    direct = mode in ("direct", "direct_optimal")
    source = learner.Provider(tag, full_signatures, demands, profiles, corpus,
                              {"probe": spec["probe_price"], "bundle": price}, registered=registered, pin="stable" if pin and direct else pin, timeout=timeout)
    planner = learner.DiagnosticPlan(registered, demands, priors,
                                     price, spec["probe_price"], minimax=mode == "robust", direct=direct)
    budget = spec["maximum_probes_per_lease"]
    out, actions = learner.run(source, planner, budget, mode=mode, unsafe_unpinned=unsafe, admission=admission)
    if pin and mode in ("optimal", "robust", "direct_optimal") and not timeout and not admission and all(p in known for p in profiles):
        bound, _ = planner.optimum(0, known, budget)
    else:
        bound = None
    return out, actions, bound


def demands(layout, horizon):
    return tuple(tuple(layout[i % len(layout)].split("+")) for i in range(horizon))


def matrix(spec, all_signatures, values):
    known = tuple(spec["registered_profiles"])
    styles = ("fresh", "passive", "eager", "optimal", "robust", "direct", "direct_optimal")
    summary, traces = {}, {}
    for prior, weights in spec["priors"].items():
        prices = spec["bundle_prices"]
        for (name, layout), scans, price in product(spec["workloads"].items(), spec["horizons"], prices):
            group = demands(layout, scans)
            case_label = f"{prior}/{name}/{scans}/{price}"
            metrics = {mode: Counter() for mode in styles}
            weighted = Counter()
            exact, exact_direct = Fraction(0), Fraction(0)
            for case, corpus in values.items():
                adversary = []
                for profile, weight in zip(known, weights, strict=True):
                    label = f"{case_label}/{case}/{profile}"
                    for mode in styles:
                        out, actions, bound = play(label, all_signatures, known, group, (profile,) * scans,
                                                   corpus, price, spec, mode, weights=weights)
                        if out["wrong"]:
                            raise ValueError("A registered stable profile was incorrectly suppressed")
                        metrics[mode].update(episodes=1, **out)
                        weighted[mode] += weight * out["total_cost"]
                        if mode == "optimal" and bound is not None:
                            exact += weight * bound
                        if mode == "direct_optimal" and bound is not None:
                            exact_direct += weight * bound
                        if mode == "robust":
                            adversary.append((out["total_cost"], bound))
                        if case == next(iter(values)) and scans == 4 and price == 4 and prior == "nominal":
                            traces[f"{name}/{profile}/{mode}"] = actions
                if max(cost for cost, _ in adversary) != adversary[0][1]:
                    raise ValueError("The minimax forecast disagrees with the worst measured profile")
            if (weighted["optimal"] != exact or weighted["optimal"] > weighted["passive"]
                    or weighted["direct_optimal"] != exact_direct or weighted["direct_optimal"] > weighted["direct"]):
                raise ValueError("The dynamic program forecast disagrees with actual profile execution costs")
            summary[case_label] = {mode: dict(cases, prior_expected_cost=weighted[mode] / (len(values) * sum(weights)))
                                   for mode, cases in metrics.items()}
    return summary, traces


def adversarial(spec, all_signatures, values):
    known = tuple(spec["registered_profiles"])
    buckets = {}
    traces = {}

    def compare(name, group, worlds, modes, *, price=4):
        high = len(group)
        prices = buckets.setdefault(name, {})
        for case, corpus in values.items():
            for label, settings in modes.items():
                cfg = {"mode": "optimal", "pin": True, "unsafe": False, "admission": (), "timeout": False}
                cfg.update(settings)
                out, used, _ = play(f"{name}/{case}/{label}", all_signatures, known, group, worlds(high),
                                    corpus, price, spec, **cfg)
                prices.setdefault(label, Counter()).update(leases=1, **out)
                if case == next(iter(values)):
                    traces[f"{name}/{label}"] = used

    for op, leader in (("sheet_here", "calc_xlsx"), ("filename", "hyperformula")):
        compare("no_pin/" + op, ((op,),) * 8, lambda n: (leader,) * 2 + ("calc_native",) * (n - 2),
                {"guarded": {"pin": False}, "unchecked_reuse": {"pin": False, "unsafe": True, "mode": "passive"}})
    compare("timeouts", demands(spec["workloads"]["staggered"], 8), lambda n: ("hyperformula",) * n,
            {"paid_retry": {"timeout": True}, "clean": {}, "always_fresh": {"timeout": True, "mode": "fresh"}})
    compare("omitted_profile", (("system_metadata",),) * 8, lambda n: ("split_info",) * n,
            {"unchecked_membership": {"admission": ("filename",)},
             "challenge_target": {"admission": ("filename", "system_metadata")},
             "challenge_irrelevant": {"admission": ("filename", "sheet_here")},
             "direct_witnesses": {"mode": "direct_optimal", "admission": ("filename",)},
             "no_membership": {"pin": False}})
    compare("discordant_profile", demands(spec["workloads"]["staggered"], 8), lambda n: ("split_sheet",) * n,
            {"contradiction_guard": {"mode": "passive"}, "targeted_admission": {"admission": ("sheet_here", "filename")}})
    return buckets, traces


def measure():
    protocol, engines, signature, truth = prepare()
    table, logs = matrix(protocol, signature, truth)
    cases, events = adversarial(protocol, signature, truth)
    return dict(engines=engines, profiles=signature, matrix=table, stress=cases,
                holdout_workbooks=len(truth)), dict(illustrative=logs, adversarial=events)


def hashes():
    files = (SPEC, NATIVE, REPORT, TRACES, base.SEAL, Path(__file__), Path(learner.__file__),
             study.study.ROOT / "finch_discovery_engine_probe.py")
    return {str(p.relative_to(study.study.ROOT)): r.commitment(p.read_text()) for p in files}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--record", action="store_true")
    modes.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    result, trace = json.loads(json.dumps(measure()))
    if args.record:
        study.study.save(REPORT, result)
        study.study.save(TRACES, trace)
        study.study.save(SEAL, hashes())
    elif not args.pilot and (study.load(SEAL) != hashes() or (result, trace) != (study.load(REPORT), study.load(TRACES))):
        raise ValueError("The FINCH capability discovery experiment changed")
    for key in ("nominal/single_sheet/4/4", "nominal/staggered/8/4", "nominal/mandatory_control/8/4",
                "nominal/single_sheet/1/1"):
        print(key, {mode: v["prior_expected_cost"] for mode, v in result["matrix"][key].items()})
    for key, table in result["stress"].items():
        print(key, {k: (v["wrong"], v["total_cost"], v["lease_conflicts"]) for k, v in table.items()})
