"""Compare causal memory policies on two chronological macroeconomic revision streams."""

import math
import random
from collections import Counter, defaultdict
from dataclasses import asdict
from functools import partial

import quantlib_calendar_data as files
import receipt_breadth_data as data
import receipt_breadth_model as model
import receipt_forgetting as fit
import receipt_stream_bench as prior
import receipt_stream_search as search

OUT = model.FROZEN.parent / "receipt_forgetting_benchmark.json"
STEPS = model.FROZEN.parent / "receipt_forgetting_steps.json.gz"
FIXED = {"no_forgetting": 0.0, "slow": 1 / 32, "fast": 1 / 4, "full_reset": 1.0}
HARD = {"reset": 0, "rolling4": 4, "retain": -1, "oracle": 0}
DYNAMIC = {"hazard_mixture": 0, "hazard_switching": fit.SWITCH}
REGIMES = (
    "stationary",
    "switch",
    "shuffled",
    *[f"p{d}-seed{s}" for d in (8, 2) for s in range(4)],
)


def assignments(n, width, regime, group):
    if regime in ("stationary", "switch", "shuffled"):
        return prior.assignments(n, width, regime, group)
    denominator, seed = map(int, regime[1:].split("-seed"))
    rng = random.Random(f"receipt-breadth/{group}/{denominator}/{seed}")
    offset = 0
    schedule = []
    for t in range(n):
        if t and width > 1 and rng.random() < 1 / denominator:
            offset = (offset + rng.randrange(1, width)) % width
        schedule.append([(i + offset) % width for i in range(width)])
    return schedule


def build_tracker(method, size):
    if method in HARD:
        return search.Memory(size, HARD[method])
    if method in FIXED:
        return fit.HazardTracker(size, (FIXED[method],))
    return fit.HazardTracker(size, switch=DYNAMIC[method])


def run_package(eps, names, schedule, package, method, keep_trace):
    tracker = build_tracker(method, len(eps[0].gram))
    result = Counter()
    detailed = []
    for t, ep in enumerate(eps):
        hidden = names[schedule[t][package]]
        words = ep.hidden[hidden]
        possible = any(ep.opposite[i] and w == words[0] for i, w in enumerate(words))
        if method in HARD:
            found, trace, err = search.decide(
                ep,
                tracker,
                words,
                "tokens",
                2,
                "oracle" if method == "oracle" else "hits",
            )
            if err:
                raise ValueError("Invalid baseline action")
        else:
            found, trace = fit.play(ep, tracker, fit.responder(words))
        if found:
            a = trace[-1][0]
            if not (
                possible
                and ep.opposite[a]
                and words[a] == words[0]
                and ep.case.valid(ep.options[a - 1].rows, True)
            ):
                raise ValueError("Unverified writer certificate")
        result.update(
            releases=1,
            reachable=possible,
            certified=found,
            calls=len(trace),
            writer_switches=t > 0 and schedule[t - 1][package] != schedule[t][package],
        )
        if keep_trace:
            detailed.append(
                [
                    hidden,
                    int(possible),
                    int(found),
                    [[int(a), int(v), round(float(p), 8)] for a, v, p in trace],
                ]
            )
    bound = None
    if method not in HARD:
        result["predictive_log_loss"] = float(tracker.loss)
        if method in DYNAMIC:
            static_gap = tracker.loss - min(tracker.expert_loss)
            path_gap = tracker.loss - min(tracker.best_switch_path)
            checked = path_gap if method == "hazard_switching" else static_gap
            if checked > math.log(len(fit.HAZARDS)) + 1e-8:
                raise ValueError("Same-trajectory mixture likelihood bound failed")
            bound = {
                "mixture_loss": round(float(tracker.loss), 8),
                "shadow_losses": [round(float(v), 8) for v in tracker.expert_loss],
                "best_penalized_path": round(float(min(tracker.best_switch_path)), 8),
                "gap": round(float(checked), 8),
                "final_hazard_mass": [round(float(v), 8) for v in tracker.weights],
            }
    return result, detailed, bound


def run():
    frozen = files.load(model.FROZEN)
    if frozen["protocol_sha256"] != files.sha(data.PROTOCOL.read_bytes()):
        raise ValueError("Frozen breadth model protocol mismatch")
    streams, metadata = data.source()
    programs = {f"flash/{k}": v for k, v in frozen["writers"].items()}
    unique = {}
    for label, program in programs.items():
        unique.setdefault(program["write_sql"], label)
    methods = (*HARD, *FIXED, *DYNAMIC)
    totals = defaultdict(Counter)
    by_source = defaultdict(lambda: defaultdict(Counter))
    deployments = defaultdict(Counter)
    bounds = {}
    traces = {}
    observations = {}
    for group, stream in streams.items():
        eps = [fit.Episode(case, opts, programs) for case, opts in stream]
        observations[group] = [
            dict(
                query=asdict(ep.case),
                probes=len(ep.options),
                opposite=int(ep.opposite.sum()),
            )
            for ep in eps
        ]
        for ep in eps:
            for label, dep in ep.deployed.items():
                deployments[label].update(dep)
                deployments[label].update(
                    explicit_rereads=dep["rereads"] and not dep["errors"],
                    correct_direct=not (
                        dep["errors"] or dep["rereads"] or dep["wrong"]
                    ),
                )
        valid = [n for n in unique.values() if all(n in ep.hidden for ep in eps)]
        rosters = {
            "realizable": [fit.name(h) for h in fit.controlled()],
            "challenge": list(fit.CHALLENGE),
        }
        if valid:
            rosters["model_writers"] = valid
        for kind, names in rosters.items():
            for regime in REGIMES:
                schedule = assignments(len(eps), len(names), regime, group + "/" + kind)
                for method in methods:
                    key = f"{kind}/{regime}/{method}"
                    trace_key = f"{group}/{key}"
                    keep_trace = method in DYNAMIC and regime in REGIMES[:3]
                    run_one = partial(
                        run_package,
                        eps,
                        names,
                        schedule,
                        method=method,
                        keep_trace=keep_trace,
                    )
                    for pkg in range(len(names)):
                        counts, steps, bound = run_one(pkg)
                        totals[key].update(counts)
                        by_source[key][group].update(counts)
                        if bound is not None:
                            bounds.setdefault(trace_key, []).append(bound)
                        if keep_trace:
                            traces.setdefault(trace_key, []).append(steps)
            print("Breadth receiver", group, kind, len(eps), "vintages", flush=True)
    for key, record in totals.items():
        kind, regime, method = key.split("/")
        reference = totals[f"{kind}/stationary/oracle"]
        if (
            record["reachable"] != reference["reachable"]
            or record["certified"] > record["reachable"]
        ):
            raise ValueError("Comparable regimes must have equal attainable targets")
        if method == "oracle" and record["certified"] != record["reachable"]:
            raise ValueError("Oracle missed a reachable certificate")
    for counts in [
        *totals.values(),
        *[v for group in by_source.values() for v in group.values()],
    ]:
        if "predictive_log_loss" in counts:
            counts["predictive_log_loss"] = round(counts["predictive_log_loss"], 8)
    files.save(STEPS, traces)
    files.save(
        OUT,
        dict(
            source=metadata,
            episodes=observations,
            methods=totals,
            by_source=by_source,
            deployment=deployments,
            writer_sql_representatives=list(unique.values()),
            hazards=fit.HAZARDS,
            noise=fit.NOISE,
            expert_switch_rate=fit.SWITCH,
            grammar_size=len(fit.programs()),
            bounds=bounds,
            trace_sha256=files.sha(STEPS.read_bytes()),
            frozen_sha256=files.sha(model.FROZEN.read_bytes()),
        ),
    )
    for regime in REGIMES[:3]:
        print(
            regime,
            {m: totals[f"realizable/{regime}/{m}"]["certified"] for m in methods},
            flush=True,
        )


if __name__ == "__main__":
    run()
