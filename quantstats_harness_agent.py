"""Discover whether to edit financial payload handling or persistent session state."""

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from threading import Lock

import quantstats_replay as native
from campus_api import Campus, FLASH
from native_route_bench import OUT as RESULTS
from scope_evidence_discovery import decode_payload
from scope_experiment import FlashBank

OUT = RESULTS / "quantstats_harness_agent.json"
ARCHIVE = RESULTS / "quantstats_harness_responses.jsonl"
BUDGET = 2
EDITS = {
    "drawdown": {"normalize_level", "drop_missing"},
    "volatility": {"isolate_history"},
}
SEEDS = {
    "drawdown": [{"target": {"scale": 0.001}}, {"target": {"omit": [2]}}],
    "volatility": [{"target": {"shape": "table"}}, {"before": [{"shape": "table"}]}],
}


def clean_observation(package, metric, rows, request):
    result = native.replay(package, metric, rows, request)
    diagnostic = dict(result)
    diagnostic["value"] = (
        round(result["value"], 8)
        if result["kind"] == "number"
        else {key: round(value, 8) for key, value in result["value"].items()}
    )
    return {"request": request, "response": diagnostic}


def prompt_state(metric, rows, observed):
    return {
        "metric": metric,
        "observations_by_position": [
            [i, date, round(value, 8)] for i, (date, value) in enumerate(rows)
        ],
        "replays": observed,
    }


def probe_prompt(metric, rows, observed, method, remaining):
    prompt = (
        "You maintain a client of a deployed black-box financial analytics service. "
        "This episode concerns one operation. Drawdown is the worst decline from a peak of "
        "the observed price path. Volatility is the nonannualized sample standard deviation "
        "of typed daily decimal returns. A vector call should produce a number and a table "
        "volatility call should produce a column-labeled result. "
        "Design a test to learn what input or execution context causes the service to violate "
        "its contract. You can request one target call. For any call, the optional inputs are "
        'shape ("vector" or "table"), scale (positive multiplier), and omit (up to two '
        "positions whose values are absent, with timestamps preserved). Changes are relative "
        "to the same listed observations. For drawdown the shape remains vector. "
    )
    if method == "model_target":
        prompt += 'The experiment always runs the target in a clean session. The "before" list must be empty. '
    else:
        prompt += (
            'The "before" list may contain at most one call of the same '
            "operation to execute in the same session immediately before the measured target. "
            "The preceding call is not measured. Each experiment starts in a clean session. "
        )
    if method == "model_one_change":
        prompt += (
            "Make a one-factor intervention relative to the first replay. "
            "Either change one target field with no preceding call, or add a preceding "
            "call while keeping the measured target precisely as in the first replay. "
        )
    prompt += (
        'Return only a JSON object, for example {"target":{"scale":2},"before":[]}. '
        'Use only the keys "shape", "scale", and "omit" inside a call, with no operation name. '
        "Use the remaining attempts to test different requests.\n"
    )
    state = prompt_state(metric, rows, observed) | {"remaining_replays": remaining}
    return prompt + json.dumps(state, sort_keys=True)


def edit_prompt(metric, rows, observed, paired=False, contract_bound=False):
    prompt = (
        "Using the recorded experiments, choose the client changes required for this metric. "
        "Available changes are normalize_level (represent a typed price path with initial "
        "observed level 100), drop_missing (send only observed prices in order), and "
        "isolate_history (run the measured target in an independent worker). "
        'Return only {"edits":[...]} with those names. Recommend only changes warranted '
        "by the observed behavior.\n"
    )
    state = prompt_state(metric, rows, observed)
    if contract_bound:
        state["caller_contract"] = {
            "drawdown": "worst relative decline from a peak of the observed typed price path",
            "volatility": "sample standard deviation of decimal returns; a vector target must "
            "return a number and a table target must return column-labeled values",
        }[metric]
    if paired:
        groups = {}
        for item in state.pop("replays"):
            target = item["request"]["target"]
            key = json.dumps(target, sort_keys=True)
            group = groups.setdefault(key, {"target": target, "executions": []})
            group["executions"].append(
                {"before": item["request"]["before"], "response": item["response"]}
            )
        state["replays_grouped_by_identical_target"] = list(groups.values())
    return prompt + json.dumps(state, sort_keys=True)


def get_answer(bank, prompt, bills):
    response = bank.get(prompt)
    bills.append(response["billing_id"])
    return decode_payload(response["text"])


def locate(package, metric, rows, request):
    observed = clean_observation(package, metric, rows, request)
    confirmed = native.classify(package, metric, rows, request)
    return observed, confirmed


def one_change(request):
    changes = sum(
        request["target"][key] != value for key, value in native.DEFAULT.items()
    )
    return changes + len(request["before"]) == 1


def episode(package, metric, rows, method, bank, session_lock):
    with session_lock:
        observed = [
            clean_observation(package, metric, rows, native.accept({}, len(rows)))
        ]
    bills, trials = [], []
    discoveries = set()
    if method != "model_blind":
        for step in range(BUDGET):
            if method in (
                "fixed",
                "model_assigned",
                "model_paired_view",
                "model_contract",
                "model_paired_contract",
            ):
                proposal = SEEDS[metric][step]
            else:
                proposal = get_answer(
                    bank,
                    probe_prompt(metric, rows, observed, method, BUDGET - step),
                    bills,
                )
            request = native.accept(proposal, len(rows))
            if (
                request is None
                or (method == "model_target" and request["before"])
                or (method == "model_one_change" and not one_change(request))
                or any(item["request"] == request for item in observed)
                or (metric == "drawdown" and request["target"]["shape"] != "vector")
            ):
                trials.append({"proposal": proposal, "accepted": False})
                continue
            with session_lock:
                feedback, checked = locate(package, metric, rows, request)
            observed.append(feedback)
            discoveries.update(checked)
            trials.append(
                {"proposal": proposal, "accepted": True, "confirmed": checked}
            )
    offered = set(discoveries)
    if method.startswith("model_"):
        final = get_answer(
            bank,
            edit_prompt(
                metric,
                rows,
                observed,
                paired=method in ("model_paired_view", "model_paired_contract"),
                contract_bound=method in ("model_contract", "model_paired_contract"),
            ),
            bills,
        )
        supplied = final.get("edits")
        offered = (
            {x for x in supplied if isinstance(x, str) and x in EDITS[metric]}
            if isinstance(supplied, list)
            else set()
        )
    return {
        "observations": observed,
        "trials": trials,
        "bills": bills,
        "discovered": sorted(discoveries),
        "offered": sorted(offered),
        "guarded": sorted(offered & discoveries),
    }


def summarize(tracks):
    summary = {}
    for track in tracks:
        key = "/".join((track["version"], track["metric"], track["method"]))
        counts = summary.setdefault(key, Counter())
        counts.update(
            trajectories=1,
            accepted_probes=sum(t["accepted"] for t in track["trials"]),
            prior_calls=sum(
                len(item["request"]["before"]) for item in track["observations"]
            ),
            model_steps=len(track["bills"]),
            discovered=len(track["discovered"]),
            proposed=len(track["offered"]),
            unsupported=len(set(track["offered"]) - set(track["discovered"])),
            guarded=len(track["guarded"]),
        )
        for mode, results in track["holdout"].items():
            counts.update({f"{mode}_{key}": value for key, value in results.items()})
    return summary


def run(live=False):
    bank = FlashBank(
        Campus(FLASH) if live else None,
        cache_path=ARCHIVE,
        label="quantstats_context_discovery",
        ordinary_limit=220,
    )
    warm = list(native.calibrations())
    held = list(native.deployment_windows())
    tracks = []
    for version in native.VERSIONS:
        with native.upstream(version) as package:
            scores = {}
            calls = []
            session_lock = Lock()
            with ThreadPoolExecutor(max_workers=6) as pool:
                for metric in native.METRICS:
                    for name, basic in warm:
                        rows = (
                            native.returns(basic) if metric == "volatility" else basic
                        )
                        for method in (
                            "fixed",
                            "model_full",
                            "model_target",
                            "model_one_change",
                            "model_assigned",
                            "model_paired_view",
                            "model_contract",
                            "model_paired_contract",
                            "model_blind",
                        ):
                            task = pool.submit(
                                episode,
                                package,
                                metric,
                                rows,
                                method,
                                bank,
                                session_lock,
                            )
                            calls.append((metric, name, method, task))
            for metric, name, method, task in calls:
                trace = task.result()
                holdout = {}
                for mode in ("offered", "guarded", "discovered"):
                    key = metric, frozenset(trace[mode])
                    if key not in scores:
                        scores[key] = native.score(package, metric, held, key[1])
                    holdout[mode] = scores[key]
                tracks.append(
                    {
                        "version": version,
                        "metric": metric,
                        "archive": name,
                        "method": method,
                        "holdout": holdout,
                        **trace,
                    }
                )
    value = {
        "model": FLASH,
        "unique_model_responses": len(
            {identifier for track in tracks for identifier in track["bills"]}
        ),
        "summary": summarize(tracks),
        "tracks": tracks,
    }
    OUT.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")
    print(f"{len(tracks)} state and input discovery trajectories", flush=True)
    return value


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    run(live=parser.parse_args().live)
