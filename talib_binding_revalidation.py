"""Falsify a cached setter regime with observations that preserve the final request."""

import json
from collections import Counter

import talib_state_replay as native
from native_route_bench import OUT as RESULTS
from talib_state_agent import visible

OUT = RESULTS / "talib_binding_revalidation.json"
PRIOR_VERSION = "0.6.8"
REQUESTED = ("RSI", "PLUS_DM", "NATR")
DIAGNOSTIC = {
    "target_only": ("support", 1),
    "paired_support": ("support", 2),
    "paired_latest": ("latest", 2),
}


def fingerprint(cold, delivered, targets, view):
    return tuple(
        visible(delivered[target], view) != visible(cold[target], view)
        for target in targets
    )


def supported_destinations(outcome, predictions):
    return [name for name, expected in predictions.items() if expected == outcome]


def run():
    archive = json.loads(native.OUT.read_text())
    prior_revision = archive[PRIOR_VERSION]
    previous = prior_revision["training"]["AAPL"]
    records = []
    for version, report in archive.items():
        for instrument, held in report["training"].items():
            if instrument == "AAPL":
                continue
            for requested in REQUESTED:
                previous_result = previous["public"][requested]
                old_destination = next(iter(previous_result["state"]))
                if old_destination == requested:
                    raise ValueError(
                        f"The historical comparison has no redirect for {requested}"
                    )
                world_setters = {"upstream": requested, "controlled_redirect": "EMA"}
                for world, effective_setter in world_setters.items():
                    actual = held["public"][effective_setter]
                    destination = next(iter(actual["state"]))
                    for method, (view, budget) in DIAGNOSTIC.items():
                        targets = (requested, old_destination)[:budget]
                        observed = fingerprint(
                            held["cold"], actual["results"], targets, view
                        )
                        possible = {
                            requested: fingerprint(
                                previous["cold"],
                                previous["canonical"][requested],
                                targets,
                                view,
                            ),
                            old_destination: fingerprint(
                                previous["cold"],
                                previous_result["results"],
                                targets,
                                view,
                            ),
                        }
                        available = supported_destinations(observed, possible)
                        verdict = available[0] if len(available) == 1 else None
                        records.append(
                            {
                                "version": version,
                                "instrument": instrument,
                                "requested": requested,
                                "world": world,
                                "method": method,
                                "targets": targets,
                                "observed": observed,
                                "hypotheses": possible,
                                "admissible": available,
                                "verdict": verdict,
                                "actual_destination": destination,
                            }
                        )
    summary = {}
    for record in records:
        key = f"{record['world']}/{record['method']}"
        verdict = record["verdict"]
        actual_destination = record["actual_destination"]
        summary.setdefault(key, Counter()).update(
            cases=1,
            probes=len(record["targets"]),
            declared=verdict is not None,
            correct=verdict == actual_destination,
            false_declaration=verdict is not None and verdict != actual_destination,
            withheld=verdict is None,
        )
    result = {"summary": summary, "tracks": records}
    OUT.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n")
    print(f"{len(records)} real or controlled setter revalidation tracks", flush=True)
    return result


if __name__ == "__main__":
    run()
