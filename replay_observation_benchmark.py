"""Replay the observation-policy experiments from archived model responses and public data."""

import argparse
import json
from pathlib import Path

import quantlib_calendar_data as files
import quantlib_observer_design as design
import quantlib_observer_induction as induction
import quantlib_observer_transfer as calendar
import rank_evidence_bounds as bounds
import rank_minimal_witness as witnesses
import rank_observer_repair as repair
import rank_observer_transfer as ranks
import rank_selective_agent as selective
import rank_transfer_data as data
import rank_world_induction as worlds
import rank_world_robustness as robustness
import timezone_capability_repair as timezone_repair
import timezone_observer as timezone

BASE = Path(__file__).resolve().parent
DIGESTS = calendar.OUT.parent / "observation_replay_sha256.json"
ARTIFACTS = (
    files.DEV,
    files.PANEL,
    files.MUTATIONS,
    calendar.FROZEN,
    calendar.OUT,
    induction.FROZEN,
    induction.OUT,
    design.FROZEN,
    design.OUT,
    data.SOURCE,
    data.DEV,
    ranks.FROZEN,
    ranks.OUT,
    repair.FROZEN,
    repair.OUT,
    bounds.OUT,
    selective.FROZEN,
    selective.LARGE_FROZEN,
    selective.OUT,
    worlds.FROZEN,
    worlds.OUT,
    robustness.FROZEN,
    robustness.OUT,
    witnesses.OUT,
    timezone.ZONES,
    timezone.FROZEN,
    timezone_repair.FROZEN,
    timezone.OUT,
)


def fingerprints():
    return {str(p.relative_to(BASE)): files.sha(p.read_bytes()) for p in ARTIFACTS}


def run(rebuild_native=False):
    if rebuild_native:
        files.save(files.DEV, files.native_worker(files.SPEC["releases"][0], "dev"))
        files.save(data.SOURCE, files.native_worker("1.38", "rank"))
    calendar.freeze()
    if rebuild_native:
        files.save(
            files.PANEL,
            {v: files.native_worker(v, "release") for v in files.SPEC["releases"]},
        )
        files.save(
            files.MUTATIONS, files.native_worker(files.SPEC["releases"][-1], "mutation")
        )
        induction.freeze()
        design.freeze()
    calendar.run()
    induction.run()
    design.run()
    files.save(data.DEV, data.training_example())
    ranks.freeze()
    ranks.run()
    repair.freeze()
    repair.run()
    bounds.run()
    selective.freeze()
    selective.freeze(large=True)
    selective.run()
    worlds.freeze()
    worlds.run()
    robustness.freeze()
    robustness.run()
    witnesses.run()
    timezone.freeze()
    timezone_repair.freeze()
    timezone.run()
    expected = json.loads(DIGESTS.read_text())
    actual = fingerprints()
    if expected != actual:
        bad = sorted(
            k
            for k in expected.keys() | actual.keys()
            if expected.get(k) != actual.get(k)
        )
        raise ValueError(f"Replay differs from frozen files: {bad}")
    print(f"Verified {len(actual)} observation artifacts", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rebuild-native",
        action="store_true",
        help="Recreate native snapshots and interventions from the pinned local wheels",
    )
    run(parser.parse_args().rebuild_native)
