"""Compile saved discoveries into release artifacts and regrade their deployments."""

import json
from collections import defaultdict

import gdp_vintage as gdp
import scope_evidence_discovery as discovery
import scope_transfer_tape as tape
from native_route_bench import OUT as RESULTS
from scope_deployment import ReceiptDeployment, deployment_from_feedback

OUT = RESULTS / "scope_evidence_deployments.json"
IMPLICATIONS = {"filing": (("authorized_scope", "subject"),)}


def complete(row):
    return tuple(
        {"transformation": "as reported", **row[side]} for side in ("origin", "target")
    )


def deploy(track):
    gate = discovery.GATE
    visible = tuple((*discovery.CORE, *track["enabled"]))
    constants = discovery.CONSTANT_FIELDS[track["tool"]]
    implications = IMPLICATIONS.get(track["tool"], ())
    scope = ReceiptDeployment(visible, gate.fields, constants, implications)
    bounds = []
    for replay in track["verified_replays"]:
        row = replay["record"]
        origin, target = complete(row)
        difference = gate.compare(origin, target)
        if replay["audited"]:
            bounds.append((difference, difference, row["valid"]))
            continue

        lower = difference & gate.mask(visible)
        # Use the runtime comparison to recover which differences remain possible.
        upper = gate.mask(set(gate.fields) - scope.equal_fields(origin, target))
        bounds.append((lower, upper, row["valid"]))
    return deployment_from_feedback(
        gate, visible, bounds, constants=constants, implications=implications
    )


def run():
    tracks = json.loads(discovery.OUT.read_text())
    rows = [
        *json.loads(tape.OUT.read_text())["rows"],
        *json.loads(gdp.OUT.read_text())["rows"],
    ]
    deployment = defaultdict(list)
    for row in rows:
        if row["split"] == "deploy":
            deployment[row["tool"]].append((*complete(row), row["valid"]))
    artifacts = []
    evaluated = 0
    for track in tracks:
        contract = deploy(track)
        saved = json.loads(json.dumps(contract.document()))
        gate = ReceiptDeployment.from_document(saved)
        expected = track["full_uncertainty"]
        cohort = deployment[track["tool"]]
        accepted, invalid = 0, 0
        for origin, target, valid in cohort:
            if gate.allows(origin, target):
                accepted += int(valid)
                invalid += int(not valid)
        if (accepted, invalid) != (
            expected["correct_publish"],
            expected["wrong_publish"],
        ):
            raise ValueError(
                f"Deployment differs from discovery scoring: {track['tool']} {track['mode']}"
            )
        evaluated += len(cohort)
        artifacts.append(
            {
                **{
                    name: track[name]
                    for name in ("tool", "anchor", "seed", "mode", "budget")
                },
                "contract": saved,
                "correct_publish": accepted,
                "wrong_publish": invalid,
            }
        )
    OUT.write_text(
        json.dumps(
            {"checks": evaluated, "artifacts": artifacts}, sort_keys=True, indent=2
        )
        + "\n"
    )
    print(
        f"{len(artifacts)} gate artifacts reloaded and verified over {evaluated} deployment checks",
        flush=True,
    )


if __name__ == "__main__":
    run()
