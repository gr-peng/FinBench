"""Cross both finite domains with five already tested, byte-preserved routing prompts."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import json

from notice_scope_evolution import decode
import quantlib_calendar_data as files
import receipt_matched_scope as matched
import receipt_routing_labels as labels

PROTOCOL = matched.PROTOCOL.parent / "routing_bridge_protocol.json"
FROZEN = matched.FROZEN.parent / "receipt_routing_bridge_policies.json"
RESPONSES = matched.FROZEN.parent / "receipt_routing_bridge_responses.jsonl"
OUT = matched.FROZEN.parent / "receipt_routing_bridge_benchmark.json"
FORMATS = ("named", *(f"{a}/{o}" for a, o in product(labels.MAPPINGS, labels.ORDERS)))


def split_prompt(prompt, observation):
    prefix, last = prompt.rsplit("\n", 1)
    if last != json.dumps(observation, sort_keys=True):
        raise ValueError("Archived prompt must end in the exact canonical observation")
    return prefix + "\n"


def decode_target(value, presentation):
    if presentation == "named":
        return value if value in ("writer", "reader") else None
    first = presentation.split("/")[0].removeprefix("A_")
    return {"A": first, "B": "reader" if first == "writer" else "writer"}.get(value)


def freeze(live=False):
    from campus_api import Campus, FLASH
    from scope_experiment import FlashBank

    bank = FlashBank(
        Campus(FLASH, flash_output_cap=600) if live else None,
        cache_path=RESPONSES,
        ordinary_limit=600,
        label="receipt_routing_bridge",
    )
    old_rows = {}
    prefixes = defaultdict(set)
    observations = {}
    for width, source, responses in (
        (5, matched.FROZEN, matched.RESPONSES),
        (6, labels.FROZEN, labels.RESPONSES),
    ):
        old = files.load(source)
        archived = {
            r["key"]: r
            for line in responses.read_text().splitlines()
            if (r := json.loads(line))
        }
        for i, stage in product(range(len(old["incidents"])), old["finite_maps"]):
            data, status = matched.observation(
                old["incidents"][i], old["finite_maps"], stage, "complete_binary_map"
            )
            observations[width, i, stage] = data, status
            for form in ("named",) if width == 5 else FORMATS[1:]:
                source_key = f"{i}/{stage}/" + (
                    "complete_binary_map" if form == "named" else form
                )
                response = archived[old["decisions"][source_key]["key"]]
                prefixes[form].add(split_prompt(response["prompt"], data))
                old_rows[width, i, stage, form] = response
    if set(prefixes) != set(FORMATS) or any(len(v) != 1 for v in prefixes.values()):
        raise ValueError("An archived instruction changed between matched deployments")
    headers = {form: next(iter(values)) for form, values in prefixes.items()}

    def trial(cell):
        width, i, stage, form = cell
        data, expected = observations[width, i, stage]
        response = old_rows.get(cell)
        if response is None:
            response = bank.get(headers[form] + json.dumps(data, sort_keys=True))
        obj = decode(response)
        return f"{width}/{i}/{stage}/{form}", dict(
            width=width,
            incident=i,
            stage=stage,
            presentation=form,
            origin="previous" if cell in old_rows else "crossover",
            target=decode_target(obj.get("target"), form),
            status=obj.get("status"),
            expected=expected,
            key=response["key"],
            finish_reason=response["finish_reason"],
            usage=response["usage"],
        )

    cells = ((w, i, s, f) for w, i, s in observations for f in FORMATS)
    with ThreadPoolExecutor(max_workers=3 if live else 1) as pool:
        decisions = dict(pool.map(trial, cells))
    files.save(
        FROZEN,
        dict(
            decisions=decisions,
            protocol_sha256=files.sha(PROTOCOL.read_bytes()),
            instruction_sha256={k: files.sha(v.encode()) for k, v in headers.items()},
        ),
    )
    print(
        "Crossed complete-map observations",
        len(decisions),
        dict(Counter(r["origin"] for r in decisions.values())),
        flush=True,
    )


def run():
    f = files.load(FROZEN)
    if f["protocol_sha256"] != files.sha(PROTOCOL.read_bytes()):
        raise ValueError("Routing crossover protocol mismatch")
    scores = defaultdict(Counter)
    statuses = defaultdict(Counter)
    for r in f["decisions"].values():
        width, stage, form = r["width"], r["stage"], r["presentation"]
        row = scores[f"{width}/{form}"]
        edit = matched.edit_for_status(r["status"])
        ref = f["decisions"][f"{width}/{r['incident']}/{stage}/named"]
        row.update(
            packages=1,
            correct_raw=r["target"] == stage,
            correct_proof=r["status"] == r["expected"],
            correct_from_model_status=edit == stage,
            abstain_from_model_status=edit is None,
            correct_from_exact_map=matched.edit_for_status(r["expected"]) == stage,
            target_changed_from_named=r["target"] != ref["target"],
            proof_changed_from_named=r["status"] != ref["status"],
        )
        statuses[f"{width}/{form}/{stage}"][str(r["status"])] += 1
    files.save(
        OUT,
        dict(
            scores=scores,
            reported_status_by_component=statuses,
            frozen_sha256=files.sha(FROZEN.read_bytes()),
        ),
    )
    print(
        "Routing crossover (chosen target, proof, from proof)",
        {
            k: (v["correct_raw"], v["correct_proof"], v["correct_from_model_status"])
            for k, v in scores.items()
        },
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--live-campus", action="store_true")
    args = parser.parse_args()
    freeze(args.live_campus) if args.live_campus or args.freeze else run()
