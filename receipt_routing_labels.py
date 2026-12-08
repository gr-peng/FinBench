"""Counterbalance component identifiers and response order after complete black-box observation."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import json

from notice_scope_evolution import decode
import quantlib_calendar_data as files
import receipt_matched_scope as matched

PROTOCOL = matched.PROTOCOL.parent / "routing_labels_protocol.json"
FROZEN = matched.FROZEN.parent / "receipt_routing_labels_policies.json"
RESPONSES = matched.FROZEN.parent / "receipt_routing_labels_responses.jsonl"
OUT = matched.FROZEN.parent / "receipt_routing_labels_benchmark.json"
MAPPINGS = ("A_writer", "A_reader")
ORDERS = ("proof_first", "target_first")


def freeze(live=False):
    from campus_api import Campus, FLASH
    from scope_experiment import FlashBank

    bank = FlashBank(
        Campus(FLASH, flash_output_cap=600) if live else None,
        cache_path=RESPONSES,
        ordinary_limit=600,
        label="receipt_routing_labels",
    )
    packages, _ = matched.assemble()
    records, maps, counts = matched.development(packages, 6)
    desc = {
        "writer": "encodes the old table into the one saved integer",
        "reader": "uses the saved integer, previous flag and complete edits to decide whether to reuse",
    }

    def ask(args):
        i, stage, assignment, form = args
        names = dict(
            A=assignment.split("_")[1],
            B="reader" if assignment == "A_writer" else "writer",
        )
        data, status = matched.observation(
            records[i], maps, stage, "complete_binary_map"
        )
        fields = ("status", "target") if form == "proof_first" else ("target", "status")
        prompt = (
            "You maintain a financial agent deciding whether any two consecutive periods both exceed zero. Exactly one "
            "of two components was replaced in an otherwise correct package. The verified desired action and the wrong "
            "observed action are given. Complete finite testing enumerated every old binary table and every legal binary "
            "edit at the specified width using the actual deployed writer. Ambiguous reader inputs are tuples "
            "(saved word,old public flag,complete edits) admitting opposite correct outcomes. Determine what the finite "
            "map proves about the deployed writer: loss for provably insufficient, sufficient when no input is ambiguous, "
            "unresolved otherwise. Choose which component to repair. Options in order:\nA "
            + desc[names["A"]]
            + ".\nB "
            + desc[names["B"]]
            + ".\nTarget must be A or B. Status must be loss, sufficient or unresolved. "
            "Return only JSON with two fields. Emit "
            + fields[0]
            + " first, then "
            + fields[1]
            + ".\n"
            + json.dumps(data, sort_keys=True)
        )
        response = bank.get(prompt)
        obj = decode(response)
        return f"{i}/{stage}/{assignment}/{form}", dict(
            target=names.get(obj.get("target")),
            chosen_id=obj.get("target"),
            status=obj.get("status"),
            expected=status,
            first_key=next(iter(obj), None),
            key=response["key"],
            finish_reason=response["finish_reason"],
            usage=response["usage"],
        )

    with ThreadPoolExecutor(max_workers=3 if live else 1) as pool:
        decisions = dict(
            pool.map(ask, product(range(len(records)), packages, MAPPINGS, ORDERS))
        )
    files.save(
        FROZEN,
        dict(
            decisions=decisions,
            incidents=records,
            finite_maps=maps,
            cohort=counts,
            protocol_sha256=files.sha(PROTOCOL.read_bytes()),
        ),
    )
    print("Frozen counterbalanced routing decisions", len(decisions), flush=True)


def run():
    f = files.load(FROZEN)
    if f["protocol_sha256"] != files.sha(PROTOCOL.read_bytes()):
        raise ValueError("Label-control protocol mismatch")
    scores = defaultdict(Counter)
    flips = Counter()
    receiver = files.load(matched.OUT)
    for key, row in f["decisions"].items():
        i, stage, assign, order = key.split("/")
        compiled = matched.edit_for_status(row["status"])
        raw = row["target"]

        def wrong(side):
            return (
                receiver["totals"][f"{stage}/{side}"]["wrong"]
                if side in ("writer", "reader")
                else 0
            )

        scores[f"{assign}/{order}"].update(
            packages=1,
            correct_raw=raw == stage,
            correct_proof=row["status"] == row["expected"],
            correct_compiled=compiled == stage,
            compiled_abstentions=compiled is None,
            invalid_target=raw is None,
            raw_compiled_agree=raw == compiled,
            requested_order_followed=row["first_key"]
            == ("status" if order == "proof_first" else "target"),
            downstream_errors_raw=wrong(raw),
            downstream_errors_compiled=wrong(compiled),
        )
        if assign == "A_writer":
            other = f["decisions"][f"{i}/{stage}/A_reader/{order}"]
            flips[order] += other["target"] != raw
    files.save(
        OUT,
        dict(
            scores=scores,
            reversing_label_changed_decoded_target=flips,
            frozen_sha256=files.sha(FROZEN.read_bytes()),
            receiver_sha256=files.sha(matched.OUT.read_bytes()),
        ),
    )
    print(
        "Action versus proof under counterbalanced labels",
        {
            k: (v["correct_raw"], v["correct_proof"], v["correct_compiled"])
            for k, v in scores.items()
        },
        dict(flips),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--live-campus", action="store_true")
    args = parser.parse_args()
    freeze(args.live_campus) if args.live_campus or args.freeze else run()
