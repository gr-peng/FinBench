"""Learn and deploy a growth-receipt checker on an unseen native data family."""

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import product

import gdp_vintage as gdp
import scope_transfer_experiment as transfer
import scope_transfer_tape as tape
from campus_api import Campus, FLASH
from native_route_bench import OUT as RESULTS
from scope_experiment import FlashBank

OUT = RESULTS / "gdp_scope_transfer.json"
ARCHIVE = RESULTS / "gdp_scope_responses.jsonl"
FIELDS = (*tape.FIELDS, "transformation")
VIEWS = ("typed", "raw")
METHODS = (*transfer.METHODS, "coverage", "coverage_audit")


def run(live=False, model=True, workers=1):
    panel = json.loads(gdp.OUT.read_text())
    sources = json.loads(tape.OUT.read_text())["rows"]
    rows = [*sources, *panel["rows"]]
    results, lanes = {}, {}
    for view in VIEWS:
        lane = transfer.build_lanes(rows, gdp.TOOL, view, fields=FIELDS)
        gate, prior, queue, menus = lane
        lanes[view] = lane
        rules = gate.fit({(change, row["valid"]) for change, row in queue})
        results[view] = {
            "fields": gate.fields,
            "source_rules": [gate.names(rule) for rule in prior],
            "deployment_compatible_rules": [gate.names(rule) for rule in rules],
            "deployment_count": len(queue),
            "deployment_valid": sum(row["valid"] for _, row in queue),
            "limits": transfer.limits(Counter((m, r["valid"]) for m, r in queue)),
            "visible_tuple_limits": transfer.limits(
                Counter(
                    (transfer.visible_pair(row, gate.fields), row["valid"])
                    for _, row in queue
                )
            ),
            "minimum_full_coverage_certificate": transfer.minimum_certificate(
                gate, queue, menus, False
            ),
            "minimum_full_identification_certificate": transfer.minimum_certificate(
                gate, queue, menus, True
            ),
            "trials": [
                transfer.run_trial(*lane, method, budget, rotation)
                for method, budget, rotation in product(
                    METHODS, transfer.BUDGETS, range(4)
                )
            ],
        }

    results["raw"]["refinement"] = [
        transfer.refine_projection(
            rows,
            gdp.TOOL,
            budget,
            rotation,
            fields=FIELDS,
            bundle=3,
            unchanged_only=True,
        )
        for budget, rotation in product((3, 4, 5, 6, 8), range(4))
    ]
    results["raw"]["coverage_refinement"] = [
        transfer.refine_projection(
            rows,
            gdp.TOOL,
            budget,
            rotation,
            fields=FIELDS,
            bundle=3,
            unchanged_only=True,
            coverage=True,
        )
        for budget, rotation in product((3, 4, 5, 6, 8), range(4))
    ]
    if model:
        bank = FlashBank(
            Campus(FLASH) if live else None,
            cache_path=ARCHIVE,
            label="gdp_scope",
            ordinary_limit=140,
        )
        specs = product(
            VIEWS, (False, True), range(4), ("audit_transfer", "local"), (1, 3, 5)
        )

        def execute(spec):
            view, opaque, rotation, method, budget = spec
            return view, transfer.run_model(
                lanes[view], bank, opaque, rotation, method, budget
            )

        with ThreadPoolExecutor(max_workers=workers) as pool:
            for view, row in pool.map(execute, specs):
                results[view].setdefault("model", []).append(row)
    OUT.write_text(json.dumps(results, sort_keys=True, indent=2) + "\n")
    print(
        f"{len(panel['rows'])} GDP comparisons across {len(results)} projections",
        flush=True,
    )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--protocol-only", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    run(args.live, not args.protocol_only, args.workers)
