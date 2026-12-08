"""Test learned descriptions at an unobserved number of returned filings."""

import asyncio
import json
from collections import Counter
from itertools import combinations

import sec_cagr_semantic_cache as cache
import sec_growth_invariance as native
import sec_growth_invariant_agent as agent
from native_route_bench import OUT as RESULTS
from scope_range_receipts import ProofError

OUT = RESULTS / "sec_cagr_generalization.json"


def overfit_example():
    # This span agrees with rows - 1 for the three- and five-row observations.
    # It is a fixed comparator, never an authoritative formula or model output.
    return agent.compounding(
        ["add", ["sub", "rows", 1], ["mul", ["sub", "rows", 3], ["sub", "rows", 5]]]
    )


async def replay(rows, archived):
    stored = {}
    traces = []
    extra = overfit_example()
    for revision in native.REVISIONS:
        runner = native.Native(revision)
        for fold in range(3):
            certificate = cache.attest(rows, archived, revision, fold)
            expected = stored.setdefault(fold, certificate)
            _, test = agent.context(rows, revision, fold)
            for item in test:
                full, sparse = item["full"], item["sparse"]
                requested = full["years"][:2] + full["years"][3:]
                novel = await runner.capture(item["issuer"], requested)
                proof = native.grade_pair(full, novel)
                if any(
                    agent.output(extra, original) != original["cagr"]
                    for original in (full, sparse)
                ):
                    raise ProofError("The comparator failed to fit the calibration cardinalities")
                predicted = cache.describe(expected, revision, novel)
                control = agent.output(extra, novel)
                traces.append(
                    {
                        "issuer": item["issuer"],
                        "revision": revision,
                        "fold": fold,
                        "scope": expected["scope"],
                        "four_row_result": novel,
                        "learned_replica": predicted,
                        "interpolating_replica": control,
                        "learned_correct": predicted == novel["cagr"],
                        "interpolating_correct": control == novel["cagr"],
                        "endpoint_preserving_failure": proof["changed"],
                    }
                )
    return traces


async def compare_probe_selectors(rows):
    checkpoints = []
    for revision in native.REVISIONS:
        runner = native.Native(revision)
        for fold in range(3):
            menu, _ = agent.context(rows, revision, fold)
            name, first = next(iter(menu.items()))
            full = first["full"]
            original = [(name, full)]
            counts = Counter()
            preserving = Counter()
            minimal = None
            drop_one = full["years"][:2] + full["years"][3:]
            for key, row in menu.items():
                years = row["full"]["years"]
                for size in range(2, len(years) + 1):
                    for mask in combinations(years, size):
                        accepted = agent.accept_probe(
                            {"probe": {"series": key, "years": list(mask)}},
                            menu,
                            original,
                        )
                        if accepted is None:
                            continue
                        followup = await runner.capture(row["issuer"], mask)
                        observed = original + [(key, followup)]
                        outcome = "other"
                        if agent.same_endpoints(observed):
                            if agent.is_witness(observed):
                                outcome = "numeric"
                            elif followup["cagr"] is None:
                                outcome = "missing"
                            preserving[outcome] += 1
                        counts[outcome] += 1
                        if key == name and list(mask) == drop_one:
                            minimal = outcome
            if minimal is None:
                raise ProofError("The fixed probe was missing from the accepted action space")
            checkpoints.append(
                {
                    "revision": revision,
                    "fold": fold,
                    "all_actions": dict(counts),
                    "preserved_endpoints": dict(preserving),
                    "one_middle_omission": minimal,
                }
            )
    return checkpoints


def run():
    native.panel.verify_inputs()
    rows = json.loads(native.OUT.read_text())["rows"]
    archived = json.loads(agent.OUT.read_text())["tracks"]
    traces = asyncio.run(replay(rows, archived))
    totals = Counter()
    for row in traces:
        totals.update(
            cases=1,
            learned_correct=row["learned_correct"],
            interpolating_correct=row["interpolating_correct"],
            endpoint_preserving_failure=row["endpoint_preserving_failure"],
        )
    value = {
        "summary": dict(totals),
        "rows": traces,
        "probe_baselines": asyncio.run(compare_probe_selectors(rows)),
    }
    OUT.write_text(json.dumps(value, sort_keys=True, indent=2) + "\n")
    print(f"{len(traces)} further native replays at four returned fiscal years", flush=True)
    return value


if __name__ == "__main__":
    run()
