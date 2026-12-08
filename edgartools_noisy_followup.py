"""Check whether provenance from discovery can be reused to validate the next repair."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor

import edgartools_cashflow as cash
from campus_api import Campus, FLASH
from edgartools_next_replay import ARCHIVE as CLEAN_FOLLOWUP, choose_probe, witnesses
from edgartools_noisy_replay import (
    ACTIONS,
    FAULTS,
    MODEL_OUT as DISCOVERY,
    authority,
    design,
    receipt,
)
from edgartools_surface_refinement import BASE, certify, query_model, scores
from native_route_bench import OUT as RESULTS
from noisy_replay import acquire
from scope_experiment import FlashBank
from surface_refinement import conflicts, smallest_extensions

OUT = RESULTS / "edgartools_noisy_followup.json"
ARCHIVE = RESULTS / "edgartools_noisy_followup_responses.jsonl"
METHODS = ("single_validation", "new_quorum", "reuse_provenance")


def evaluate(bank, episode, discovery, mode, method):
    first = discovery["chosen"]
    fields = episode.views[0].fields
    # Continue only after a deployed first-stage rule. These fixtures have a
    # complete initial certificate, but the code still triggers from the patch.
    selection = (
        choose_probe(
            list(witnesses(episode.views[0], first["plan"])),
            first["guard"],
            "model_directed_probe",
        )
        if first
        else None
    )
    result = first["guard"] if first else None
    report = None
    chosen = None
    checked = missing = wrong = extra = saved = 0
    if selection is not None:
        _, flips, unavailable = mode
        fetched = authority(episode, flips, unavailable)
        prior = acquire(episode.views, fetched, "provenance_sentinel", fields, ACTIONS)
        display = tuple(receipt(view, prior.labels[view.key]) for view in episode.views)
        added = smallest_extensions(conflicts(display, BASE))[0]
        truth = certify(selection)

        def extended(view, source):
            if view.key != selection.key:
                return fetched(view, source)
            if source in unavailable:
                return None
            return (
                ACTIONS[1 - ACTIONS.index(truth.action)]
                if (source, None) in flips
                else truth.action
            )

        if method == "reuse_provenance":
            observed = acquire(
                (*episode.views, selection),
                extended,
                "provenance_sentinel",
                fields,
                ACTIONS,
                prior=prior,
            )
            extra = len(observed.trace) - len(prior.trace)
            saved = len(observed.blamed_sources)
        else:
            strategy = (
                "independent_majority" if method == "new_quorum" else "single_report"
            )
            observed = acquire((selection,), extended, strategy, fields, ACTIONS)
            extra = len(observed.trace)
        got = observed.labels.get(selection.key)
        if got is None:
            missing = 1
        else:
            checked = 1
            wrong = int(got != truth.action)
            observed_case = receipt(selection, got)
            if selection.execute(result) != observed_case.amount:
                scoped = BASE | set(added)
                evidence = [*display, observed_case]
                proposals, report = query_model(
                    bank, evidence, scoped, previous=first["plan"]
                )
                chosen = next(
                    (
                        patch
                        for patch in proposals
                        if all(
                            r.view.execute(patch["guard"]) == r.amount for r in evidence
                        )
                    ),
                    None,
                )
                result = chosen["guard"] if chosen else None
    empirical, control = scores(result, episode.heldout), scores(result, episode.stress)
    return {
        "incident": episode.key,
        "mode": mode[0],
        "method": method,
        "probed": selection.key if selection else None,
        "extra_replays": extra,
        "checked": checked,
        "unresolved": missing,
        "wrong_verification": wrong,
        "known_faulty_sources": saved,
        "new_response": report,
        "new_rule": chosen,
        "authentic_holdout": empirical,
        "controlled_holdout": control,
        "exact": result is not None
        and empirical["correct"] == empirical["total"]
        and control["correct"] == control["total"],
    }


def run(live=False, workers=1):
    cash.verify_sources()
    episodes = {case.key: case for case in design()}
    modes = {mode[0]: mode for mode in FAULTS}
    discovery = json.loads(DISCOVERY.read_text())["rows"]
    work = [
        (episodes[row["incident"]], row, modes[row["mode"]], method)
        for row in discovery
        if row["method"] == "provenance_sentinel"
        and not row["healthy"]
        and row["within_fault_budget"]
        for method in METHODS
    ]
    bank = FlashBank(
        Campus(FLASH) if live else None,
        cache_path=ARCHIVE,
        label="cashflow_noisy_followup",
        ordinary_limit=512,
    )
    for line in CLEAN_FOLLOWUP.read_text().splitlines():
        row = json.loads(line)
        bank.entries.setdefault(row["key"], row)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        results = list(executor.map(lambda args: evaluate(bank, *args), work))
    summary = {}
    for method in METHODS:
        group = [row for row in results if row["method"] == method]
        summary[method] = {
            "episodes": len(group),
            "exact": sum(row["exact"] for row in group),
            **{
                field: sum(row[field] for row in group)
                for field in (
                    "extra_replays",
                    "checked",
                    "unresolved",
                    "wrong_verification",
                )
            },
            "model_calls": sum(row["new_response"] is not None for row in group),
        }
    OUT.write_text(
        json.dumps({"summary": summary, "rows": results}, indent=2, sort_keys=True)
        + "\n"
    )
    print(json.dumps(summary, sort_keys=True), flush=True)
    return summary


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--live", action="store_true")
    cli.add_argument("--workers", type=int, default=1)
    args = cli.parse_args()
    run(live=args.live, workers=args.workers)
