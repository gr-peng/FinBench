"""Induce and transfer separate calculation and source contracts from native replays."""

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations, product

import sec_growth_delivery as delivery
from benchmark import stable
from campus_api import Campus, FLASH
from native_route_bench import OUT as RESULTS
from scope_evidence_discovery import decode_payload
from scope_experiment import FlashBank
from scope_range_receipts import ProofError, wire

OUT = RESULTS / "sec_growth_maintenance.json"
ARCHIVE = RESULTS / "sec_growth_maintenance_responses.jsonl"
BUDGET = 2
HYPOTHESES = tuple(product(delivery.SIGN_METHODS, delivery.INPUT_METHODS))


def possible_operands(period, selector):
    if selector == "discrete":
        return (tuple(period["discrete"]),)
    maximum = max(amount for _, amount in period["facts"])
    return tuple(tuple(row) for row in period["facts"] if row[1] == maximum)


def outcomes(row, hypothesis, view):
    sign, selector = hypothesis
    results = set()
    for (ad, a), (bd, b) in product(
        *(possible_operands(row[key], selector) for key in ("current", "prior"))
    ):
        calculated = delivery.growth(a, b, sign)
        results.add((calculated, ad, bd) if view == "trace" else (calculated,))
    return frozenset(results)


def feedback(row, view):
    if view == "scalar":
        return (row["reported"],)
    return (row["reported"], *(x["duration"] for x in row["observed"]))


def candidates(menu, observations, view, initial=HYPOTHESES):
    return tuple(
        h
        for h in initial
        if all(answer in outcomes(menu[key], h, view) for key, answer in observations)
    )


def discriminating_pairs(row, choices, view):
    return sum(
        outcomes(row, a, view).isdisjoint(outcomes(row, b, view))
        for a, b in combinations(choices, 2)
    )


def catalog(rows, revision, held, view):
    # Coalesce probes with the same hypothetical partition, using no observed
    # output to select the representative.
    distinct = {}
    available = [
        row
        for row in rows
        if row["revision"] == revision
        and row["issuer"] not in held
        and row["workload"] == "adjacent"
    ]
    for row in sorted(
        available, key=lambda r: stable(r["issuer"], r["current"]["end"])
    ):
        pattern = tuple(
            (
                row["prior"]["discrete"][1] < 0,
                max(p[1] for p in row["prior"]["facts"]) < 0,
                row["current"]["discrete"][1]
                != max(p[1] for p in row["current"]["facts"]),
                row["prior"]["discrete"][1] != max(p[1] for p in row["prior"]["facts"]),
            )
        )
        # Group by equality of predicted outputs, not their particular percentages.
        partitions = tuple(
            outcomes(row, a, view).isdisjoint(outcomes(row, b, view))
            for a, b in combinations(HYPOTHESES, 2)
        )
        distinct.setdefault((partitions, pattern), row)
    return {f"p{i}": row for i, row in enumerate(distinct.values())}


def diagnose(menu, view, budget=BUDGET, initial=HYPOTHESES):
    observations = []
    for _ in range(budget):
        possible = candidates(menu, observations, view, initial)
        audited = {key for key, _ in observations}
        available = [key for key in menu if key not in audited]
        choice = max(
            available,
            key=lambda k: discriminating_pairs(menu[k], possible, view),
            default=None,
        )
        if choice is None or not discriminating_pairs(menu[choice], possible, view):
            break
        observations.append((choice, feedback(menu[choice], view)))
    return observations


def disclose(menu):
    return {
        key: {
            "issuer": row["issuer"],
            "current_end": row["current"]["end"],
            "current_facts": row["current"]["facts"],
            "prior_end": row["prior"]["end"],
            "prior_facts": row["prior"]["facts"],
        }
        for key, row in menu.items()
    }


def request(bank, menu, view, observations, remaining, force_probe=False):
    public = {"available_probes": disclose(menu), "remaining_probes": remaining}
    public["observed"] = [
        {
            "probe": key,
            "growth_percent": answer[0],
            **(
                {"current_days": answer[1], "prior_days": answer[2]}
                if view == "trace"
                else {}
            ),
        }
        for key, answer in observations
    ]
    prompt = (
        "Maintain an unfamiliar financial tool. Diagnose its growth calculation and which input "
        "facts it actually selects. Each archived candidate fact is [duration_in_days, value_in_USD]. "
        "It may use the discrete quarter (60 to 120 days) or the largest available value at each "
        "period end. Its calculation takes (current minus prior) divided by either the signed prior "
        "or its absolute value, then multiplies by 100 and rounds to one decimal. The replay budget "
        "is two. Choose observations that separate these possibilities. "
    )
    prompt += (
        "Your replay shows the exact reported growth and the durations of the selected operands. "
        if view == "trace"
        else "Your replay only shows the exact reported growth. "
    )
    if remaining and force_probe:
        prompt += (
            'Choose one replay before submitting a rule. Return only {"probe":"id"}.'
        )
    elif remaining:
        prompt += (
            'Return either {"probe":"id"} for a new observation, or a final '
            '{"sign":"signed or absolute","selector":"discrete or largest"}.'
        )
    else:
        prompt += 'Return only {"sign":"signed or absolute","selector":"discrete or largest"}.'
    response = bank.get(prompt + "\n" + json.dumps(public, sort_keys=True))
    return decode_payload(response["text"]), response["billing_id"]


def model_diagnosis(bank, menu, view, force_probe=False):
    observations, billed = [], []
    result = {}
    limit = 1 if force_probe else BUDGET
    for _ in range(limit):
        result, ident = request(
            bank, menu, view, observations, limit - len(observations), force_probe
        )
        billed.append(ident)
        key = result.get("probe")
        if (
            isinstance(key, str)
            and key in menu
            and key not in {k for k, _ in observations}
        ):
            observations.append((key, feedback(menu[key], view)))
        elif "sign" in result and not force_probe:
            break
    if force_probe or "sign" not in result:
        result, ident = request(bank, menu, view, observations, 0)
        billed.append(ident)
    submitted = result.get("sign"), result.get("selector")
    return observations, submitted if submitted in HYPOTHESES else None, billed


def execute(test, choices, *, repair):
    metrics = Counter(published=0, wrong=0, withheld=0, native_match=0)
    for row in test:
        if repair:
            if not delivery.valid_previous(row["current"], row["prior"]):
                metrics["withheld"] += 1
                continue
            results = {
                delivery.growth(
                    row["current"]["discrete"][1], row["prior"]["discrete"][1], sign
                )
                for sign, _ in choices
            }
        else:
            results = {
                result[0] for h in choices for result in outcomes(row, h, "scalar")
            }
        value = next(iter(results)) if len(results) == 1 else None
        if value is None:
            metrics["withheld"] += 1
        else:
            metrics["published"] += 1
            metrics["native_match"] += value == row["reported"]
            metrics["wrong"] += value != row["reference"]
    return dict(metrics)


def compiled_record(menu, observations, view, trial, kernel):
    possible = candidates(menu, observations, view)
    if not possible:
        raise ProofError(
            "Archived observations disagree with every candidate growth contract"
        )
    return {
        "trial": trial,
        "version_scope": kernel,
        "observations": observations,
        "hypotheses": possible,
    }


def restore(document, menu, view, trial, kernel):
    observations = []
    for key, answer in document["observations"]:
        if key not in menu or tuple(answer) != feedback(menu[key], view):
            raise ProofError("The saved observation does not match the native replay")
        observations.append((key, tuple(answer)))
    expected = compiled_record(menu, observations, view, trial, kernel)
    if json.loads(wire(expected)) != document:
        raise ProofError(
            "The saved growth certificate does not match its authorized scope"
        )
    return expected["hypotheses"]


def grade(rows, revision, fold, view, bank):
    held = held_issuers(rows, fold)
    table = catalog(rows, revision, held, view)
    test = [r for r in rows if r["revision"] == revision and r["issuer"] in held]
    options = {"program": (diagnose(table, view), None, [])}
    if bank is not None:
        options["model"] = model_diagnosis(bank, table, view)
        options["model_required_probe"] = model_diagnosis(bank, table, view, True)
        assigned = diagnose(table, view, budget=1)
        answer, billed = request(bank, table, view, assigned, 0)
        patch = answer.get("sign"), answer.get("selector")
        options["model_assigned_probe"] = (
            assigned,
            patch if patch in HYPOTHESES else None,
            [billed],
        )
    result = {}
    for method, (observed, submitted, bills) in options.items():
        trial = stable(revision, str(fold), view, method)
        artifact = compiled_record(
            table, observed, view, trial, delivery.formula_scope(revision)
        )
        restored = json.loads(wire(artifact))
        possible = restore(
            restored, table, view, trial, delivery.formula_scope(revision)
        )
        # Scoring can use the sealed holdout to check a proposed literal rule.
        truth = tuple(
            h
            for h in HYPOTHESES
            if all(feedback(row, "trace") in outcomes(row, h, "trace") for row in test)
        )
        raw = (
            (submitted,)
            if submitted is not None
            else possible
            if method == "program"
            else ()
        )
        result[method] = {
            "certificate": restored,
            "probe_count": len(observed),
            "submission": submitted,
            "billing_ids": bills,
            "identified": len(possible) == 1,
            "declared_correct": submitted is not None and submitted in truth,
            "raw_native_emulation": execute(test, raw, repair=False),
            "verified_qoq_release": execute(test, possible, repair=True),
            "predecessor_source": [table[key]["issuer"] for key, _ in observed],
        }
    return {
        "revision": revision,
        "fold": fold,
        "view": view,
        "methods": result,
        "test": len(test),
    }


def held_issuers(rows, fold):
    issuers = sorted({row["issuer"] for row in rows})
    return {issuer for i, issuer in enumerate(issuers) if i % 3 == fold}


def transfer(rows):
    trials = []
    for old, new in zip(delivery.REVISIONS, delivery.REVISIONS[1:]):
        for fold in range(3):
            held = held_issuers(rows, fold)
            test = [r for r in rows if r["revision"] == new and r["issuer"] in held]
            former, current = (catalog(rows, rev, held, "trace") for rev in (old, new))
            evidence = diagnose(former, "trace")
            possible = candidates(former, evidence, "trace")
            if not possible:
                raise ProofError("Former source has no compatible behavior")
            accepted_signs = {sign for sign, _ in possible}
            if delivery.formula_scope(old) != delivery.formula_scope(new):
                accepted_signs = set(delivery.SIGN_METHODS)
            scoped = tuple(h for h in HYPOTHESES if h[0] in accepted_signs)
            current_evidence = diagnose(current, "trace", initial=scoped)
            after = candidates(current, current_evidence, "trace", scoped)
            starting_again = diagnose(current, "trace")
            trials.append(
                {
                    "from": old,
                    "to": new,
                    "fold": fold,
                    "component_match": delivery.formula_scope(old)
                    == delivery.formula_scope(new),
                    "retained_signs": sorted(accepted_signs),
                    "transfer_probes": len(current_evidence),
                    "cold_probes": len(starting_again),
                    "blind_source_emulation": execute(test, possible, repair=False),
                    "rebound_source_emulation": execute(test, after, repair=False),
                    "verified_qoq_release": execute(test, after, repair=True),
                }
            )
    return trials


def summarize(tracks):
    summary = {}
    for trial in tracks:
        for name, score in trial["methods"].items():
            dataset = summary.setdefault(trial["view"], {})
            totals = dataset.setdefault(
                name,
                {
                    "trials": 0,
                    "identified": 0,
                    "probe_count": 0,
                    "declared_correct": 0,
                    "raw_native_emulation": Counter(),
                    "verified_qoq_release": Counter(),
                },
            )
            totals["trials"] += 1
            for key in ("identified", "probe_count", "declared_correct"):
                totals[key] += score[key]
            for key in ("raw_native_emulation", "verified_qoq_release"):
                totals[key].update(score[key])
    return summary


def run(live=False, model=True):
    rows = json.loads(delivery.OUT.read_text())["rows"]
    bank = (
        FlashBank(
            Campus(FLASH) if live else None,
            cache_path=ARCHIVE,
            label="sec_growth_maintenance",
            ordinary_limit=100,
        )
        if model
        else None
    )
    with ThreadPoolExecutor(max_workers=6) as pool:
        jobs = [
            pool.submit(grade, rows, revision, fold, view, bank)
            for revision, fold, view in product(
                delivery.REVISIONS, range(3), ("scalar", "trace")
            )
        ]
        tracks = [job.result() for job in jobs]
    result = {
        "model": model,
        "tracks": tracks,
        "summary": summarize(tracks),
        "transfer": transfer(rows),
    }
    OUT.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n")
    print(f"{len(tracks)} native growth maintenance trajectories", flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--no-model", action="store_true")
    options = parser.parse_args()
    run(live=options.live, model=not options.no_model)
