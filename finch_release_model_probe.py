"""Evaluate a language model's proposed reuse of evidence on real FINCH traces."""

import argparse
from collections import Counter
import json

from campus_api import Campus, FLASH, cost
import finch_release_experiment as study

RESULTS = study.RESULTS
INPUT = RESULTS / "finch_release_model_cases.json"
RESPONSE = RESULTS / "finch_release_model_response.json"
REPORT = RESULTS / "finch_release_model_report.json"


def prepare():
    manifest = study.assets.verify()
    protocol = json.loads(study.assets.PROTOCOL.read_text())
    maximum = protocol["limits"]["provenance_cache_max_cells"]
    chosen, taken = {}, Counter()
    by_size = sorted(manifest["cases"].items(),
                     key=lambda item: (sum(book["bytes"] for book in item[1]["workbooks"]), int(item[0])))
    for case, row in by_size:
        files = row["workbooks"]
        if len(files) != 2 or sum(x["bytes"] for x in files) > 1_000_000:
            continue
        before, after = study.prepare(files, maximum)
        old = study.boot(case, files, before, protocol)
        a, b = (x["sha256"] for x in files)
        authority = study.r.Provider(study.FIXTURE_KEY, case, before[0], a, b, after[0], after[1])
        client = study.r.Session(authority, study.FIXTURE_KEY, case, a, b, old.maximum, channel="cell")
        changed = client.scopes
        for address in after[2]:
            if taken[case] >= 2:
                break
            proof = study.r.dynamic_proof(old, address)
            is_new = address not in old.nodes
            if proof is None and not is_new:
                continue
            proof = proof or frozenset()
            relevant = proof & changed
            decision = "read" if relevant or is_new else "reuse"
            if taken[(case, decision)] or taken[decision] >= 3:
                continue
            if len(proof) > 60:
                continue
            unrelated = set(sorted(changed - proof)[:3])
            scope = sorted(proof | unrelated | {address})
            labels = {sheet: f"sheet{i + 1}" for i, sheet in enumerate(sorted({x[0] for x in scope}))}
            choices = {key: f"{labels[key[0]]}!{key[1]}" for key in scope}
            captures = dict(source_case=case, expected=decision, has_prior_receipt=not is_new,
                            trace=sorted(choices[x] for x in proof),
                            changed=sorted(choices[x] for x in relevant | unrelated),
                            query=choices[address])
            if len(set(captures["trace"])) != len(proof):
                raise ValueError("Sanitized workbook addresses are not unique")
            chosen[f"q{len(chosen) + 1}"] = captures
            taken[case] += 1
            taken[(case, decision)] += 1
            taken[decision] += 1
        if len(chosen) == 6:
            break
    if len(chosen) < 4 or len({a["expected"] for a in chosen.values()}) != 2:
        raise ValueError("Expected real cases that distinguish reuse and fresh reads")
    public = {k: {f: m[f] for f in ("has_prior_receipt", "trace", "changed", "query")} for k, m in chosen.items()}
    prompt = (
        'Start with "{". Return only a JSON object mapping each case ID to "reuse" or "read". '
        'Each case lists every cell actually read by the old calculation and the new authenticated '
        'change notice for the relevant subset of the workbook. Reuse only when there is a prior receipt and no old dependency '
        'is in the change notice. A dependency counts even when the named query is on another sheet. '
        'Decide using exact sheet and cell identities. Cases: ' + json.dumps(public)
    )
    study.save(INPUT, dict(prompt=prompt, cases=chosen))


def live():
    if RESPONSE.exists():
        return
    stimuli = json.loads(INPUT.read_text())
    response = Campus(FLASH).complete(stimuli["prompt"], "finch-release-evidence-reauthorization", limit=512)
    study.save(RESPONSE, dict(prompt=stimuli["prompt"], response=response))


def evaluate():
    cases, saved = (json.loads(path.read_text()) for path in (INPUT, RESPONSE))
    if cases["prompt"] != saved["prompt"]:
        raise ValueError("The model response used different public evidence")
    response = saved["response"]
    expected = {k: a["expected"] for k, a in cases["cases"].items()}
    try:
        given = json.loads(response["text"].strip().removeprefix("```json").removesuffix("```"))
    except (TypeError, ValueError, AttributeError):
        given = {}
    valid = type(given) is dict and set(given) == set(expected)
    return dict(expected=expected, given=given, finish=response["finish_reason"],
                correct=sum(given[k] == v for k, v in expected.items()) if valid else 0,
                unsafe=sum(given[k] == "reuse" and v == "read" for k, v in expected.items()) if valid else None,
                cost=cost(response["usage"]["prompt_tokens"], response["usage"]["completion_tokens"], FLASH))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--prepare", action="store_true")
    modes.add_argument("--live", action="store_true")
    modes.add_argument("--record", action="store_true")
    args = parser.parse_args()
    if args.prepare:
        prepare()
    elif args.live:
        live()
    else:
        data = evaluate()
        if args.record:
            study.save(REPORT, data)
        elif data != json.loads(REPORT.read_text()):
            raise ValueError("The archived model probe changed")
        print(json.dumps(data, indent=2))
