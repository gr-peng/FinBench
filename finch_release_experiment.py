"""Replay authenticated spreadsheet evidence across paired FINCH workbook versions."""

import argparse
from collections import Counter
import json
from pathlib import Path

import finch_release_assets as assets
import finch_release_revalidation as r

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "native_route_results"
REPORT = RESULTS / "finch_release_revalidation_summary.json"
TRACE = RESULTS / "finch_release_revalidation_traces.json"
SEAL = RESULTS / "finch_release_revalidation_sha256.json"
FIXTURE_KEY = b"finch-local-authority-evidence-v1"


def hashes():
    files = (assets.MANIFEST, assets.PROTOCOL, REPORT, TRACE,
             *(ROOT / name for name in ("finch_release_assets.py", "finch_cell_formula.py",
                                        "finch_release_revalidation.py", "finch_release_experiment.py")))
    return {str(path.relative_to(ROOT)): r.sha256(path.read_bytes()).hexdigest() for path in files}


def save(path, content):
    if path.exists():
        if json.loads(path.read_text()) != content:
            raise ValueError(f"The registered result changed: {path.name}")
    else:
        path.write_text(json.dumps(content, indent=2, sort_keys=True) + "\n")


def diagnostic(value):
    if isinstance(value, str):
        return {"type": "text", "sha256": r.commitment(value)}
    return value


def prepare(workbooks, maximum):
    return [r.read_workbook(assets.ASSETS / item["name"], maximum) for item in workbooks]


def boot(case, workbooks, older, protocol):
    old_raw, old_values, old_catalogue = older
    old_id = workbooks[0]["sha256"]
    max_range = protocol["limits"]["formula_range_cells"]
    provider = r.Provider(FIXTURE_KEY, case, {}, "", old_id, old_raw, old_values)
    session = r.Session(provider, FIXTURE_KEY, case, "", old_id, max_range)
    session.rejected = set()
    for address in old_catalogue:
        node = session.result(address)
        correct = r.agrees(node.value, old_values[address].content)
        if not correct:
            session.rejected.add(address)
    for address in session.rejected:
        session.nodes[address] = session.from_authority(address, session.atoms[address])
    return session


def evaluate(case, workbooks, earlier, later, protocol):
    old_raw, old_values, _ = earlier
    now_raw, now_values, questions = later
    old_id, new_id = (x["sha256"] for x in workbooks)
    range_cap = protocol["limits"]["formula_range_cells"]
    old = boot(case, workbooks, earlier, protocol)
    static_edges = {}
    totals, errors = {}, {}
    counts = Counter(
        outputs=len(questions),
        old_outputs=len(earlier[2]),
        old_proof_disagreements=len(old.rejected),
        changed_scalar=sum(a in old_values and not r.agrees(old_values[a].content, now_values[a].content)
                           for a in questions),
        new_scalar=sum(a not in old_values for a in questions),
    )

    def run(mode, channel=None):
        provider = r.Provider(FIXTURE_KEY, case, old_raw, old_id, new_id, now_raw, now_values)
        reuse = mode == "trace_rebuild"
        client = r.Session(provider, FIXTURE_KEY, case, old_id, new_id, range_cap, channel=channel,
                           old=old if reuse else None)
        stats = Counter()
        sample = []
        proof = None
        if mode in ("static_recertify", "trace_recertify"):
            proof = r.Recertify(old, client, static_edges if mode == "static_recertify" else None)

        for a in questions:
            old_value = old_values.get(a)
            cached = None
            if mode == "frozen":
                cached = old_value if a in old.nodes else None
            elif mode == "same_sheet_only":
                cached = old_value if a in old.nodes and not client.dirty(a) else None
            elif mode in ("static_recertify", "trace_recertify") and a in old.nodes:
                old_node = old.nodes[a]
                if old_node.certified and proof.valid(a):
                    cached = r.Atom("display", old_node.value)
            if cached is not None:
                value = cached.content
                stats["retained"] += 1
            elif mode in ("trace_rebuild", "cold_rebuild"):
                node = client.result(a)
                stats["certified"] += node.certified
                value = node.value
            else:
                value = client.read(a, "settled").content
            correct = r.agrees(value, now_values[a].content)
            if not correct and len(sample) < 20:
                sample.append((a, diagnostic(value), diagnostic(now_values[a].content)))
            stats.update(correct=correct, wrong=not correct)
        stats.update(provider.calls)
        stats.update(client.calls)
        price = protocol["credits"]
        stats["fixed_cost"] = (stats["raw"] * price["raw_cell"] + stats["scopes"] * price["manifest_per_scope"]
                               + stats["manifests"] * price["manifest_fixed"])
        label = mode if channel is None or mode == "same_sheet_only" else f"{mode}/{channel}"
        totals[label] = stats
        errors[label] = sample

    for mode in ("refresh_output", "frozen", "cold_rebuild"):
        run(mode)
    run("same_sheet_only", "sheet")
    for channel in protocol["released_channels"]:
        for mode in ("static_recertify", "trace_recertify", "trace_rebuild"):
            run(mode, channel)

    for label, sample in errors.items():
        if not label.startswith("trace_rebuild/"):
            continue
        cold_failed = {tuple(address) for address, _, _ in errors["cold_rebuild"]}
        # Rates are computed across all outputs. Small counterexample samples are only for diagnosis.
        errors[label] = [[*item, "also_cold_sample" if tuple(item[0]) in cold_failed else "other"] for item in sample]
    return dict(counts=counts, totals=totals), errors


def measure():
    manifest = assets.verify()
    protocol = json.loads(assets.PROTOCOL.read_text())
    maximum = protocol["limits"]["provenance_cache_max_cells"]
    results, diagnostics = {}, {}
    unavailable = dict(manifest["unavailable"])
    totals, corpus = {}, Counter()
    for case, row in sorted(manifest["cases"].items(), key=lambda z: int(z[0])):
        if case in unavailable:
            continue
        workbooks = row["workbooks"]
        try:
            before, after = prepare(workbooks, maximum)
        except (ValueError, TypeError, OSError) as error:
            unavailable[case] = [dict(reason=type(error).__name__, detail=str(error))]
            continue
        print(f"FINCH {case}: validating {len(after[2])} published queries", flush=True)
        result, errors = evaluate(case, workbooks, before, after, protocol)
        results[case] = dict(result, business_type=row["business_type"])
        diagnostics[case] = errors
        corpus.update(result["counts"])
        for label, counter in result["totals"].items():
            totals.setdefault(label, Counter()).update(counter)
        print(f"FINCH {case}: {result['counts']['outputs']} current formula queries", flush=True)
    if not results:
        raise ValueError("No eligible FINCH cases could be measured")
    prices = protocol["credits"]["settled_value"]
    for total in totals.values():
        total["total_at_prices"] = {str(q): total["fixed_cost"] + q * total["settled"] for q in prices}
    return dict(cases=results, corpus=corpus, totals=totals, unavailable=unavailable), diagnostics


def check_cases(cases):
    manifest = assets.verify()
    protocol = json.loads(assets.PROTOCOL.read_text())
    summary, trace = [json.loads(path.read_text()) for path in (REPORT, TRACE)]
    for case in cases:
        row = manifest["cases"][case]
        workbooks = row["workbooks"]
        before, after = prepare(workbooks, protocol["limits"]["provenance_cache_max_cells"])
        data, errors = evaluate(case, workbooks, before, after, protocol)
        expected = summary["cases"][case]
        actual = dict(data, business_type=row["business_type"])
        if json.loads(json.dumps(actual)) != expected or json.loads(json.dumps(errors)) != trace[case]:
            raise ValueError(f"FINCH case {case} did not reproduce")
    print(f"Reproduced {len(cases)} selected registered workbook pairs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--record", action="store_true")
    modes.add_argument("--check-case", action="append")
    args = parser.parse_args()
    if not args.record and hashes() != json.loads(SEAL.read_text()):
        raise ValueError("The FINCH release experiment changed")
    if args.check_case:
        check_cases(args.check_case)
        parser.exit()
    result, trace = json.loads(json.dumps(measure()))
    if args.record:
        save(REPORT, result)
        save(TRACE, trace)
        save(SEAL, hashes())
    elif result != json.loads(REPORT.read_text()) or trace != json.loads(TRACE.read_text()):
        raise ValueError("The FINCH release comparison did not reproduce")
    print(json.dumps(result["corpus"], indent=2))
