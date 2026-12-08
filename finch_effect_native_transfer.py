"""Validate learned effect keys in complete, previously unseen FINCH workbooks."""

import argparse
from pathlib import Path
import tempfile

from openpyxl import load_workbook
from openpyxl.utils.cell import coordinate_from_string, quote_sheetname, column_index_from_string

import finch_effect_discovery_experiment as experiment
import finch_effect_engine_runner as engines


def build(location, case, source, mode):
    book = load_workbook(source, keep_links=False)
    try:
        available = []
        for sheet in book.worksheets:
            candidates = [cell for cell in sheet._cells.values() if type(cell.value) in (int, float)
                          and cell.value != 0 and cell.row < 500 and cell.column < 50]
            if candidates:
                cell = min(candidates, key=lambda x: (x.row, x.column))
                available.append((sheet.title, cell.coordinate, cell.value))
                if len(available) == 2:
                    break
        if len(available) != 2:
            raise ValueError("The held FINCH workbook needs two original numeric source sheets")
        name, coord, input_value = available[int(mode == "source_switch")]
        probe_name = "EvidenceCheckAudit" if mode == "query_rename" else "EvidenceCheck"
        probe_index = 0 if mode == "tab_order" else len(book.worksheets)
        probe = book.create_sheet(probe_name, probe_index)
        ref = f"{quote_sheetname(name)}!{coord}"
        references = {"filename": f'=CELL("filename",{ref})', "row_here": "=ROW()",
                      "column_here": "=COLUMN()", "row_ref": f"=ROW({ref})",
                      "column_ref": f"=COLUMN({ref})", "sheet_here": "=SHEET()", "reference_value": "=" + ref}
        row, col = (17, 5) if mode == "query_move" else (12, 3)
        locations = {}
        for i, (family, expression) in enumerate(references.items()):
            cell = probe.cell(row + i, col, expression)
            locations[family] = [probe_name, cell.coordinate]
        directory = "archive" if mode == "mount" else "allocation"
        title = "revised" if mode == "rename" else "native"
        path = location / "views" / case / directory / (title + ".xlsx")
        destination = location / "staged" / case / (mode + ".xlsx")
        destination.parent.mkdir(parents=True, exist_ok=True)
        book.save(destination)
        ref_col, ref_row = coordinate_from_string(coord)
        context = dict(directory=directory, basename=title, referenced_sheet=name, query_sheet=probe_name,
                       query_row=row, query_col=col, ref_row=ref_row, ref_col=column_index_from_string(ref_col),
                       sheet_order=probe_index + 1, cell_value=input_value, workbook_id=case)
        return dict(id=f"{case}/native/{mode}", case=case, name=mode,
                    staged=str(destination), path=str(path), locations=locations, context=context)
    finally:
        book.close()


def measure():
    protocol, versions, develop, _ = experiment.data()
    authorities = experiment.rules.trusted_support([r for r in develop if r["name"] in ("base", "correlated")],
                                                   protocol["families"])
    main = experiment.load(experiment.REPORT)
    latest = max(protocol["batched_active_budgets"])
    learned = main["metrics"][f"batched_audit/{latest}"]["rules"]
    corpus = experiment.study.assets.verify()
    test_cases = [
        (case, experiment.study.assets.ASSETS / corpus["cases"][case]["workbooks"][0]["name"])
        for case in ("0", "2")
    ]
    with tempfile.TemporaryDirectory(prefix="finch-native-") as temp:
        scratch = Path(temp)
        samples = [build(scratch, case, source, mode) for case, source in test_cases
                   for mode in ("base", "mount", "rename", "query_rename", "query_move", "source_switch", "tab_order")]
        installed, observed = engines.calc(scratch, samples)
        if versions["calc"] != installed:
            raise ValueError("The registered native provider changed")
        for sample in samples:
            answer = observed[sample["id"]]
            if isinstance(answer["filename"], str):
                answer["filename"] = engines.normalize_filename(answer["filename"])
            sample["answers"] = {"calc": answer}

    out = {}
    for name, hypothesis in (("always_refresh", {}), ("learned", learned)):
        source = experiment.rules.Source(samples, versions)
        registry = {f: experiment.rules.freeze(f, keys, authorities[f], versions) for f, keys in hypothesis.items()}
        evaluator = experiment.rules.Cache(source, registry)
        errors = 0
        for sample in samples:
            for family in protocol["families"]:
                returned = evaluator.run(sample["id"], "calc", family, sample["context"])
                errors += returned != sample["answers"]["calc"][family]
        out[name] = dict(evaluator.stats, wrong=errors)
    return dict(provider=installed, cases=[x[0] for x in test_cases], workbook_variants=len(samples),
                queries=len(samples) * len(protocol["families"]), metrics=out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    report = experiment.study.RESULTS / "finch_effect_native_transfer.json"
    result = measure()
    if args.record:
        experiment.study.save(report, result)
    elif result != experiment.load(report):
        raise ValueError("The native workbook transfer changed")
    print(result)
