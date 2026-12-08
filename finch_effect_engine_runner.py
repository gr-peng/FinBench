"""Exercise two real spreadsheet engines on pinned FINCH-derived interventions."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
from shutil import copyfile
import subprocess
import tempfile
import time
from urllib.parse import unquote


def worker(pipe, recipe):
    import uno
    from com.sun.star.beans import PropertyValue
    from com.sun.star.connection import NoConnectException

    def prop(name, value):
        return PropertyValue(Name=name, Value=value)

    context = uno.getComponentContext()
    resolver = context.ServiceManager.createInstanceWithContext("com.sun.star.bridge.UnoUrlResolver", context)
    for number in range(80):
        try:
            remote = resolver.resolve(f"uno:pipe,name={pipe};urp;StarOffice.ComponentContext")
            break
        except NoConnectException:
            if number == 79:
                raise
            time.sleep(.1)
    desktop = remote.ServiceManager.createInstanceWithContext("com.sun.star.frame.Desktop", remote)
    manifest = json.loads(recipe.read_text())
    observations = {}
    for item in manifest["scenarios"]:
        path = Path(item["path"])
        path.parent.mkdir(parents=True, exist_ok=True)
        copyfile(item["staged"], path)
        doc = desktop.loadComponentFromURL(path.as_uri(), "_blank", 0,
                                           (prop("Hidden", True), prop("ReadOnly", True),
                                            prop("MacroExecutionMode", 0), prop("UpdateDocMode", 0)))
        if doc is None:
            raise ValueError("Could not open controlled workbook")
        try:
            doc.calculateAll()
            by_formula = {}
            for family, (sheet, address) in item["locations"].items():
                cell = doc.Sheets.getByName(sheet).getCellRangeByName(address)
                if cell.getError():
                    by_formula[family] = {"error": f"calc:{cell.getError()}"}
                elif family == "filename":
                    by_formula[family] = cell.getString()
                else:
                    by_formula[family] = cell.getValue()
            observations[item["id"]] = by_formula
        finally:
            doc.close(True)
    Path(manifest["output"]).write_text(json.dumps(observations) + "\n")
    desktop.terminate()


def calc(temp, scenarios):
    recipe = temp / "calc_recipe.json"
    output = temp / "calc_observations.json"
    recipe.write_text(json.dumps(dict(scenarios=scenarios, output=str(output))))
    pipe = temp.name
    profile = (temp / "profile").as_uri()
    version = subprocess.check_output(["libreoffice", "--version"], text=True, timeout=10).strip()
    with subprocess.Popen(
            ["libreoffice", f"-env:UserInstallation={profile}", "--headless", "--norestore",
             "--nodefault", f"--accept=pipe,name={pipe};urp;StarOffice.ServiceManager"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) as server:
        try:
            subprocess.run(["/usr/bin/python3", str(Path(__file__).resolve()), "--worker",
                            "--pipe", pipe, "--recipe", str(recipe)], timeout=100, check=True)
        finally:
            if server.poll() is None:
                server.terminate()
    return version, json.loads(output.read_text())


def hf(scenarios, module):
    payload = json.dumps(scenarios)
    program = """
const {HyperFormula} = require(process.argv[1]);
const fs = require('fs');
const scenarios = JSON.parse(fs.readFileSync(0, 'utf8'));
const results = {};
for (const item of scenarios) {
  const workbook = HyperFormula.buildFromSheets(item.contents, {licenseKey: 'gpl-v3'});
  const observed = {};
  for (const [family, [sheet, row, col]] of Object.entries(item.coords)) {
    const value = workbook.getCellValue({sheet: workbook.getSheetId(sheet), row: row - 1, col: col - 1});
    observed[family] = typeof value === 'object' && value !== null ? {error: 'hf:' + value.type} : value;
  }
  results[item.id] = observed;
  workbook.destroy();
}
console.log(JSON.stringify({version: HyperFormula.version, results}));
"""
    result = subprocess.run(["node", "-e", program, str(module)], input=payload,
                            text=True, capture_output=True, check=True, timeout=65)
    output = json.loads(result.stdout)
    if output["version"] != "3.5.0":
        raise ValueError("Unregistered HyperFormula engine")
    return output["version"], output["results"]


def variant(name, seed):
    base = dict(directory="allocation", basename="book", referenced_sheet="Inputs", query_sheet="Review",
                query_row=12, query_col=3, ref_row=2, ref_col=2, sheet_order=2, cell_value=seed)
    options = dict(directory="archive", basename="rebased", referenced_sheet="Source", query_sheet="Audit",
                   query_row=15, query_col=4, ref_row=5, ref_col=6, sheet_order=1, cell_value=seed + 7)
    definitions = dict(base=(), cross_workbook_same_value=(), correlated=tuple(options), layout_mix=("query_sheet", "query_row", "sheet_order"),
                       save_mix=("directory", "basename", "ref_row"), reference_mix=("ref_row", "ref_col", "cell_value"))
    edits = definitions.get(name, (name,))
    return {**base, **{part: options[part] for part in edits}}


def put(array, row, col, data):
    while len(array) < row:
        array.append([])
    while len(array[row - 1]) < col:
        array[row - 1].append(None)
    array[row - 1][col - 1] = data


def scenario(temp, case, name, source, fields):
    from openpyxl import Workbook
    from openpyxl.utils.cell import get_column_letter

    f = fields
    q, rs = f["query_sheet"], f["referenced_sheet"]
    input_cell = f"'{rs}'!{get_column_letter(f['ref_col'])}{f['ref_row']}"
    formulas = {"filename": f'=CELL("filename",{input_cell})', "row_here": "=ROW()", "column_here": "=COLUMN()",
                "row_ref": f"=ROW({input_cell})", "column_ref": f"=COLUMN({input_cell})", "sheet_here": "=SHEET()",
                "reference_value": "=" + input_cell}
    order = (q, rs) if f["sheet_order"] == 1 else (rs, q)
    workbook = Workbook()
    workbook.remove(workbook.active)
    contents = {sheet: [] for sheet in order}
    sheets = {sheet: workbook.create_sheet(sheet) for sheet in order}
    locations, coords = {}, {}
    for index, (family, expression) in enumerate(formulas.items()):
        row, col = f["query_row"] + index, f["query_col"]
        address = f"{get_column_letter(col)}{row}"
        sheets[q].cell(row, col, expression)
        put(contents[q], row, col, expression)
        locations[family] = [q, address]
        coords[family] = [q, row, col]
    sheets[rs].cell(f["ref_row"], f["ref_col"], f["cell_value"])
    put(contents[rs], f["ref_row"], f["ref_col"], f["cell_value"])
    output = temp / "views" / case / f["directory"] / f'{f["basename"]}.xlsx'
    staged = temp / "staged" / case / f"{name}.xlsx"
    staged.parent.mkdir(parents=True, exist_ok=True)
    workbook.save(staged)
    workbook.close()
    return dict(id=f"{case}/{name}", case=case, name=name, path=str(output), staged=str(staged), locations=locations, coords=coords,
                contents=contents, context=dict(f, workbook_id=source))


def normalize_filename(value):
    # Calc local CELL filename: quoted file URI followed by # and a sheet label.
    match = re.fullmatch(r"'(file:[^']+)'#\$?'?([^']+)'?", value)
    if not match:
        raise ValueError("Unrecognized Calc filename receipt shape")
    uri, sheet = match.groups()
    path = Path(unquote(uri.removeprefix("file://")))
    return {"workbook_id": path.parent.parent.name, "directory": path.parent.name,
            "basename": path.stem, "referenced_sheet": sheet}


def acquire(module):
    import finch_release_experiment as study

    protocol = json.loads((study.assets.DATA / "finch_effect_discovery_protocol.json").read_text())
    assets = study.assets.verify()
    ids = protocol["development_cases"] + protocol["holdout_cases"]
    with tempfile.TemporaryDirectory(prefix="finch-effects-") as scratch:
        temp = Path(scratch)
        scenarios = []
        seeds = {case: int(assets["cases"][case]["workbooks"][0]["sha256"][:8], 16) % 1000 for case in ids}
        for case in ids:
            set_name = "development_cases" if case in protocol["development_cases"] else "holdout_cases"
            base = protocol[set_name][0]
            for name in protocol["variants"]:
                seed = seeds[base if name == "cross_workbook_same_value" else case]
                scenarios.append(scenario(temp, case, name, case, variant(name, seed)))
        v1, first = calc(temp, scenarios)
        v2, second = hf(scenarios, module)
        rows = []
        for item in scenarios:
            key = item["id"]
            answers = {"calc": first[key], "hyperformula": second[key]}
            if isinstance(answers["calc"]["filename"], str):
                answers["calc"]["filename"] = normalize_filename(answers["calc"]["filename"])
            rows.append(dict(id=key, case=item["case"], name=item["name"], context=item["context"], answers=answers))
    return dict(versions={"calc": v1, "hyperformula": v2}, rows=rows,
                counts=Counter((row["case"] in ids[:len(protocol["development_cases"])]) for row in rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--pipe")
    parser.add_argument("--recipe", type=Path)
    parser.add_argument("--node-module", type=Path, default=Path("/tmp/finch-provider-node/node_modules/hyperformula"))
    args = parser.parse_args()
    if args.worker:
        worker(args.pipe, args.recipe)
    else:
        import finch_release_experiment as study

        artifact = study.RESULTS / "finch_effect_provider_observations.json"
        result = json.loads(json.dumps(acquire(args.node_module)))
        study.save(artifact, result)
        print(result["versions"], len(result["rows"]))
