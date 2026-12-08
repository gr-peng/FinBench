"""Measure backend and adapter boundaries for negative capability declarations."""

import argparse
import json
from pathlib import Path
import subprocess
import tempfile
import time


def worker(pipe, recipe_path):
    import uno
    from com.sun.star.beans import PropertyValue
    from com.sun.star.connection import NoConnectException

    root = uno.getComponentContext()
    resolver = root.ServiceManager.createInstanceWithContext("com.sun.star.bridge.UnoUrlResolver", root)
    for i in range(80):
        try:
            remote = resolver.resolve(f"uno:pipe,name={pipe};urp;StarOffice.ComponentContext")
            break
        except NoConnectException:
            if i == 79:
                raise
            time.sleep(.1)
    desktop = remote.ServiceManager.createInstanceWithContext("com.sun.star.frame.Desktop", remote)
    schedule = json.loads(recipe_path.read_text())

    def prop(name, value):
        return PropertyValue(Name=name, Value=value)

    def read(document):
        values = {}
        document.calculateAll()
        sheet = document.Sheets.getByName("Evidence")
        for family, address in (("sheet_here", "A1"), ("system_metadata", "A2")):
            cell = sheet.getCellRangeByName(address)
            values[family] = ({"error": f"calc:{cell.getError()}"} if cell.getError()
                              else cell.getValue() if family == "sheet_here" else cell.getString())
        return values

    seen, native = {}, {}
    for item in schedule["items"]:
        document = desktop.loadComponentFromURL(Path(item["file"]).as_uri(), "_blank", 0,
                                                 (prop("Hidden", True), prop("ReadOnly", True),
                                                  prop("MacroExecutionMode", 0), prop("UpdateDocMode", 0)))
        if document is None:
            raise ValueError("Calc could not load the registered workbook")
        try:
            seen[item["id"]] = {"xlsx": read(document)}
        finally:
            document.close(True)
        order = int(item["id"].split("/")[1])
        if order not in native:
            doc = desktop.loadComponentFromURL("private:factory/scalc", "_blank", 0, (prop("Hidden", True),))
            if doc is None:
                raise ValueError("Calc could not start the native formula adapter")
            try:
                doc.Sheets.insertNewByName("Evidence", order - 1)
                sheet = doc.Sheets.getByName("Evidence")
                sheet.getCellRangeByName("A1").setFormula("=SHEET()")
                sheet.getCellRangeByName("A2").setFormula('=INFO("system")')
                native[order] = read(doc)
            finally:
                doc.close(True)
        seen[item["id"]]["native"] = native[order]
    Path(schedule["output"]).write_text(json.dumps(seen))
    desktop.terminate()


def probe_hf(module):
    code = """
const {HyperFormula} = require(process.argv[1]);
const w = HyperFormula.buildFromSheets({Input:[[1]], Evidence:[['=SHEET()'],['=INFO("system")'],['=CELL("filename",Input!A1)']]}, {licenseKey:'gpl-v3'});
const names = new Set(w.getAvailableFunctions().map(x=>x.canonicalName));
const outputs = {};
for (const [i,f] of ['sheet_here','system_metadata','filename'].entries()) {
    const v=w.getCellValue({sheet:w.getSheetId('Evidence'),row:i,col:0});
    outputs[f]=typeof v==='object'&&v!==null?{error:'hf:'+v.type}:v;
}
const functionApi = new Set(w.getRegisteredFunctionNames());
const watched=['SHEET','INFO','CELL'];
console.log(JSON.stringify({
  version:HyperFormula.version, outputs,
  registered:watched.filter(x=>functionApi.has(x)),
  available:watched.filter(x=>names.has(x)),
  listedCount:names.size
}));
w.destroy();
"""
    result = subprocess.run(["node", "-e", code, str(module)], text=True, check=True, capture_output=True, timeout=30)
    return json.loads(result.stdout)


def probe_calc(temp, items):
    plan, output = temp / "probe_plan.json", temp / "probe_values.json"
    plan.write_text(json.dumps(dict(items=items, output=str(output))))
    pipe = temp.name
    profile = (temp / "profile").as_uri()
    binary = subprocess.check_output(["libreoffice", "--version"], text=True, timeout=10).strip()
    with subprocess.Popen(
            ["libreoffice", f"-env:UserInstallation={profile}", "--headless", "--norestore",
             "--nodefault", f"--accept=pipe,name={pipe};urp;StarOffice.ServiceManager"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) as process:
        try:
            subprocess.run(["/usr/bin/python3", str(Path(__file__).resolve()), "--worker",
                            "--pipe", pipe, "--recipe", str(plan)], check=True, timeout=60)
        finally:
            if process.poll() is None:
                process.terminate()
    return dict(version=binary, workbooks=json.loads(output.read_text()))


def measure(module):
    from openpyxl import load_workbook
    import finch_effect_discovery_experiment as study

    spec = study.load(study.DATA / "finch_negative_capability_protocol.json")
    corpus = study.study.assets.verify()
    with tempfile.TemporaryDirectory(prefix="finch-negative-") as scratch:
        target = Path(scratch)
        items = []
        for case in spec["native_calibration_cases"]:
            asset = corpus["cases"][case]["workbooks"][0]["name"]
            for order in (1, 2):
                name = f"{case}/{order}"
                book = load_workbook(study.study.assets.ASSETS / asset, keep_links=False)
                try:
                    probe = book.create_sheet("Evidence", order - 1)
                    probe["A1"] = "=SHEET()"
                    probe["A2"] = '=INFO("system")'
                    filename = target / f"{case}_{order}.xlsx"
                    book.save(filename)
                finally:
                    book.close()
                items.append(dict(id=name, file=str(filename)))
        return dict(calc=probe_calc(target, items), hyperformula=probe_hf(module))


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
        import finch_effect_discovery_experiment as study

        output = study.study.RESULTS / "finch_negative_provider_probes.json"
        values = measure(args.node_module)
        study.study.save(output, values)
        print(json.dumps(values, indent=2))
