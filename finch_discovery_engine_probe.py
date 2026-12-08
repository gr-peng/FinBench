"""Check Calc's native CELL/ROW results independently of the XLSX adapter."""

import argparse
import json
from pathlib import Path
import re
import subprocess
import tempfile
import time


def worker(pipe, plan_path):
    import uno
    from com.sun.star.beans import PropertyValue
    from com.sun.star.connection import NoConnectException

    context = uno.getComponentContext()
    resolver = context.ServiceManager.createInstanceWithContext("com.sun.star.bridge.UnoUrlResolver", context)
    for i in range(80):
        try:
            remote = resolver.resolve(f"uno:pipe,name={pipe};urp;StarOffice.ComponentContext")
            break
        except NoConnectException:
            if i == 79:
                raise
            time.sleep(0.1)
    desktop = remote.ServiceManager.createInstanceWithContext("com.sun.star.frame.Desktop", remote)
    plan = json.loads(plan_path.read_text())
    result = {}
    for name, order in (("source_one", 1), ("source_two", 2)):
        options = (PropertyValue(Name="Hidden", Value=True),)
        doc = desktop.loadComponentFromURL("private:factory/scalc", "_blank", 0, options)
        try:
            doc.Sheets.insertNewByName(name, order - 1)
            sheet = doc.Sheets.getByName(name)
            probe = sheet.getCellRangeByName("B3")
            probe.setFormula('=CELL("filename";A1)')
            row = sheet.getCellRangeByName("B4")
            row.setFormula("=ROW()")
            sheet_index = sheet.getCellRangeByName("B5")
            sheet_index.setFormula("=SHEET()")
            info = sheet.getCellRangeByName("B6")
            info.setFormula('=INFO("system")')
            target = Path(plan["directory"]) / f"{name}.ods"
            doc.storeAsURL(target.as_uri(), (PropertyValue(Name="FilterName", Value="calc8"),))
            doc.calculateAll()
            cells = (probe, row, sheet_index, info)
            result[name] = dict(location=probe.getString(), row=row.getValue(), sheet=sheet_index.getValue(),
                                system=info.getString(), errors=[c.getError() for c in cells])
        finally:
            doc.close(True)
    Path(plan["output"]).write_text(json.dumps(result))
    desktop.terminate()


def measure():
    with tempfile.TemporaryDirectory(prefix="finch-discovery-native-") as scratch:
        temp = Path(scratch)
        file, output = temp / "plan.json", temp / "output.json"
        file.write_text(json.dumps(dict(directory=scratch, output=str(output))))
        pipe = temp.name
        edition = subprocess.check_output(["libreoffice", "--version"], text=True, timeout=10).strip()
        with subprocess.Popen(
                ["libreoffice", f"-env:UserInstallation={(temp / 'profile').as_uri()}", "--headless", "--norestore",
                 "--nodefault", f"--accept=pipe,name={pipe};urp;StarOffice.ServiceManager"],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) as server:
            try:
                subprocess.run(["/usr/bin/python3", str(Path(__file__).resolve()), "--worker",
                                "--pipe", pipe, "--plan", str(file)], check=True, timeout=45)
            finally:
                if server.poll() is None:
                    server.terminate()
        result = json.loads(output.read_text())
    for name, row in result.items():
        value = row.pop("location")
        matched = re.fullmatch(r"'(file:[^']+)'#\$?'?([^']+)'?", value)
        row["filename_shape"] = bool(matched and matched[1].endswith(name + ".ods") and matched[2] == name)
    return dict(engine=edition, probes=result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--pipe")
    parser.add_argument("--plan", type=Path)
    args = parser.parse_args()
    if args.worker:
        worker(args.pipe, args.plan)
    else:
        import finch_release_experiment as study

        result = measure()
        study.save(study.RESULTS / "finch_discovery_native_probe.json", result)
        print(json.dumps(result, indent=2))
