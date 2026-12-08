"""Independently recalculate the two FINCH pilot workbook pairs with LibreOffice."""

import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
import tempfile
import time


def worker(pipe, recipe_path):
    import uno
    from com.sun.star.beans import PropertyValue
    from com.sun.star.connection import NoConnectException

    def prop(name, value):
        return PropertyValue(Name=name, Value=value)

    context = uno.getComponentContext()
    resolver = context.ServiceManager.createInstanceWithContext("com.sun.star.bridge.UnoUrlResolver", context)
    for attempt in range(60):
        try:
            remote = resolver.resolve(f"uno:pipe,name={pipe};urp;StarOffice.ComponentContext")
            break
        except NoConnectException:
            if attempt == 59:
                raise
            time.sleep(0.1)
    desktop = remote.ServiceManager.createInstanceWithContext("com.sun.star.frame.Desktop", remote)
    for source, target in json.loads(recipe_path.read_text()):
        doc = desktop.loadComponentFromURL(Path(source).as_uri(), "_blank", 0,
                                          (prop("Hidden", True), prop("ReadOnly", True),
                                           prop("MacroExecutionMode", 0), prop("UpdateDocMode", 0)))
        if doc is None:
            raise ValueError("Independent engine could not load the source workbook")
        try:
            doc.calculateAll()
            doc.storeAsURL(Path(target).as_uri(), (prop("FilterName", "Calc MS Excel 2007 XML"),
                                                  prop("Overwrite", True)))
        finally:
            doc.close(True)
    desktop.terminate()


def measure():
    import finch_release_experiment as study

    result = {}
    regular = study.assets.verify()
    with tempfile.TemporaryDirectory(prefix="finch-calc-") as location:
        temp = Path(location)
        pipe = temp.name
        recipe = temp / "recipe.json"
        pairs = []
        for case in ("0", "2"):
            pilot = regular["cases"][case]["workbooks"]
            for book in pilot:
                source = (study.assets.ASSETS / book["name"]).resolve()
                pairs.append((str(source), str(temp / source.name)))
        recipe.write_text(json.dumps(pairs))
        profile = (temp / "profile").as_uri()
        version = subprocess.check_output(["libreoffice", "--version"], text=True, timeout=10).strip()
        with subprocess.Popen(
                ["libreoffice", f"-env:UserInstallation={profile}", "--headless", "--norestore",
                 "--nodefault", f"--accept=pipe,name={pipe};urp;StarOffice.ServiceManager"],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) as server:
            try:
                subprocess.run(["/usr/bin/python3", str(Path(__file__).resolve()), "--worker",
                                "--pipe", pipe, "--recipe", str(recipe)], check=True, timeout=45)
            finally:
                if server.poll() is None:
                    server.terminate()
        for source, target in pairs:
            _, cached, catalogue = study.r.read_workbook(Path(source), 300000)
            _, checked, _ = study.r.read_workbook(Path(target), 300000)
            counts = Counter(checked=len(catalogue))
            for address in catalogue:
                if address not in checked:
                    counts["missing"] += 1
                else:
                    same = study.r.agrees(cached[address].content, checked[address].content)
                    counts.update(agrees=same, disagrees=not same)
            result[Path(source).name] = counts
    return dict(engine=version, workbooks=result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--pipe")
    parser.add_argument("--recipe", type=Path)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    if args.worker:
        worker(args.pipe, args.recipe)
    else:
        data = measure()
        target = Path(__file__).parent / "native_route_results" / "finch_release_engine_audit.json"
        if args.record and not target.exists():
            target.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
        elif json.loads(target.read_text()) != data:
            raise ValueError("The independent spreadsheet checks did not reproduce")
        print(json.dumps(data, indent=2))
