"""Learn and reauthorise a workbook-wide filename receipt for scoped CELL formulas."""

import argparse
from collections import Counter
import json
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

import finch_release_experiment as study
from campus_api import Campus, FLASH, cost

REPORT = study.RESULTS / "finch_ambient_repair.json"
MODEL = study.RESULTS / "finch_ambient_repair_model.json"
CASE = "155"
DECLARATION = "xlsx.filename_prefix+referenced_sheet"
PROMPT = (
    'Return only one JSON object with keys "rule" and "renewal". An Excel receipt says '
    'CELL("filename", reference) returns the file containing the explicit reference as text. '
    'Old checked outputs have the layout [one common workbook path and filename prefix][actual referenced sheet], '
    'including receipts for distinct sheets. The formula bytes and reference cells are unchanged in a newer workbook '
    'generation. Which candidate should a provider register? Rule candidates: "raw_cell_only", '
    '"xlsx.filename_prefix+referenced_sheet", "same_sheet_text". Renewal candidates: "per_formula", '
    '"per_workbook_generation", "never". The approximate contents of the paths are not public to this decision.'
)


def display_sheets(path):
    with ZipFile(path) as file:
        root = ElementTree.fromstring(file.read("xl/workbook.xml"))
    return {node.attrib["name"].casefold(): node.attrib["name"]
            for node in root.findall("{*}sheets/{*}sheet")}


def reference(raw, target):
    if raw.kind != "f":
        return None
    try:
        tree = study.r.formula.parse(raw.content)
        if tree[:2] != ("function", "CELL"):
            return None
        args = tree[2]
        if len(args) != 2 or args[0] != ("lit", "filename") or args[1][0] != "ref":
            return None
        key, = study.r.formula.addresses(args[1][1], target[0], 1)
        return key[0].casefold()
    except (ValueError, TypeError):
        return None


def split(value, sheet):
    if not isinstance(value, str) or not value.endswith("]" + sheet):
        raise ValueError("Receipt does not attest the declared workbook-sheet format")
    base = value[:-len(sheet)]
    if "[" not in base or base.index("[") >= len(base) - 2:
        raise ValueError("Receipt does not contain a workbook identity prefix")
    return base


def selected(raw, sheets):
    result = {}
    for address, atom in raw.items():
        key = reference(atom, address)
        if key in sheets:
            result[address] = sheets[key]
    return result


def measure():
    corpus = study.assets.verify()
    pair = corpus["cases"][CASE]["workbooks"]
    earlier, later = study.prepare(pair, 300000)
    old_sheets, new_sheets = [display_sheets(study.assets.ASSETS / x["name"]) for x in pair]
    old_contract = selected(earlier[0], old_sheets)
    old_prefix = {split(earlier[1][k].content, name) for k, name in old_contract.items() if k in earlier[1]}
    if len(old_prefix) != 1 or len(set(old_contract.values())) < 2:
        raise ValueError("The historical evidence failed the declared cross-sheet contract")
    old_id, new_id = [w["sha256"] for w in pair]
    provider = study.r.Provider(study.FIXTURE_KEY, CASE, earlier[0], old_id, new_id, later[0], later[1])
    client = study.r.Session(provider, study.FIXTURE_KEY, CASE, old_id, new_id, 40000, channel="cell")
    candidates = {key: new_sheets[name.casefold()] for key, name in old_contract.items()
                  if not client.dirty(key) and name.casefold() in new_sheets}
    if not candidates:
        raise ValueError("No certified call shape survived")
    anchor = min(candidates)
    settlement = client.read(anchor, "settled").content
    new_prefix = split(settlement, candidates[anchor])
    guesses = {key: new_prefix + sheet for key, sheet in candidates.items()}
    differences = Counter(old_formula_scope_reused=len(candidates),
                          per_formula_reads=len(candidates),
                          generation_anchor_reads=provider.calls["settled"],
                          old_context_wrong=sum(next(iter(old_prefix)) + name != later[1][k].content
                                                for k, name in candidates.items()),
                          new_context_wrong=sum(later[1][k].content != guess for k, guess in guesses.items()))
    return dict(case=CASE, observed_sheets=len(set(old_contract.values())), scope="one_workbook_generation",
                formula=DECLARATION, provider_rule="registered_xlsx_desktop_filename_shape",
                experiment="the cell-change manifest is already held, marginal settlement reads are compared",
                counts=differences, version_changed=next(iter(old_prefix)) != new_prefix)


def live():
    if not MODEL.exists():
        reply = Campus(FLASH).complete(PROMPT, "finch-propose-ambient-evidence-contract", limit=320)
        study.save(MODEL, dict(prompt=PROMPT, reply=reply))


def score():
    data = json.loads(MODEL.read_text())
    if data["prompt"] != PROMPT:
        raise ValueError("The contract proposal does not bind the actual prompt")
    reply = data["reply"]
    try:
        proposal = json.loads(reply["text"].strip().removeprefix("```json").removesuffix("```"))
    except (ValueError, AttributeError, TypeError):
        proposal = {}
    return dict(proposal=proposal, registered=proposal == {
        "rule": DECLARATION, "renewal": "per_workbook_generation"},
        cost=cost(reply["usage"]["prompt_tokens"], reply["usage"]["completion_tokens"], FLASH))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--live", action="store_true")
    actions.add_argument("--record", action="store_true")
    args = parser.parse_args()
    if args.live:
        live()
    else:
        result = measure()
        if MODEL.exists():
            result["model"] = score()
        if args.record:
            study.save(REPORT, result)
        elif REPORT.exists() and result != json.loads(REPORT.read_text()):
            raise ValueError("Ambient receipt comparison did not reproduce")
        print(json.dumps(result, indent=2))
