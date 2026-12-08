"""Replay cash-flow basis changes with independent source and amount probes."""

import argparse
import json
import re
from collections import Counter
from dataclasses import dataclass
from decimal import Decimal

from build_data import DATA
from fcf_definition_evolution import load_source
from fcf_patch_transfer import base_key
from native_route_bench import OUT as RESULTS
from sec_html_index import digest

SOURCES = DATA / "fcf_basis"
OUT = RESULTS / "fcf_base_evolution.json"
RESPONSES = RESULTS / "fcf_base_observation_responses.jsonl"
COSTS = {"current": 1, "comparison": 2, "source_role": 3}
PASSAGES = {
    "ct23": r"the definition for Free Cash Flow was revised to utilize cash provided by \(used for\) operating activities .{0,4}continuing operations",
    "au25q1": r"operating cash flow is defined as net cash flow from operating activities, plus repayment of loans advanced to joint ventures, less dividends paid to non-\s*controlling interests",
    "nv23": r"Effective January 1, 2023, Novartis revised its definition of free cash flow, to define free cash flow as net cash flows from operating activities less purchases of property, plant and equipment",
}


@dataclass(frozen=True)
class Recipe:
    """A signed sum bound to one table and economic basis."""

    inputs: tuple[int, ...]
    reported: int | None = None
    subtotal: tuple[int, int] | None = None


@dataclass(frozen=True)
class Pair:
    source: str
    table: int
    columns: tuple[int, int]
    choices: dict[str, Recipe]
    physical: bool = False


def corteva(source, table=79):
    return Pair(
        source,
        table,
        (0, 1),
        {
            "all operations": Recipe((22, 24)),
            "continuing operations": Recipe((20, 24)),
        },
    )


def anglogold(source, table):
    return Pair(
        source,
        table,
        (0, 1),
        {
            "IFRS cash flow from operating activities less capital expenditure": Recipe(
                (6, 10)
            ),
            "issuer-defined free cash flow": Recipe(
                (6, 7, 8, 10), reported=11, subtotal=(9, 3)
            ),
        },
    )


def novartis(source, table, rows):
    continuing, total, own_fcf, full_fcf = rows
    return Pair(
        source,
        table,
        (6, 12),
        {
            "continuing operations": Recipe((6, continuing), reported=own_fcf),
            "all operations": Recipe((total, continuing + 4), reported=full_fcf),
        },
        physical=True,
    )


PAIRS = {
    "corteva_adoption": corteva("ct23"),
    "corteva_followup": corteva("ct24"),
    "anglogold_adoption": anglogold("au25q1", 112),
    "anglogold_followup": anglogold("au25q2", 148),
    "novartis_annual": novartis("nv24", 54, (14, 10, 30, 34)),
    "novartis_quarter": novartis("nv24", 53, (12, 8, 28, 30)),
}
FORWARD = {
    "corteva_adoption": "corteva_followup",
    "anglogold_adoption": "anglogold_followup",
}
GOLD = {
    "corteva_adoption": (("1174", "267"), ("1214", "307")),
    "corteva_followup": (("1548", "1174"), ("1699", "1214")),
    "anglogold_adoption": (("422", "12"), ("403", "57")),
    "anglogold_followup": (("668", "170"), ("535", "215")),
    "novartis_annual": (("16253", "13160"), ("16253", "13179")),
    "novartis_quarter": (("3635", "2141"), ("3635", "2141")),
}


def load():
    raw = (SOURCES / "sources.json").read_bytes()
    files = json.loads(raw)
    docs = {
        k: load_source(
            spec,
            spec["accession"],
            SOURCES,
            include_table_context=k in ("ct23", "ct24"),
        )
        for k, spec in files.items()
    }
    return docs, files, digest(raw)


def proof_row(doc, table, index, columns, physical):
    row = doc.rows[f"{table}:{index}"]
    by_col = (
        {cell.column: cell for cell in row.entries}
        if physical
        else dict(enumerate(row.entries))
    )
    return {
        "label": row.label,
        "entries": [doc.receipt(by_col[c]) for c in columns],
    }


def component(row, ordinal):
    return Decimal(row["entries"][ordinal]["value"])


def calculated(doc, pair, recipe):
    inputs = [
        proof_row(doc, pair.table, i, pair.columns, pair.physical)
        for i in recipe.inputs
    ]
    values = [
        sum(component(row, i) for row in inputs) for i in range(len(pair.columns))
    ]
    reported = (
        proof_row(doc, pair.table, recipe.reported, pair.columns, pair.physical)
        if recipe.reported is not None
        else None
    )
    if reported and any(x != component(reported, i) for i, x in enumerate(values)):
        raise ValueError(f"Arithmetic mismatch in {pair.source}")
    subtotal = None
    if recipe.subtotal is not None:
        idx, count = recipe.subtotal
        subtotal = proof_row(doc, pair.table, idx, pair.columns, pair.physical)
        if any(
            sum(component(row, i) for row in inputs[:count]) != component(subtotal, i)
            for i in range(len(pair.columns))
        ):
            raise ValueError(f"Operating cash flow mismatch in {pair.source}")
    semantic_base = subtotal or inputs[0]
    return {
        "amounts": [str(value) for value in values],
        "base": base_key(semantic_base["label"]),
        "inputs": inputs,
        "published_total": reported,
        "basis_subtotal": subtotal,
    }


def read_amount(recipe, column):
    target = recipe["published_total"]
    if target:
        return {
            "kind": "published",
            "value": target["entries"][column]["value"],
            "source": [target["entries"][column]],
        }
    return {
        "kind": "derived_from_reported_components",
        "value": recipe["amounts"][column],
        "source": [row["entries"][column] for row in recipe["inputs"]],
    }


def witnesses(recipes, requested):
    recipe = recipes[requested]
    basis = recipe["basis_subtotal"] or recipe["inputs"][0]
    return {
        "current": read_amount(recipe, 0),
        "comparison": read_amount(recipe, 1),
        "source_role": {"value": recipe["base"], "source": basis},
    }


def projection(recipes, key):
    if key == "source_role":
        return {k: v["base"] for k, v in recipes.items()}
    ordinal = 0 if key == "current" else 1
    return {k: v["amounts"][ordinal] for k, v in recipes.items()}


def separating(recipes, choices):
    return [
        key
        for key in choices
        if len(set(projection(recipes, key).values())) == len(recipes)
    ]


def receipt_passes(doc, proof):
    for item in proof:
        sources = item["source"]
        entries = sources["entries"] if isinstance(sources, dict) else sources
        if not entries or not all(doc.verify(cell) for cell in entries):
            return False
        if isinstance(sources, dict):
            labels = {
                doc.rows[cell["handle"].rsplit(":", 1)[0]].label for cell in entries
            }
            if (
                labels != {sources["label"]}
                or base_key(sources["label"]) != item["value"]
            ):
                return False
        elif Decimal(item["value"]) != sum(Decimal(cell["value"]) for cell in entries):
            return False
    return True


def execute(doc, recipes, visible, order, costs, budget, unverified=False):
    possible = set(recipes)
    consumed = 0
    trace = []
    for key in order:
        if key not in costs or costs[key] + consumed > budget or len(possible) == 1:
            continue
        observed = visible[key]
        if not receipt_passes(doc, [observed]):
            raise ValueError("Bad native read")
        trace.append({"probe": key, **observed})
        consumed += costs[key]
        possible &= {
            k
            for k, value in projection(recipes, key).items()
            if value == observed["value"]
        }
    selected = (
        next((k for k in recipes if k in possible), None)
        if len(possible) == 1 or unverified
        else None
    )
    return {
        "selected": selected,
        "amount": recipes[selected]["amounts"][0] if selected else None,
        "cost": consumed,
        "reads": trace,
        "surviving": sorted(possible),
    }


def ask(bank, request, recipes, costs, show_values, interface=None):
    from scope_evidence_discovery import decode_payload

    values = {k: v["amounts"] for k, v in recipes.items()} if show_values else {}
    body = {"request": request, "costs": costs, "candidate_results": values}
    if interface:
        body["candidate_results"] = {
            key: dict(zip(("current", "comparison"), amounts, strict=True))
            for key, amounts in values.items()
        }
    if interface == "partition":
        groups = {}
        for channel in costs:
            partition = {}
            for key, value in projection(recipes, channel).items():
                partition.setdefault(value, []).append(key)
            groups[channel] = sorted(partition.values())
        body["candidate_groups_after_each_possible_read"] = groups
    prompt = (
        "Two candidate cash flow computations can be arithmetically valid under different scopes. "
        "A current or comparison read gives the authoritative amount for the requested scope. "
        "A source_role read binds the requested native row to one candidate. "
        "Choose one probe that uniquely selects the correct candidate with the least cost. "
        "Report JSON with the key probe and one of current, comparison, or source_role.\n"
        + json.dumps(body, sort_keys=True)
    )
    response = bank.get(prompt)
    value = decode_payload(response["text"]).get("probe")
    return {
        "probe": value if isinstance(value, str) and value in costs else None,
        "key": response["key"],
    }


def accept_patch(scope, doc, recipes, chosen):
    if (
        chosen["selected"] is None
        or chosen["surviving"] != [chosen["selected"]]
        or not receipt_passes(doc, chosen["reads"])
    ):
        return None
    base = recipes[chosen["selected"]]["base"]
    state = json.loads(
        json.dumps(
            {
                "selection": scope,
                "base": base,
                "source": doc.source,
                "decision_receipts": chosen["reads"],
            }
        )
    )
    return state


def reporting_entity(proof):
    for heading in proof["headings"]:
        matched = re.search(
            r"(?:Table Of Contents\s+)?(.+?)\s+Consolidated Financial Statements",
            heading,
            re.I,
        )
        if matched:
            return matched[1].strip()
    return None


def issuer_confusions(docs):
    results = []
    for source, tables, amounts in (
        ("ct23", (79, 169), ("1214", "813")),
        ("ct24", (79, 166), ("1699", "1741")),
    ):
        doc = docs[source]
        candidates = {}
        for table in tables:
            pair = Pair(source, table, (0, 1), {})
            program = calculated(doc, pair, Recipe((20, 24)))
            heading = doc.heading_receipt(table)
            entity = reporting_entity(heading)
            candidates[entity] = program | {"identity_evidence": heading}
        if (
            tuple(candidates) != ("Corteva, Inc.", "EIDP, Inc.")
            or tuple(v["amounts"][0] for v in candidates.values()) != amounts
        ):
            raise ValueError("Unexpected registrant binding")
        if len({c["base"] for c in candidates.values()}) != 1:
            raise ValueError("No registrant collision under basis-only reuse")
        for entity in candidates:
            first = next(iter(candidates))
            certified = [
                row
                for row in candidates.values()
                if row["identity_evidence"]
                == doc.heading_receipt(row["identity_evidence"]["table"])
                and reporting_entity(row["identity_evidence"]) == entity
            ]
            if len(certified) != 1:
                raise ValueError("Ambiguous registrant heading")
            latest = certified[0]
            results.append(
                {
                    "file": source,
                    "request": entity,
                    "basis": latest["base"],
                    "previous_projection_distractors": list(candidates),
                    "first_match": first,
                    "first_match_correct": first == entity,
                    "certified": latest,
                }
            )
    return results


def numeral_anchors(docs):
    specs = (
        ("corteva_as_published", "ct22", 74, (0, 1), Recipe((19, 21))),
        ("corteva_recast_note", "ct23_press", 16, (0, 1), Recipe((6, 7), reported=8)),
        (
            "anglogold_as_published",
            "au24",
            188,
            (2, 3),
            Recipe((10, 11, 12, 14, 15, 17, 18, 19, 21), reported=22),
        ),
        (
            "novartis_as_published",
            "nv22",
            71,
            (6, 12),
            Recipe((6, 10, 14), reported=18),
        ),
        ("novartis_recast", "nv23", 50, (6, 12), Recipe((10, 18), reported=34)),
    )
    out = {}
    for key, source, table, columns, recipe in specs:
        pair = Pair(source, table, columns, {}, physical=source.startswith("nv"))
        out[key] = calculated(docs[source], pair, recipe)
    return out


def tally(rows, budget):
    totals = {}
    for row in rows:
        for mode, result in row["budget"][str(budget)].items():
            counts = totals.setdefault(
                mode,
                Counter(correct=0, wrong_scope=0, correct_number=0, held=0, cost=0),
            )
            counts["correct"] += result["selected"] == row["expected"]
            counts["wrong_scope"] += result["selected"] not in (None, row["expected"])
            counts["correct_number"] += result["amount"] == row["target"]
            counts["held"] += result["selected"] is None
            counts["cost"] += result["cost"]
    return totals


def cost_sensitivity(rows):
    configs = ((1, 1, 1), (1, 2, 3), (1, 3, 2), (1, 5, 2))
    out = []
    for config in configs:
        costs = dict(zip(COSTS, config, strict=True))
        needed = [min(separating(r["options"], costs), key=costs.get) for r in rows]
        out.append(
            {
                "costs": costs,
                "active_cost": sum(costs[k] for k in needed),
                "fixed_source_cost": len(rows) * costs["source_role"],
                "observations": dict(Counter(needed)),
            }
        )
    return out


def run(with_model=False, live=False, with_interface=None):
    docs, files, source_digest = load()
    bank = None
    if with_model:
        from campus_api import Campus, FLASH
        from scope_experiment import FlashBank

        bank = FlashBank(
            Campus(FLASH) if live else None,
            cache_path=RESPONSES,
            label="fcf_base_observation",
            ordinary_limit=100,
        )
        if with_interface is None:
            with_interface = (
                sum(
                    "candidate_groups_after_each_possible_read" in v.get("prompt", "")
                    for v in bank.entries.values()
                )
                >= 4
            )
    rows = []
    forwards = {}
    interface_trials = []
    for case_index, (case, pair) in enumerate(PAIRS.items()):
        doc = docs[pair.source]
        options = {
            key: calculated(doc, pair, recipe) for key, recipe in pair.choices.items()
        }
        if tuple(tuple(v["amounts"]) for v in options.values()) != GOLD[case]:
            raise ValueError(f"Mismatch with independently checked amounts for {case}")
        for scope in options:
            ordering = list(options)
            if case_index % 2:
                ordering.reverse()
            recipes = dict(zip(("x", "y"), (options[k] for k in ordering), strict=True))
            expected = "x" if ordering[0] == scope else "y"
            visible = witnesses(options, scope)
            split = separating(recipes, COSTS)
            least_cost = min(split, key=COSTS.get)
            methods = {
                "amount_first_match": (("current",), True),
                "numeric_only": (("current", "comparison"), False),
                "fixed_cascade": (tuple(COSTS), False),
                "fixed_source": (("source_role",), False),
                "active_separation": ((least_cost,), False),
            }
            model_calls = {}
            if bank:
                for show in (False, True):
                    method = "model_with_vectors" if show else "model_without_vectors"
                    response = ask(bank, scope, recipes, COSTS, show)
                    model_calls[method] = response
                    methods[method] = (
                        (response["probe"],) if response["probe"] else (),
                        False,
                    )
                proposed = model_calls["model_with_vectors"]["probe"]
                if proposed in split:
                    methods["model_prevalidated"] = ((proposed,), False)
                    methods["model_retry_after_read"] = ((proposed,), False)
                else:
                    methods["model_prevalidated"] = ((least_cost,), False)
                    methods["model_retry_after_read"] = (
                        (proposed, least_cost) if proposed else (least_cost,),
                        False,
                    )
                if with_interface and case.startswith("novartis"):
                    refit = {}
                    for interface in ("labeled", "partition"):
                        response = ask(
                            bank, scope, recipes, COSTS, True, interface=interface
                        )
                        result = execute(
                            doc,
                            recipes,
                            visible,
                            (response["probe"],) if response["probe"] else (),
                            COSTS,
                            3,
                        )
                        refit[interface] = {
                            **response,
                            "certified": result["selected"] == expected,
                            "minimum_cost": result["selected"] == expected
                            and result["cost"] == COSTS[least_cost],
                            "execution": result,
                        }
                    interface_trials.append(
                        {"case": case, "scope": scope, "variants": refit}
                    )
            trials = {
                str(cap): {
                    method: execute(doc, recipes, visible, policy, COSTS, cap, unsafe)
                    for method, (policy, unsafe) in methods.items()
                }
                for cap in (1, 2, 3, 6)
            }
            applied = accept_patch(
                scope, doc, recipes, trials["3"]["active_separation"]
            )
            if case in FORWARD and applied:
                after = PAIRS[FORWARD[case]]
                result = calculated(
                    docs[after.source], after, after.choices[applied["selection"]]
                )
                if result["base"] != applied["base"]:
                    raise ValueError("Incompatible operating basis transferred")
                forwards[f"{case}/{scope}"] = {
                    "state": applied,
                    "future_receipt": result,
                    "future_accession": files[after.source]["accession"],
                }
            rows.append(
                {
                    "case": case,
                    "scope": scope,
                    "expected": expected,
                    "target": visible["current"]["value"],
                    "accession": files[pair.source]["accession"],
                    "options": recipes,
                    "observations": visible,
                    "cheapest_distinguishing_probe": least_cost,
                    "budget": trials,
                    "model": model_calls,
                }
            )
    notes = {}
    for key, pattern in PASSAGES.items():
        doc = docs[key]
        match = re.search(pattern, doc.body, re.I)
        if match:
            notes[key] = doc.quote(*match.span())
    anchors = numeral_anchors(docs)
    package = {
        "source_digest": source_digest,
        "rows": rows,
        "future": forwards,
        "definition_source": notes,
        "legacy": anchors,
        "budgets": {str(b): tally(rows, b) for b in (1, 2, 3, 6)},
        "issuer_confusions": issuer_confusions(docs),
        "interface_trials": interface_trials,
        "cost_sensitivity": cost_sensitivity(rows),
    }
    OUT.write_text(json.dumps(package, indent=2, sort_keys=True) + "\n")
    return package


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    parser.add_argument(
        "--interface",
        action="store_true",
        help="Run the targeted Novartis interface ablation.",
    )
    args = parser.parse_args()
    output = run(
        with_model=args.live or RESPONSES.exists(),
        live=args.live,
        with_interface=True if args.interface else None,
    )
    for cap, result in output["budgets"].items():
        print(cap, result)
