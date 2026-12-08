"""Discover fiscal columns, FCF formulae, and proof obligations from raw disclosures."""

import argparse
import json
import re
from collections import Counter
from dataclasses import dataclass, replace
from datetime import date
from decimal import Decimal
from itertools import combinations

from build_data import DATA
from fcf_definition_evolution import load_source
from fcf_patch_transfer import label_key
from native_route_bench import OUT as RESULTS
from sec_html_index import digest

SOURCE = DATA / "fcf_discovery"
OUT = RESULTS / "fcf_observer_discovery.json"
RESPONSES = RESULTS / "fcf_observer_discovery_responses.jsonl"
MONTHS = {
    name: i
    for i, name in enumerate(
        "January February March April May June July August September October November December".split(),
        1,
    )
}
MONTH_DAY = re.compile(
    r"\b(" + "|".join(MONTHS) + r")\s*(\d{1,2})(?:,\s*(20\d{2}))?", re.I
)
YEAR = re.compile(r"20\d{2}")
FISCAL = re.compile(r"\b(Q[1-4]|H[12]|FY)\s+(20\d{2})\b", re.I)
FCF = re.compile(
    r"(?:(?:total|non ifrs measure|non gaap|adjusted) )*free cash flow"
    r"(?: from (?:continuing|discontinued) operations)?(?: (?:non gaap|non ifrs))?"
)
DURATION = (
    (re.compile(r"trailing twelve months|\bttm\b", re.I), 12, True),
    (re.compile(r"twelve months|(?:fiscal |full )?year ended", re.I), 12, False),
    (re.compile(r"nine months", re.I), 9, False),
    (re.compile(r"six months|half year", re.I), 6, False),
    (re.compile(r"three months|quarter ended", re.I), 3, False),
)
ADJUSTMENT = re.compile(
    r"capital expend|capital additions|purchases of property|investing activities|"
    r"loan|dividend|transaction cost|lease liabilities|financing activities|"
    r"finance costs|insurance recover|asset sale"
)
DIMENSIONS = ("filing", "scope", "period", "months")


@dataclass(frozen=True)
class Schema:
    fiscal_weeks: bool = False
    adjustment_stems: tuple[tuple[str, ...], ...] = ()
    adjacent_rows: bool = False
    normalize_year_headings: bool = False


DEFAULT_SCHEMA = Schema()


@dataclass(frozen=True)
class Axis:
    period: str
    months: int
    left: int
    right: int
    trailing: bool
    references: tuple[tuple[int, int], ...]
    rolling_inputs: tuple[int, ...] = ()


@dataclass(frozen=True)
class Query:
    key: str
    sources: tuple[str, ...]
    filing: str
    scope: str
    period: str
    months: int
    expected: str

    def constraints(self):
        return {
            key: str(getattr(self, key))
            for key in DIMENSIONS
            if key != "scope" or self.scope != "published"
        }


QUERIES = (
    Query(
        "helix_original_2025",
        ("helix_before", "helix_recast"),
        "original",
        "total",
        "2025-12-31",
        12,
        "120407",
    ),
    Query(
        "helix_recast_2025",
        ("helix_before", "helix_recast"),
        "recast",
        "total",
        "2025-12-31",
        12,
        "120407",
    ),
    Query(
        "helix_continuing_2025",
        ("helix_before", "helix_recast"),
        "recast",
        "continuing",
        "2025-12-31",
        12,
        "102556",
    ),
    Query(
        "helix_continuing_2024",
        ("helix_before", "helix_recast"),
        "recast",
        "continuing",
        "2024-12-31",
        12,
        "215599",
    ),
    Query(
        "fortive_q1", ("fortive_q1",), "filed", "published", "2026-04-03", 3, "193.8"
    ),
    Query(
        "fortive_ttm", ("fortive_q1",), "filed", "published", "2026-04-03", 12, "953.7"
    ),
    Query(
        "fortive_previous_ttm",
        ("fortive_q1",),
        "filed",
        "published",
        "2025-03-28",
        12,
        "956.8",
    ),
    Query("fmc_total", ("fmc_q1",), "filed", "total", "2026-03-31", 3, "-628.1"),
    Query(
        "people_continuing",
        ("people_q2",),
        "filed",
        "continuing",
        "2026-06-30",
        6,
        "36.5",
    ),
    Query("novartis_quarter", ("novartis_q2",), "filed", "total", "Q2 2026", 3, "5561"),
    Query(
        "novartis_half_year", ("novartis_q2",), "filed", "total", "H1 2026", 6, "8891"
    ),
    Query(
        "fortive_forward_q3",
        ("fortive_q3",),
        "filed",
        "published",
        "2025-09-26",
        3,
        "266.1",
    ),
    Query(
        "fortive_forward_ttm",
        ("fortive_q3",),
        "filed",
        "published",
        "2025-09-26",
        12,
        "921.9",
    ),
)
VINTAGES = {"helix_before": "original", "helix_recast": "recast"}


def heading_duration(text, schema):
    if schema.normalize_year_headings:
        text = re.sub(r"\byears\s+ended\b", "year ended", text, flags=re.I)
    standard = next(
        (
            (months, trailing)
            for pattern, months, trailing in DURATION
            if pattern.search(text)
        ),
        None,
    )
    if not standard and schema.fiscal_weeks:
        weeks = re.search(r"\b(13|26|39|52)\s*-?\s*weeks?\s+ended\b", text, re.I)
        if weeks:
            return int(weeks[1]) // 13 * 3, False
    return standard


def header_match(text, nearby):
    fiscal = FISCAL.search(text)
    if fiscal:
        kind = fiscal[1].upper()
        return f"{kind} {fiscal[2]}", 12 if kind == "FY" else 6 if kind.startswith(
            "H"
        ) else 3
    year = YEAR.fullmatch(text)
    marker = MONTH_DAY.search(text)
    ancestor_date = nearby[0] if nearby else None
    duration = nearby[1] if nearby else None
    if marker and marker[3]:
        period = iso(marker, marker[3])
        return (period, duration) if period else None
    if year and ancestor_date:
        period = iso(ancestor_date, year[0])
        return (period, duration) if period else None
    return (year[0], duration) if year else None


def iso(marker, year):
    try:
        return date(int(year), MONTHS[marker[1].title()], int(marker[2])).isoformat()
    except ValueError:
        return None


def columns_for(table, target, schema):
    axes = {}
    for entry in target.entries:
        column = entry.column
        headings = [
            (i, j, cell)
            for i, line in enumerate(table.headers[: target.index])
            for j, cell in enumerate(line)
            if cell.start <= column < cell.start + cell.width
        ]
        explicit = [
            (i, j, c, pair)
            for i, j, c in headings
            if (pair := heading_duration(c.text, schema))
        ]
        duration_heading = explicit[-1] if explicit else None
        near = (
            (MONTH_DAY.search(duration_heading[2].text), duration_heading[3][0])
            if duration_heading
            else None
        )
        direct = [
            (i, j, c, parsed)
            for i, j, c in headings
            if (parsed := header_match(c.text, near))
        ]
        if direct and direct[-1][3][1]:
            i, j, cell, (period, months) = direct[-1]
            references = [(i, j)]
            if duration_heading:
                references.append(duration_heading[:2])
            axes[column] = Axis(
                period,
                months,
                cell.start,
                cell.start + cell.width,
                False,
                tuple(references),
            )
        elif duration_heading and duration_heading[3][1]:
            i, j, cell, (months, _) = duration_heading
            axes[column] = Axis(
                "", months, cell.start, cell.start + cell.width, True, ((i, j),)
            )
    return axes


def operating_base(label):
    return "cash" in label and (
        (
            "operating" in label
            and "activities" in label
            and not re.search(
                r"investing|financing|before working|after capital", label
            )
        )
        or label.startswith("operating cash flow")
    )


def measure_scope(label):
    if "discontinued" in label:
        return "discontinued"
    if "continuing" in label:
        return "continuing"
    return "total"


def row_role(label, schema):
    if FCF.fullmatch(label):
        return "fcf"
    if operating_base(label):
        return "base"
    if ADJUSTMENT.search(label):
        return "effect"
    tokens = label.split()
    if any(
        all(any(t.startswith(stem) for t in tokens) for stem in rule)
        for rule in schema.adjustment_stems
    ):
        return "effect"
    return None


def entry_for(row, physical, axis):
    if any(cell.column == physical for cell in row.entries):
        return next(cell for cell in row.entries if cell.column == physical)
    nearby = [cell for cell in row.entries if axis.left <= cell.column < axis.right]
    return nearby[0] if len(nearby) == 1 else None


def within_rounding(expected, operands):
    units = sum(
        Decimal(1).scaleb(min(0, x.as_tuple().exponent)) for x in (expected, *operands)
    )
    return abs(expected - sum(operands)) <= units / 2


def recipe_vectors(rows, target, axes):
    aligned = {}
    for row in rows:
        cells = tuple(entry_for(row, column, axis) for column, axis in axes.items())
        if all(cell is not None for cell in cells):
            aligned[row.handle] = cells
    target_values = [cell.value for cell in target.entries if cell.column in axes]
    return aligned, target_values


def aliases(row):
    return label_key(row.label)


def possible_equations(rows, target, axes, schema):
    aligned, target_values = recipe_vectors(rows, target, axes)
    rows = [row for row in rows if row.handle in aligned]
    target_scope = measure_scope(aliases(target))
    parts = [r for r in rows if row_role(aliases(r), schema) == "fcf"]
    components = {measure_scope(aliases(r)): r for r in parts}
    if target_scope == "total" and {"continuing", "discontinued"} <= components.keys():
        yield tuple(components[name] for name in ("continuing", "discontinued"))
    for start, base in enumerate(rows):
        label = aliases(base)
        if row_role(label, schema) != "base" or measure_scope(label) == "discontinued":
            continue
        if target_scope == "continuing" and measure_scope(label) != "continuing":
            continue
        terms = []
        for r in rows[start + 1 :]:
            kind = row_role(aliases(r), schema)
            if (
                kind == "effect"
                or (kind is None and schema.adjacent_rows)
                or (kind == "base" and measure_scope(aliases(r)) == "discontinued")
            ):
                terms.append(r)
        terms = terms[-10:]
        for count in range(1, len(terms) + 1):
            for subset in combinations(terms, count):
                candidate = (base, *subset)
                if all(
                    within_rounding(
                        total, [aligned[r.handle][i].value for r in candidate]
                    )
                    for i, total in enumerate(target_values)
                ):
                    yield candidate


def ranked_equation(rows, target, axes, schema):
    aligned, totals = recipe_vectors(rows, target, axes)
    candidates = []
    for program in possible_equations(rows, target, axes, schema):
        observed = [aligned[r.handle] for r in program]
        error = sum(
            abs(x - sum(row[i].value for row in observed)) for i, x in enumerate(totals)
        )
        if all(
            within_rounding(x, [row[i].value for row in observed])
            for i, x in enumerate(totals)
        ):
            nonzero = sum(any(cell.value for cell in line) for line in observed)
            candidates.append(((error, -nonzero, len(program)), program, observed))
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0])
    best, program, observed = candidates[0]
    if len(candidates) > 1 and candidates[1][0] == best and candidates[1][1] != program:
        return None
    return program, observed


def close_trailing(axes, leaf_columns, target_columns):
    dated = [
        (c, a) for c, a in axes.items() if a.months == 3 and a.period.count("-") == 2
    ]
    if len(dated) != 4:
        return axes
    dates = sorted(date.fromisoformat(a.period) for _, a in dated)
    if not all(
        70 <= (right - left).days <= 110 for left, right in zip(dates, dates[1:])
    ):
        return axes
    position = {column: i for i, column in enumerate(axes)}
    out = {}
    for column, axis in axes.items():
        if axis.trailing and all(
            within_rounding(
                vector[position[column]].value,
                [vector[position[c]].value for c, _ in dated],
            )
            for vector in (*leaf_columns, target_columns)
        ):
            out[column] = replace(
                axis,
                period=dates[-1].isoformat(),
                rolling_inputs=tuple(c for c, _ in dated),
            )
        else:
            out[column] = axis
    return out


def scope_for(target, program):
    scope = measure_scope(aliases(target))
    if (
        scope == "total"
        and measure_scope(aliases(program[0])) == "continuing"
        and not any(measure_scope(aliases(row)) == "discontinued" for row in program)
    ):
        return "continuing"
    return scope


def fiscal_receipts(doc, table, axis, axes):
    refs = dict.fromkeys(
        (
            *axis.references,
            *(ref for c in axis.rolling_inputs for ref in axes[c].references),
        )
    )
    return [doc.header_receipt(table.index, r, c) for r, c in refs]


def facts(doc, filing, schema=DEFAULT_SCHEMA):
    out = []
    for table in doc.tables.values():
        for target in table.rows:
            if row_role(aliases(target), schema) != "fcf":
                continue
            axes = columns_for(table, target, schema)
            if len(axes) < 2:
                continue
            operands = [
                r
                for r in table.rows
                if 0 < target.index - r.index <= 17
                and (row_role(aliases(r), schema) or schema.adjacent_rows)
            ]
            equation = ranked_equation(operands, target, axes, schema)
            if equation is None:
                continue
            program, entries = equation
            endpoints = tuple(cell for cell in target.entries if cell.column in axes)
            axes = close_trailing(axes, entries, endpoints)
            scope = scope_for(target, program)
            for idx, (column, axis) in enumerate(axes.items()):
                if not axis.period:
                    continue
                out.append(
                    {
                        "table": table.index,
                        "scope": scope,
                        "filing": filing,
                        "period": axis.period,
                        "months": str(axis.months),
                        "amount": str(endpoints[idx].value),
                        "target": doc.receipt(endpoints[idx]),
                        "target_label": target.label,
                        "formula": [
                            {"label": row.label, "receipt": doc.receipt(values[idx])}
                            for row, values in zip(program, entries, strict=True)
                        ],
                        "fiscal_evidence": fiscal_receipts(doc, table, axis, axes),
                        "rolling_evidence": [
                            doc.receipt(endpoints[list(axes).index(c)])
                            for c in axis.rolling_inputs
                        ],
                    }
                )
    return out


def load(source=SOURCE):
    raw = (source / "sources.json").read_bytes()
    docs = {
        key: load_source(
            record, record["accession"], source, include_table_context=True
        )
        for key, record in json.loads(raw).items()
    }
    return docs, digest(raw)


def certified(doc, item, schema=DEFAULT_SCHEMA):
    if not doc.verify(item["target"]):
        return False
    endpoint = doc.entries[item["target"]["handle"]]
    if endpoint.table != item["table"]:
        return False
    target = doc.rows[endpoint.handle.rsplit(":", 1)[0]]
    if row_role(aliases(target), schema) != "fcf":
        return False
    table = doc.tables[endpoint.table]
    verified_rows = [v["receipt"] for v in item["formula"]]
    if not verified_rows or any(not doc.verify(cell) for cell in verified_rows):
        return False
    native = [doc.rows[cell["handle"].rsplit(":", 1)[0]] for cell in verified_rows]
    if any(
        r.table != target.table or r.label != proof["label"] or r.index >= target.index
        for r, proof in zip(native, item["formula"], strict=True)
    ):
        return False
    if len({r.handle for r in native}) != len(native):
        return False
    initial = columns_for(table, target, schema)
    aligned, _ = recipe_vectors(native, target, initial)
    if endpoint.column not in initial or len(aligned) != len(native):
        return False
    endpoints = tuple(cell for cell in target.entries if cell.column in initial)
    axes = close_trailing(initial, tuple(aligned.values()), endpoints)
    axis = axes[endpoint.column]
    idx = list(axes).index(endpoint.column)
    cells = [aligned[row.handle][idx] for row in native]
    return (
        axis.period == item["period"]
        and str(axis.months) == item["months"]
        and target.label == item["target_label"]
        and item["scope"] == scope_for(target, native)
        and item["fiscal_evidence"] == fiscal_receipts(doc, table, axis, axes)
        and item["rolling_evidence"]
        == [doc.receipt(endpoints[list(axes).index(c)]) for c in axis.rolling_inputs]
        and verified_rows == [doc.receipt(cell) for cell in cells]
        and Decimal(item["amount"]) == endpoint.value
        and all(
            within_rounding(
                total.value, [aligned[row.handle][i].value for row in native]
            )
            for i, total in enumerate(endpoints)
        )
    )


def equivalence(item):
    return tuple(item[key] for key in DIMENSIONS) + (
        item["amount"],
        item["target"]["source"],
    )


def filter_facts(items, constraints, guards):
    return [
        item for item in items if all(item[key] == constraints[key] for key in guards)
    ]


def select(items, constraints, guards, require_unique=True):
    surviving = filter_facts(items, constraints, guards)
    if surviving and (
        not require_unique or len({equivalence(item) for item in surviving}) == 1
    ):
        return sorted(
            surviving,
            key=lambda item: (
                not any(
                    "purchases of property" in label_key(f["label"])
                    for f in item["formula"]
                ),
                len(item["formula"]),
                item["target"]["handle"],
            ),
        )[0]
    return None


def minimal_guards(items, constraints):
    reference = select(items, constraints, constraints)
    if reference is None:
        return None
    for count in range(len(constraints) + 1):
        for fields in combinations(constraints, count):
            candidate = select(items, constraints, fields)
            if candidate and equivalence(candidate) == equivalence(reference):
                return fields
    return None


def ask_observers(bank, constraints, items, expose_obs):
    from scope_evidence_discovery import decode_payload

    rows = [
        dict(zip(DIMENSIONS, key[: len(DIMENSIONS)], strict=True)) | {"amount": key[-2]}
        for key in sorted({equivalence(r) for r in items})
    ]
    prompt = (
        "Select a minimum set of evidence fields to bind a free cash flow computation to a user request. "
        "A runtime filters candidates by checking the requested value of each chosen field, then refuses "
        "publication if multiple distinct candidates survive. A correct amount with different reporting "
        "basis, period, or filing vintage is an incorrect answer. The fields you may check are the keys "
        "of request. Prefer the fewest fields that isolate the right candidate across the supplied rows. "
        "If candidates are unavailable include all fields needed for the request. "
        'Return JSON only, for example {"fields":["period","months"]}.\n'
        + json.dumps(
            {
                "request": constraints,
                "candidate_observations": rows if expose_obs else None,
            },
            sort_keys=True,
        )
    )
    response = bank.get(prompt)
    payload = decode_payload(response["text"]).get("fields")
    fields = (
        tuple(dict.fromkeys(payload))
        if isinstance(payload, list)
        and all(isinstance(key, str) and key in constraints for key in payload)
        else None
    )
    return {"fields": fields, "response": response["key"]}


def evaluate_candidate(query, candidate, guards):
    if not candidate:
        return {
            "action": "hold",
            "amount_correct": False,
            "scope_correct": False,
            "guards": list(guards),
        }
    return {
        "action": "release",
        "amount_correct": Decimal(candidate["amount"]) == Decimal(query.expected),
        "scope_correct": all(
            candidate[key] == value for key, value in query.constraints().items()
        ),
        "guards": list(guards),
        "candidate": candidate,
    }


def compile_and_replay(catalog):
    demonstrations = ("fortive_forward_q3", "fortive_forward_ttm")
    learned = []
    for key in demonstrations:
        query = next(q for q in QUERIES if q.key == key)
        learned.append(minimal_guards(catalog["fortive_q3"], query.constraints()))
    if any(fields is None for fields in learned):
        return None
    # Rebind request values in the later filing. Only the observation obligations persist.
    guards = tuple(
        key for key in DIMENSIONS if any(key in fields for fields in learned)
    )
    rule = json.loads(json.dumps({"observations": guards}))
    trials = []
    for q in QUERIES:
        if q.key.startswith("fortive") and q.sources == ("fortive_q1",):
            result = select(
                catalog["fortive_q1"], q.constraints(), rule["observations"]
            )
            trials.append(
                {"query": q.key, **evaluate_candidate(q, result, rule["observations"])}
            )
    return {"learned_from": demonstrations, "rule": rule, "later_disclosure": trials}


def run(with_model=False, live=False):
    docs, source_digest = load()
    catalog = {
        name: facts(doc, VINTAGES.get(name, "filed")) for name, doc in docs.items()
    }
    for name, items in catalog.items():
        if any(not certified(docs[name], item) for item in items):
            raise ValueError(f"Invalid source-derived candidate in {name}")
    bank = None
    if with_model:
        from campus_api import Campus, FLASH
        from scope_experiment import FlashBank

        bank = FlashBank(
            Campus(FLASH) if live else None,
            cache_path=RESPONSES,
            label="fcf_observer_discovery",
            ordinary_limit=120,
        )
    rows = []
    for q in QUERIES:
        pool = [r for source in q.sources for r in catalog[source]]
        constraints = q.constraints()
        minimal = minimal_guards(pool, constraints)
        variants = {
            "first_formula": ((), False),
            "period_only": (("period",), False),
            "full_observers": (tuple(constraints), True),
            "minimum_observers": (minimal, True),
        }
        for missing in DIMENSIONS:
            variants[f"ignore_{missing}"] = (
                tuple(k for k in constraints if k != missing),
                False,
            )
        model = {}
        if bank:
            for expose in (False, True):
                name = "model_source_observations" if expose else "model_request_only"
                model[name] = ask_observers(bank, constraints, pool, expose)
                variants[name] = (model[name]["fields"], True)
        scored = {
            name: evaluate_candidate(
                q,
                select(pool, constraints, fields, unique)
                if fields is not None
                else None,
                fields or (),
            )
            for name, (fields, unique) in variants.items()
        }
        rows.append(
            {
                "key": q.key,
                "request": constraints,
                "expected": q.expected,
                "raw_exhibit_ids": q.sources,
                "matching_reconstructions": len(
                    filter_facts(pool, constraints, constraints)
                ),
                "comparisons": scored,
                "model": model,
            }
        )
    summary = {}
    for record in rows:
        for mode, result in record["comparisons"].items():
            counts = summary.setdefault(
                mode, Counter(amount=0, correct=0, released=0, wrong_scope=0, fields=0)
            )
            counts["amount"] += result["amount_correct"]
            counts["correct"] += result["amount_correct"] and result["scope_correct"]
            counts["released"] += result["action"] == "release"
            counts["wrong_scope"] += (
                result["action"] == "release" and not result["scope_correct"]
            )
            counts["fields"] += len(result["guards"])
    package = {
        "source_digest": source_digest,
        "totals": summary,
        "queries": rows,
        "catalog": catalog,
        "transfer": compile_and_replay(catalog),
    }
    OUT.write_text(json.dumps(package, indent=2, sort_keys=True) + "\n")
    return package


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--live", action="store_true")
    args = cli.parse_args()
    output = run(with_model=args.live or RESPONSES.exists(), live=args.live)
    for key, total in output["totals"].items():
        print(key, dict(total))
