"""Challenge a calculator on an unseen sign regime before extending its grammar."""

import json
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from functools import cache
from itertools import product

import sec_claim_dependencies as source
import sec_expression_repair as repair
from benchmark import stable
from native_route_bench import OUT as RESULTS
from scope_range_receipts import ProofError
from sec_dependency_deploy import replay_id

OUT = RESULTS / "sec_expression_extension.json"
RECIPES = {"cash": "free_cash_margin", "expense_comparison": "expense_growth"}
OPERATIONS = ("identity", "clamp_zero", "absolute")


@dataclass(frozen=True)
class Extension:
    operator: str
    base: repair.Program

    def __call__(self, values):
        value = self.base(values)
        if value is None or self.operator == "identity":
            return value
        if self.operator == "clamp_zero":
            return max(Fraction(0), value)
        return abs(value)


def external_result(family, operator, fields, values):
    value = source.reference(RECIPES[family], dict(zip(fields, values, strict=True)))
    if value < 0:
        if operator == "clamp_zero":
            return Fraction(0)
        if operator == "absolute":
            return -value
    return value


def select_challenge(options, candidates):
    """Choose an experiment that separates the most candidate pairs."""

    def gain(query):
        outcomes = Counter(
            tuple(p(values) for values in query.rows) for p in candidates
        )
        return -sum(n * n for n in outcomes.values())

    return max(options, key=gain)


def cohort(rows, family, fold):
    subset = [row for row in rows if row["family"] == family]
    fields = tuple(source.FAMILIES[family])
    issuers = sorted({row["issuer"] for row in subset})
    held = {issuer for i, issuer in enumerate(issuers) if i % 3 == fold}
    options = []
    for row in sorted(
        subset, key=lambda r: stable(r["issuer"], r["period"], r["after_accession"])
    ):
        if row["issuer"] in held:
            continue
        values = tuple(
            tuple(row[name][field] for field in fields)
            for name in ("before_inputs", "after_inputs")
        )
        options.append(
            repair.Probe(stable(*replay_id(row)), values, filing_key=replay_id(row))
        )
    return fields, options, [row for row in subset if row["issuer"] in held]


def evaluate(rows, family, fold, operator, attested):
    fields, archival, test = cohort(rows, family, fold)
    legacy = repair.compile_expression(source.FORMULAS[family][RECIPES[family]], fields)
    possible = tuple(Extension(name, legacy) for name in OPERATIONS)
    normal = [query for query in archival if all(legacy(row) > 0 for row in query.rows)]
    warm = normal[0]
    if warm.rows != attested(warm.filing_key, fields):
        raise ProofError("Opening observation disagrees with its archived facts")
    methods = {}
    for method, options in (
        ("warm_only", ()),
        ("positive_archive", normal[1:]),
        ("full_archive", [p for p in archival if p.key != warm.key]),
        ("designed", repair.designed_pool(fields).values()),
    ):
        survivors = possible
        old_conflict = False
        audit = None
        if options:
            audit = select_challenge(options, possible)
            if not audit.designed and audit.rows != attested(audit.filing_key, fields):
                raise ProofError(
                    "Diagnostic observation disagrees with its archived facts"
                )
            expected = tuple(
                external_result(family, operator, fields, row) for row in audit.rows
            )
            old_conflict = tuple(map(legacy, audit.rows)) != expected
            survivors = tuple(
                program
                for program in possible
                if tuple(map(program, audit.rows)) == expected
            )
        stats = Counter(
            queries=0,
            numeric_audits=int(audit is not None),
            legacy_refuted=int(old_conflict),
            resolved=int(len(survivors) == 1),
            added_operator=0,
            wrong_if_frozen=0,
            published=0,
            withheld=0,
            wrong=0,
        )
        if len(survivors) == 1 and survivors[0].operator != "identity":
            stats["added_operator"] = 1
        for row in test:
            _, after = attested(replay_id(row), fields)
            truth = external_result(family, operator, fields, after)
            values = {program(after) for program in survivors}
            stats["queries"] += 1
            stats["wrong_if_frozen"] += legacy(after) != truth
            if len(values) == 1:
                (value,) = values
                stats["published"] += 1
                stats["wrong"] += value != truth
            else:
                stats["withheld"] += 1
        methods[method] = {
            "audit_kind": ("synthetic" if audit.designed else "filing")
            if audit
            else None,
            "audit_inputs": audit.rows if audit else None,
            "survivors": [program.operator for program in survivors],
            "metrics": dict(stats),
        }
    return {"family": family, "fold": fold, "operator": operator, "methods": methods}


def run():
    data = json.loads(source.OUT.read_text())["rows"]
    archive = source.Archive()
    real = {
        (row.issuer, row.family, row.before, row.after, row.start, row.period): row
        for row in archive.replay_rows()
    }

    @cache
    def attested(key, fields):
        row = real[key]
        output = []
        for accession in (row.before, row.after):
            proof = source.acquire(archive, row.issuer, accession, row.cells)
            values = source.authenticate(
                archive, proof, row.issuer, accession, row.cells
            )
            output.append(tuple(values[field] for field in fields))
        return tuple(output)

    tracks = [
        evaluate(data, family, fold, operator, attested)
        for family, fold, operator in product(RECIPES, range(3), OPERATIONS)
    ]
    summary = {}
    for track in tracks:
        for name, result in track["methods"].items():
            summary.setdefault(name, Counter()).update(result["metrics"])
    output = {"tracks": tracks, "summary": summary}
    OUT.write_text(json.dumps(output, sort_keys=True, indent=2) + "\n")
    print(
        f"{len(tracks)} sign-regime trials with independently verified filings",
        flush=True,
    )
    return output


if __name__ == "__main__":
    run()
