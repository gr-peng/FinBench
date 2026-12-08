"""Discover and retain as-published free-cash-flow formulas across policy changes."""

import argparse
import gzip
import json
import re
from collections import Counter
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from urllib.parse import urlparse

from build_data import DATA
from native_route_bench import OUT as RESULTS
from sec_html_index import Exhibit, FinancialRow, RawCell, digest

FOLDER = DATA / "fcf_drift"
MANIFEST = FOLDER / "sources.json"
OUT = RESULTS / "fcf_definition_evolution.json"
RESPONSES = RESULTS / "fcf_definition_responses.jsonl"
FCF = re.compile(r"(?:adjusted )?free cash flow(?:\s*\(\d+\)|\s+\d+)?", re.I)
OCF = re.compile(
    r"operating cash flow|cash (?:flow[s]?|provided).*operating activities", re.I
)

NOTICE = {
    "bank_cash": re.compile(
        r"beginning with .{0,80}?adjusted free cash flow also includes an adjustment to reflect the change in WEX Bank cash balances.{0,130}?\.",
        re.I,
    ),
    "distributions": re.compile(
        r"amended (?:our|its|the) definition of free cash flow to deduct distributions paid to non-controlling interests.{0,180}?\.",
        re.I,
    ),
    "exclude_asset_acquisitions": re.compile(
        r"changed (?:our|its|the) definition of free cash flow to exclude from capital expenditures .{0,110}?asset acquisitions.{0,90}?\.",
        re.I,
    ),
    "asset_sales": re.compile(
        r"revised (?:our|its|the) definition of free cash flow so that it now includes the proceeds from sales of intangible assets and property.{0,150}?\.",
        re.I,
    ),
    "interest_reclassified": re.compile(
        r"effective 2025.{0,40}?no longer include interest paid and interest received in net cash flows from operating activities\.",
        re.I,
    ),
}
FUTURE = re.compile(
    r"Starting in 2025, our definition of free cash flow will be updated to include proceeds .{0,420}?\.",
    re.I,
)
EXPLICIT_ZERO = re.compile(
    r"No distributions were paid to non-controlling interests this quarter\.", re.I
)
TERM_ROLES = frozenset(("asset_sales", "bank_cash", "distributions"))
CHANGE_EVENTS = {
    "wex24q3": "update",
    "rc25q1": "keep",
    "rc25q2": "update",
    "sap24annual": "future",
    "sap25annual": "update",
    "gamb24q3": "update",
}


@dataclass(frozen=True)
class Report:
    spec: dict
    main: Exhibit
    support: Exhibit | None = None

    @property
    def key(self):
        return self.spec["id"]

    @property
    def docs(self):
        return (self.main,) if self.support is None else (self.main, self.support)


@dataclass(frozen=True)
class Frame:
    base: FinancialRow
    target: FinancialRow
    effects: tuple[FinancialRow, ...]
    header: int | None
    axes: tuple[RawCell, ...]

    def data(self):
        return (self.base, *self.effects)


def load_source(entry, accession, folder=FOLDER, include_table_context=False):
    official = urlparse(entry["sec_url"])
    mirror = urlparse(entry["url"])
    source_name = Path(official.path).name
    local_name = entry["file"]
    if (
        official.scheme != "https"
        or official.netloc != "www.sec.gov"
        or not re.fullmatch(
            rf"/Archives/edgar/data/\d+/{re.escape(accession)}/[\w.-]+\.htm",
            official.path,
        )
        or (
            mirror != official
            and (
                mirror.scheme != "https"
                or mirror.netloc != "cdn.yahoofinance.com"
                or not mirror.path.endswith(f"/{accession}/{source_name}")
            )
        )
        or Path(local_name).name != local_name
    ):
        raise ValueError(f"Invalid source binding for {accession}")
    raw = gzip.decompress((folder / local_name).read_bytes())
    if digest(raw) != entry["sha256"]:
        raise ValueError(f"Changed published snapshot {entry['file']}")
    return Exhibit(raw, include_text=True, include_table_context=include_table_context)


def load_reports():
    raw = MANIFEST.read_bytes()
    records = json.loads(raw)
    return [
        Report(
            spec,
            load_source(spec, spec["accession"]),
            load_source(spec["support"], spec["accession"])
            if "support" in spec
            else None,
        )
        for spec in records
    ], digest(raw)


def role(label):
    low = label.lower()
    if "change in wex bank cash balances" in low:
        return "bank_cash"
    if "distributions paid by subsidiaries to non-controlling interest" in low:
        return "distributions"
    if "proceeds from sales of intangible assets" in low:
        return "asset_sales"
    low = re.sub(r"\s*(?:\(\d+\)|footnote\s*\d+|\s+\d+)\s*$", "", low)
    return " ".join(re.findall(r"[a-z]+", low.removeprefix("less:")))


def inside(entry, axes):
    matches = [
        i
        for i, cell in enumerate(axes)
        if cell.start <= entry.column < cell.start + cell.width
    ]
    return matches[0] if len(matches) == 1 else None


def period_signature(row, axes):
    return tuple(inside(entry, axes) for entry in row.entries)


def alignment(table, base, total, strict):
    if not strict:
        for header, axes in reversed(table.years):
            if header >= base.index:
                continue
            left, right = period_signature(base, axes), period_signature(total, axes)
            if None not in left and left == right and len(left) == len(set(left)):
                return header, tuple(axes[i] for i in left)
    return (None, ()) if base.track == total.track else None


def compatible(row, base, axes):
    if axes:
        return period_signature(row, axes) == tuple(range(len(axes)))
    return row.track == base.track


def sums(used):
    return tuple(
        sum(vector) for vector in zip(*(row.values for row in used), strict=True)
    )


def rounding_bound(frame, used):
    unit = min(
        Decimal(1).scaleb(min(0, x.as_tuple().exponent)) for x in frame.target.values
    )
    return unit * Decimal(len(used) + 1) / 2


def numbers_fit(frame, used):
    bound = rounding_bound(frame, used)
    return all(
        abs(first - second) <= bound
        for first, second in zip(sums(used), frame.target.values, strict=True)
    )


def find_frame(report, strict=False):
    candidates = []
    for table in report.main.tables.values():
        for total in table.rows:
            if not FCF.fullmatch(total.label):
                continue
            for base in reversed(table.rows):
                if base.index >= total.index or total.index - base.index > 23:
                    continue
                if not OCF.search(base.label):
                    continue
                grid = alignment(table, base, total, strict)
                if grid is None:
                    continue
                header, axes = grid
                effects = tuple(
                    row
                    for row in table.rows
                    if base.index < row.index < total.index
                    and compatible(row, base, axes)
                )
                if not effects or len(effects) != len(
                    {role(row.label) for row in effects}
                ):
                    continue
                frame = Frame(base, total, effects, header, axes)
                if numbers_fit(frame, frame.data()):
                    candidates.append(frame)
    if not candidates:
        return None
    candidates.sort(key=lambda f: (-len(f.effects), f.target.index - f.base.index))
    if len(candidates) > 1:
        top, second = candidates[:2]
        if (
            len(top.effects) == len(second.effects)
            and top.target.index - top.base.index
            == second.target.index - second.base.index
            and top.target.values != second.target.values
        ):
            return None
    return candidates[0]


def quoted(report, pattern):
    for doc in report.docs:
        if hit := pattern.search(doc.body):
            return doc.quote(*hit.span())
    return None


def notices(report):
    active = {
        name: hit
        for name, pattern in NOTICE.items()
        if (hit := quoted(report, pattern))
    }
    return active, quoted(report, FUTURE)


def learn(report, frame, read_notice):
    if frame is None:
        return None
    roles = tuple(role(row.label) for row in frame.effects)
    declared, pending = notices(report) if read_notice else ({}, None)
    new_terms = (set(declared) & TERM_ROLES) - set(roles)
    zero = quoted(report, EXPLICIT_ZERO) if new_terms == {"distributions"} else None
    if new_terms and not zero:
        return None
    return {
        "roles": list(roles + tuple(sorted(new_terms))),
        "scope": sorted((set(roles) & TERM_ROLES) | set(declared)),
        "notice": declared,
        "zero": zero,
        "pending": pending,
    }


def cells_for(frame, roles):
    effects = {role(row.label): row for row in frame.effects}
    return tuple(effects[name] for name in roles if name in effects)


def valid_quote(report, value, pattern):
    return value is not None and any(
        doc.verify_quote(value) and pattern.fullmatch(value["text"])
        for doc in report.docs
    )


def deploy(report, frame, plan):
    if frame is None or plan is None:
        return {"publish": False, "accurate": False, "scope_correct": False}
    used = cells_for(frame, plan["roles"])
    missing = set(plan["roles"]) - {role(row.label) for row in used}
    zero_is_current = missing == {"distributions"} and valid_quote(
        report, plan["zero"], EXPLICIT_ZERO
    )
    inputs = (frame.base, *used)
    if (missing and not zero_is_current) or not numbers_fit(frame, inputs):
        return {"publish": False, "accurate": False, "scope_correct": False}
    values = sums(inputs)
    reported = str(frame.target.values[0])
    declared = {
        name
        for name, proof in plan["notice"].items()
        if name in NOTICE and valid_quote(report, proof, NOTICE[name])
    }
    if declared != set(plan["notice"]):
        return {"publish": False, "accurate": False, "scope_correct": False}
    attached = {role(row.label) for row in used} & TERM_ROLES
    certified_scope = attached | declared
    correct_scope = certified_scope == set(report.spec["expected_scope"])
    return {
        "publish": True,
        "accurate": Decimal(reported) == Decimal(report.spec["expected"]),
        "scope_correct": correct_scope,
        "reconstructed": str(values[0]),
        "reported": reported,
        "exact_all_columns": values == frame.target.values,
        "rounding_bound": str(rounding_bound(frame, inputs)),
        "column_residuals": [
            str(reported - computed)
            for computed, reported in zip(values, frame.target.values, strict=True)
        ],
        "scope": sorted(certified_scope),
        "roles": plan["roles"],
        "current_only_zero_evidence": plan["zero"] if zero_is_current else None,
        "inputs": [
            [report.main.receipt(entry) for entry in row.entries] for row in inputs
        ],
        "target_receipts": [
            report.main.receipt(entry) for entry in frame.target.entries
        ],
        "column_authority": {
            "table": frame.target.table,
            "year_header_row": frame.header,
            "year_ranges": [[a.text, a.start, a.width, a.offset] for a in frame.axes],
        },
    }


def compare_versions(reports, frames):
    lookups = (
        ("wex23q3", 0, "wex24q3", 3, "nine months through September 2023"),
        ("sap24annual", 0, "sap25annual", 1, "FY2024"),
    )
    by_id = {r.key: r for r in reports}
    out = []
    for old, i, new, j, period in lookups:
        if frames[old] is None or frames[new] is None:
            continue
        first, second = frames[old], frames[new]
        out.append(
            {
                "period": period,
                "old": by_id[old].main.receipt(first.target.entries[i]),
                "new": by_id[new].main.receipt(second.target.entries[j]),
                "old_operating_cash": str(first.base.values[i]),
                "new_operating_cash": str(second.base.values[j]),
                "disclosed_difference": str(
                    second.target.values[j] - first.target.values[i]
                ),
            }
        )
    return out


def approve(report, frame, learned):
    """Use a JSON round-trip before deployment. Each issue retains its own policy."""
    return deploy(report, frame, json.loads(json.dumps(learned)))


def replay(sequence, frames, numeric, declared):
    modes = (
        "frozen_seed",
        "fit_numbers",
        "versioned_declaration",
        "latest_numbers_on_history",
        "latest_declaration_on_history",
    )
    out = {mode: {} for mode in modes}
    for issuer in sorted({r.spec["issuer"] for r in sequence}):
        stages = [r for r in sequence if r.spec["issuer"] == issuer]
        for r in stages:
            key = r.key
            jobs = (
                numeric[stages[0].key],
                numeric[key],
                declared[key],
                numeric[stages[-1].key],
                declared[stages[-1].key],
            )
            for mode, plan in zip(modes, jobs, strict=True):
                out[mode][key] = approve(r, frames[key], plan)
    return out


def summarize(out):
    return {
        mode: dict(
            Counter(
                evaluated=len(rows),
                numeric_accuracy=sum(row["accurate"] for row in rows.values()),
                correct_scope=sum(row["scope_correct"] for row in rows.values()),
                false_scope_publishes=sum(
                    row["publish"] and not row["scope_correct"] for row in rows.values()
                ),
                exact_all_columns=sum(
                    row.get("exact_all_columns", False) for row in rows.values()
                ),
            )
        )
        for mode, rows in out.items()
    }


def version_trace(sequence, frames, learned):
    """Retain each accession's program and distinguish semantic changes from row changes."""
    current = {}
    versions = {}
    trace = {}
    for report in sequence:
        issuer, accession = report.spec["issuer"], report.spec["accession"]
        prior_accession = current.get(issuer)
        prior = versions.get((issuer, prior_accession))
        plan = learned[report.key]
        version = (issuer, accession)
        versions[version] = json.loads(json.dumps(plan))
        current[issuer] = accession
        result = deploy(report, frames[report.key], versions[version])
        trace[report.key] = {
            "issuer": issuer,
            "accession": accession,
            "previous_accession": prior_accession,
            "verified": result["publish"],
            "scope_changed": (
                set(prior["scope"]) != set(plan["scope"]) if prior and plan else None
            ),
            "roles_changed": (
                set(prior["roles"]) != set(plan["roles"]) if prior and plan else None
            ),
            "future_notice": bool(
                plan and valid_quote(report, plan["pending"], FUTURE)
            ),
        }
    for report in sequence:
        version = (report.spec["issuer"], report.spec["accession"])
        trace[report.key]["verified_after_latest"] = deploy(
            report, frames[report.key], versions[version]
        )["publish"]
    return trace


def ask_change(bank, report, frame, previous, with_text):
    from scope_evidence_discovery import decode_payload

    active, future = notices(report)
    cues = [p["text"] for p in active.values()]
    if future:
        cues.append(future["text"])
    if zero := quoted(report, EXPLICIT_ZERO):
        cues.append(zero["text"])
    prompt = (
        "You maintain the as-published (not today's) free cash flow formula for an issuer. "
        'Return one JSON object {"action":"update"|"keep"|"future","evidence":"numeric"|"disclosure"|"none"}. '
        "Choose update if this disclosure applies a new definition, including a newly declared "
        "deduction which is zero this period. Choose future if the new definition is announced "
        "but clearly not yet applied in the current disclosure. Choose keep if you do not have "
        "evidence of a present or future change. Compare with the previous bridge when supplied. "
        "Treat absent previous data as missing evidence, not as a change."
    )
    body = {
        "definition_change_evidence": cues if with_text else [],
        "current_bridge": [r.wire() for r in (*frame.data(), frame.target)]
        if frame
        else [],
        "previous_bridge_labels": [r.label for r in (*previous.data(), previous.target)]
        if previous
        else [],
    }
    result = bank.get(prompt + "\n" + json.dumps(body, sort_keys=True))
    proposed = decode_payload(result["text"])
    expected = CHANGE_EVENTS[report.key]
    return {
        "proposed": proposed,
        "expected": expected,
        "correct": proposed.get("action") == expected,
        "response": result["key"],
    }


def run(with_model=False, live=False):
    reports, source_hash = load_reports()
    frames = {r.key: find_frame(r) for r in reports}
    sequence = [r for r in reports if r.spec["sequence"]]
    numeric = {r.key: learn(r, frames[r.key], False) for r in reports}
    declared = {r.key: learn(r, frames[r.key], True) for r in reports}
    results = replay(sequence, frames, numeric, declared)
    details = {
        r.key: {
            "accession": r.spec["accession"],
            "source": r.main.source,
            "target_rows": [
                row.wire() for row in (*frames[r.key].data(), frames[r.key].target)
            ]
            if frames[r.key]
            else [],
            "strict_physical_axis": find_frame(r, strict=True) is not None,
            "expected": r.spec["expected"],
            "expected_scope": r.spec["expected_scope"],
            "sec_url": r.spec["sec_url"],
            "support_sec_url": r.spec.get("support", {}).get("sec_url"),
            "declaration_plan": declared[r.key],
        }
        for r in reports
    }
    model = {}
    if with_model:
        from campus_api import Campus, FLASH
        from scope_experiment import FlashBank

        bank = FlashBank(
            Campus(FLASH) if live else None,
            cache_path=RESPONSES,
            label="fcf_definition_evolution",
            ordinary_limit=120,
        )
        for with_text in (False, True):
            name = "numeric_only" if not with_text else "with_original_disclosure"
            cases = {}
            prior = {}
            for r in sequence:
                issuer = r.spec["issuer"]
                frame = frames[r.key]
                if r.key in CHANGE_EVENTS:
                    cases[r.key] = ask_change(
                        bank, r, frame, prior.get(issuer), with_text
                    )
                prior[issuer] = frame
            model[name] = {
                "cases": cases,
                "correct": sum(case["correct"] for case in cases.values()),
                "evaluated": len(cases),
            }
    item = {
        "source_manifest_digest": source_hash,
        "reports": details,
        "totals": summarize(results),
        "replays": results,
        "accession_history": version_trace(sequence, frames, declared),
        "as_published_comparisons": compare_versions(reports, frames),
        "model": model,
    }
    OUT.write_text(json.dumps(item, indent=2, sort_keys=True) + "\n")
    print(
        f"Replayed {len(sequence)} publication events across {len(reports)} complete sources."
    )
    return item


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--no-model", action="store_true")
    args = parser.parse_args()
    run(
        with_model=not args.no_model and (args.live or RESPONSES.exists()),
        live=args.live,
    )
