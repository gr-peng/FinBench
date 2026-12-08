"""Learn bounded table-observer extensions from disclosures with missing proofs."""

import argparse
import json
import re
from dataclasses import asdict, replace

from fcf_observer_discovery import (
    DEFAULT_SCHEMA,
    QUERIES,
    SOURCE,
    VINTAGES,
    Query,
    Schema,
    aliases,
    certified,
    evaluate_candidate,
    facts,
    load,
    operating_base,
    row_role,
    select,
)
from native_route_bench import OUT as RESULTS

TRANSFER = SOURCE.with_name("fcf_observer_transfer")
OUT = RESULTS / "fcf_observer_adaptation.json"
RESPONSES = RESULTS / "fcf_observer_adaptation_responses.jsonl"
DEVELOPMENT = (
    Query("tyler_quarter", ("tyler",), "filed", "total", "2026-06-30", 3, "118515"),
    Query("tyler_half", ("tyler",), "filed", "total", "2026-06-30", 6, "221280"),
    Query(
        "dollar_quarter", ("dollar",), "filed", "continuing", "2026-10-31", 3, "121.6"
    ),
    Query(
        "dollar_year_to_date",
        ("dollar",),
        "filed",
        "continuing",
        "2026-10-31",
        9,
        "1188.3",
    ),
)
UNSEEN = (
    Query("rubrik_quarter", ("rubrik",), "filed", "total", "2026-07-31", 3, "65672"),
    Query("rubrik_half", ("rubrik",), "filed", "total", "2026-07-31", 6, "139285"),
    Query("signet_quarter", ("signet",), "filed", "total", "2026-08-01", 3, "30.8"),
    Query("signet_half", ("signet",), "filed", "total", "2026-08-01", 6, "-138.4"),
    Query("chewy_quarter", ("chewy",), "filed", "total", "2026-08-02", 3, "89.5"),
    Query("chewy_half", ("chewy",), "filed", "total", "2026-08-02", 6, "160.3"),
    Query("news_annual", ("news",), "filed", "continuing", "2026-06-30", 12, "811"),
    Query(
        "stitch_quarter", ("stitch",), "filed", "continuing", "2026-08-01", 3, "4401"
    ),
    Query(
        "stitch_annual", ("stitch",), "filed", "continuing", "2026-08-01", 12, "19846"
    ),
)
BORING_TOKENS = frozenset(
    ("the", "and", "all", "other", "less", "ended", "with", "from", "net")
)


def audit(doc):
    out = []
    for table in doc.tables.values():
        for target in table.rows:
            if row_role(aliases(target), DEFAULT_SCHEMA) != "fcf":
                continue
            rows = [row for row in table.rows if 0 < target.index - row.index <= 8]
            if not any(operating_base(aliases(row)) for row in rows):
                continue
            headings = [
                [
                    cell.text
                    for cell in line
                    if re.search(r"\d|weeks|months|year", cell.text, re.I)
                ]
                for line in table.headers
            ]
            out.append(
                {
                    "header_rows": [row for row in headings if row],
                    "operands": [
                        {r.label: [str(value) for value in r.values]} for r in rows[-7:]
                    ],
                    "published_target": {
                        target.label: [str(value) for value in target.values]
                    },
                    "known_roles": {
                        r.label: row_role(aliases(r), DEFAULT_SCHEMA) for r in rows
                    },
                }
            )
    return out[:4]


def decode_schema(payload):
    if not isinstance(payload, dict) or type(payload.get("fiscal_weeks")) is not bool:
        return None
    stems = payload.get("adjustment_stems")
    if not isinstance(stems, list) or len(stems) > 5:
        return None
    rules = []
    for rule in stems:
        if not isinstance(rule, list) or not 1 <= len(rule) <= 5:
            return None
        if not all(
            isinstance(token, str)
            and re.fullmatch(r"[a-z]{3,25}", token)
            and token not in BORING_TOKENS
            for token in rule
        ):
            return None
        rules.append(tuple(dict.fromkeys(rule)))
    return Schema(payload["fiscal_weeks"], tuple(dict.fromkeys(rules)))


def propose(bank, observations, feedback=None):
    from scope_evidence_discovery import decode_payload

    prompt = (
        "Repair reusable extraction rules for a free cash flow report parser. The parser currently "
        "recognizes fiscal periods written in months, ordinary capex rows, and arithmetic across "
        "multiple fiscal columns. The diagnostics below come from reports that the parser cannot verify. "
        "Propose only additions that explain the failures. You can enable standard 13-week fiscal "
        "blocks (including 26, 39 and 52 weeks), and add up to five adjustment-role rules. Each rule is "
        "a list of lowercase word stems of length at least three; all stems must occur in an eligible "
        "row label. Choose stems for the accounting concept so the rule can transfer across issuers "
        "with different wording. A separate runtime still verifies multi-column arithmetic. "
        'Return JSON only as {"fiscal_weeks":true,"adjustment_stems":[["example","asset"]]}.\n'
        + json.dumps(
            {"development_diagnostics": observations, "validation_feedback": feedback},
            sort_keys=True,
        )
    )
    response = bank.get(prompt)
    return decode_payload(response["text"]), response["key"]


def outcomes(docs, questions, schema, fallback=None):
    sources = {source for q in questions for source in q.sources}
    catalog = {
        key: facts(docs[key], VINTAGES.get(key, "filed"), schema) for key in sources
    }
    for key, items in catalog.items():
        if any(not certified(docs[key], item, schema) for item in items):
            raise ValueError(f"Invalid schema evidence in {key}")
    rows = {}
    expanded = {}
    for q in questions:
        pool = [item for source in q.sources for item in catalog[source]]
        constraints = q.constraints()
        direct = select(pool, constraints, constraints)
        used_fallback = False
        if (
            direct is None
            and fallback
            and not any(
                all(item[key] == value for key, value in constraints.items())
                for item in pool
            )
        ):
            used_fallback = True
            for source in q.sources:
                if source not in expanded:
                    doc = docs[source]
                    items = facts(doc, VINTAGES.get(source, "filed"), fallback)
                    if any(not certified(doc, item, fallback) for item in items):
                        raise ValueError(f"Invalid broadened proof in {source}")
                    expanded[source] = items
            broader = [item for source in q.sources for item in expanded[source]]
            direct = select(broader, constraints, constraints)
        rows[q.key] = evaluate_candidate(q, direct, constraints) | {
            "expanded_search": used_fallback
        }
    return rows


def passes(row):
    return row["amount_correct"] and row["scope_correct"]


def count(rows):
    return sum(map(passes, rows.values()))


def validate(docs, schema, previous):
    checks = outcomes(docs, (*DEVELOPMENT, *QUERIES), schema)
    missed = [q.key for q in DEVELOPMENT if not passes(checks[q.key])]
    regressed = [
        q.key for q in QUERIES if passes(previous[q.key]) and not passes(checks[q.key])
    ]
    return {"missing_development_proofs": missed, "regressed_proofs": regressed}


def run(with_model=False, live=False):
    old, old_digest = load()
    transfer, new_digest = load(TRANSFER)
    docs = old | transfer
    all_queries = (*QUERIES, *DEVELOPMENT, *UNSEEN)
    unchanged = outcomes(docs, all_queries, DEFAULT_SCHEMA)
    modes = {
        "frozen": unchanged,
        "expanded_row_search": outcomes(docs, all_queries, Schema(adjacent_rows=True)),
        "expanded_row_search_with_week_labels": outcomes(
            docs, all_queries, Schema(fiscal_weeks=True, adjacent_rows=True)
        ),
    }
    configs = {}
    pending = {}
    if with_model:
        from campus_api import Campus, FLASH
        from scope_experiment import FlashBank

        bank = FlashBank(
            Campus(FLASH) if live else None,
            cache_path=RESPONSES,
            label="fcf_observer_adaptation",
            ordinary_limit=200,
        )
        observations = {
            source: audit(transfer[source]) for source in ("tyler", "dollar")
        }
        feedback = None
        for attempt in ("draft", "repair"):
            patch, response = propose(bank, observations, feedback)
            schema = decode_schema(patch)
            feedback = (
                validate(docs, schema, unchanged)
                if schema
                else {"error": "Malformed schema"}
            )
            configs[attempt] = {
                "patch": patch,
                "response": response,
                "validation": feedback,
            }
            if schema and not any(feedback.values()):
                pending = json.loads(json.dumps(asdict(schema)))
                compiled = decode_schema(pending)
                if compiled is None:
                    raise ValueError("Could not reload accepted observer rules")
                modes["model_compiled"] = outcomes(docs, all_queries, compiled)
                wider = replace(compiled, adjacent_rows=True)
                modes["model_then_expanded_search"] = outcomes(
                    docs,
                    all_queries,
                    compiled,
                    fallback=wider,
                )
                modes["model_then_expanded_search_with_normalized_years"] = outcomes(
                    docs,
                    all_queries,
                    compiled,
                    fallback=replace(wider, normalize_year_headings=True),
                )
                break
        if not pending:
            modes["model_compiled"] = unchanged
    totals = {}
    for method, rows in modes.items():
        totals[method] = {
            name: count({q.key: rows[q.key] for q in queries})
            for name, queries in (
                ("regression", QUERIES),
                ("development", DEVELOPMENT),
                ("unseen", UNSEEN),
            )
        }
    result = {
        "source_hash": new_digest,
        "regression_source_hash": old_digest,
        "evaluation": totals,
        "modes": modes,
        "patch_attempts": configs,
        "deployed_schema": pending,
    }
    OUT.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--live", action="store_true")
    args = cli.parse_args()
    print(run(with_model=args.live or RESPONSES.exists(), live=args.live)["evaluation"])
