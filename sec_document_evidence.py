"""Discover and migrate reconciliation evidence directly in complete issuer HTML."""

import argparse
import json
import re
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import combinations, permutations, product

from historical_relation_audit import load_cards
from native_route_bench import OUT as RESULTS
from sec_html_index import load_exhibits

OUT = RESULTS / "sec_document_evidence.json"
RESPONSES = RESULTS / "sec_document_evidence_responses.jsonl"
OPERATING = re.compile(r"\bcash\b.*\boperat|\boperat.*\bcash\b", re.I)
CAPITAL = re.compile(r"\b(?:capital expenditur|property.*equipment)", re.I)
REQUESTS = {
    "amd25q3": ("operating", ("discontinued operations",)),
    "amd26q2": ("operating", ("discontinued operations",)),
    "amd26q3": ("operating", ("discontinued operations",)),
    "xom25q3": ("operating", ("proceeds asset sales",), ("gaap",), ("non-gaap",)),
    "xom25q3wc": ("operating", ("changes operational working capital",)),
    "ibm25q2": ("operating", ("change financing receivables",)),
    "intc25q2": ("capital", ("capital government incentives", "partner contributions")),
    "vfc25q3": ("operating", ("discontinued operations",)),
    "ese26q3": ("operating", ("discontinued operations",)),
}


@dataclass(frozen=True)
class Request:
    measure: str
    components: tuple[str, ...]
    base_required: tuple[str, ...] = ()
    base_excluded: tuple[str, ...] = ()

    def wire(self):
        return {
            "measure": self.measure,
            "adjustments": list(self.components),
            "base_row_must_include": list(self.base_required),
            "base_row_must_exclude": list(self.base_excluded),
        }


@dataclass(frozen=True)
class Plan:
    base: str
    total: str
    adjustments: tuple[tuple[str, int], ...]

    @property
    def handles(self):
        return (self.base, self.total, *(row for row, _ in self.adjustments))

    def wire(self):
        return {
            "base": self.base,
            "total": self.total,
            "adjustments": [list(term) for term in self.adjustments],
        }


def terms(label):
    return set(re.findall(r"[a-z]+", label.lower()))


def measure_match(label, request):
    pattern = OPERATING if request.measure == "operating" else CAPITAL
    return bool(pattern.search(label)) and not re.search(
        r"\b(?:percentage|margin|noncash|ratio|forecast)\b", label, re.I
    )


def component_match(label, request):
    needed = terms(request)
    available = terms(label)
    return all(any(actual.startswith(word) for actual in available) for word in needed)


def within_scope(base, request):
    def phrase(value):
        return " " + " ".join(re.findall(r"[a-z0-9]+", value.lower())) + " "

    label = phrase(base.label)
    return all(phrase(term) in label for term in request.base_required) and not any(
        phrase(term) in label for term in request.base_excluded
    )


def matches_request(rows, request):
    base, total, *adjustments = rows
    return (
        within_scope(base, request)
        and measure_match(base.label, request)
        and measure_match(total.label, request)
        and len(adjustments) == len(request.components)
        and any(
            all(
                component_match(row.label, part)
                for row, part in zip(order, request.components, strict=True)
            )
            for order in permutations(adjustments)
        )
    )


def compile_plan(action):
    if (
        not isinstance(action, dict)
        or set(action) != {"base", "total", "adjustments"}
        or any(not isinstance(action[key], str) for key in ("base", "total"))
        or not isinstance(action["adjustments"], (list, tuple))
        or not 1 <= len(action["adjustments"]) <= 2
    ):
        return None
    signed = []
    for item in action["adjustments"]:
        if (
            not isinstance(item, (list, tuple))
            or len(item) != 2
            or not isinstance(item[0], str)
            or type(item[1]) is not int
            or item[1] not in (-1, 1)
        ):
            return None
        signed.append(tuple(item))
    plan = Plan(action["base"], action["total"], tuple(signed))
    return plan if len(set(plan.handles)) == len(plan.handles) else None


def map_handles(plan, alias):
    if plan is None:
        return None
    base, total, *parts = map(alias, plan.handles)
    if not all((base, total, *parts)):
        return None
    return compile_plan(
        {
            "base": base,
            "total": total,
            "adjustments": [
                (part, sign)
                for part, (_, sign) in zip(parts, plan.adjustments, strict=True)
            ],
        }
    )


def normalize_handle(value):
    if re.fullmatch(r"\d+:\d+", value):
        return value
    match = re.fullmatch(r"table:(\d+):(?:row:(?:(\d+):)?)?(\d+)", value)
    if match is None:
        return None
    table, nested, row = match.groups()
    return f"{table}:{row}" if nested is None or nested == table else None


def resolve(exhibit, plan):
    selected = tuple(exhibit.rows.get(h) for h in plan.handles)
    if None in selected:
        return None
    if len({(r.table, r.track) for r in selected}) != 1:
        return None
    base, total, *parts = selected
    if not all(base.index < row.index < total.index for row in parts):
        return None
    return base, total, *parts


def witnesses(rows, signs):
    return tuple(
        (total - base, sum(c * w for c, w in zip(parts, signs, strict=True)))
        for base, total, *parts in zip(*(row.values for row in rows), strict=True)
    )


def certify(exhibit, plan, mode="all", request=None):
    if plan is None:
        return None
    rows = resolve(exhibit, plan)
    if rows is None or request is not None and not matches_request(rows, request):
        return None
    signs = tuple(sign for _, sign in plan.adjustments)
    pairs = witnesses(rows, signs)
    active = range(len(pairs)) if mode == "all" else (0,)
    if any(abs(pairs[i][0] - pairs[i][1]) > 1 for i in active) or not any(
        pairs[i][1] != 0 for i in active
    ):
        return None
    points = [[exhibit.receipt(row.entries[i]) for row in rows] for i in active]
    body = {"source": exhibit.source, "plan": plan.wire(), "points": points}
    return body if request is None else body | {"request": request.wire()}


def validate_certificate(exhibit, packet, request=None):
    if not isinstance(packet, dict) or packet.get("source") != exhibit.source:
        return False
    plan = compile_plan(packet.get("plan"))
    return plan is not None and packet == certify(exhibit, plan, request=request)


def nearby(base, total, options):
    return tuple(
        row
        for row in options
        if base.index < row.index < total.index and row.track == base.track
    )


def find_plans(exhibit, request, check="all", scoped=False):
    candidates = []
    for table in exhibit.tables.values():
        metrics = [row for row in table.rows if measure_match(row.label, request)]
        terms = [
            [row for row in table.rows if component_match(row.label, part)]
            for part in request.components
        ]
        if not all(terms):
            continue
        for base, total in combinations(metrics, 2):
            if scoped and not within_scope(base, request):
                continue
            if base.track != total.track or total.index - base.index > 22:
                continue
            options = [nearby(base, total, matching) for matching in terms]
            for selected in product(*options):
                if len(set(selected)) != len(selected):
                    continue
                steps = (
                    product((1, -1), repeat=len(selected))
                    if check != "text"
                    else [(1,) * len(selected)]
                )
                for signs in steps:
                    rows = (base, total, *selected)
                    plan = Plan(
                        base.handle,
                        total.handle,
                        tuple(
                            (row.handle, sign)
                            for row, sign in zip(selected, signs, strict=True)
                        ),
                    )
                    if check == "text":
                        candidates.append(((total.index - base.index,), plan))
                        continue
                    pairs = witnesses(rows, signs)
                    active = pairs if check == "all" else pairs[:1]
                    informative = sum(value != 0 for _, value in active)
                    difference = sum(abs(change - value) for change, value in active)
                    if informative and all(
                        abs(change - value) <= 1 for change, value in active
                    ):
                        candidates.append(
                            ((-informative, difference, total.index - base.index), plan)
                        )
    return sorted(candidates, key=lambda item: item[0])


def discover(exhibit, request, check="all", scoped=False):
    candidates = find_plans(exhibit, request, check, scoped)
    if not candidates:
        return None
    score, winner = candidates[0]
    if check != "text" and any(
        rank == score and plan != winner for rank, plan in candidates[1:]
    ):
        return None
    return winner


def expected_rows(exhibit, card):
    """Build the oracle from the separately transcribed full value trajectories."""
    values = list(zip(*(col.values for col in card.columns), strict=True))
    base, total = values[1 - card.adjusted], values[card.adjusted]
    matches = []
    for table in exhibit.tables.values():
        possible = [
            [row for row in table.rows if row.values == series]
            for series in [base, total, *values[2:]]
        ]
        for rows in product(*possible):
            if len(set(rows)) != len(rows):
                continue
            plan = Plan(
                rows[0].handle,
                rows[1].handle,
                tuple(
                    (row.handle, sign)
                    for row, sign in zip(rows[2:], card.signs, strict=True)
                ),
            )
            if certify(exhibit, plan):
                matches.append(plan)
    return tuple(matches)


def score(exhibit, plan, reference, use_gate=True, request=None):
    if plan is None:
        return {
            "selected": None,
            "correct": False,
            "false_publish": False,
            "certified": False,
        }
    resolved = resolve(exhibit, plan)
    packet = certify(exhibit, plan, request=request)
    accepted = packet is not None if use_gate else resolved is not None
    correct = accepted and any(
        plan.base == item.base
        and plan.total == item.total
        and set(plan.adjustments) == set(item.adjustments)
        for item in reference
    )
    return {
        "selected": plan.wire(),
        "correct": correct,
        "false_publish": accepted and not correct,
        "certified": packet is not None,
        "packet": packet,
    }


def freeze(exhibit, plan, request):
    if plan is None:
        return None
    packet = certify(exhibit, plan, request=request)
    if packet is None:
        return None
    all_rows = resolve(exhibit, plan)
    return {
        "packet": packet,
        "labels": [row.label for row in all_rows],
        "signs": [sign for _, sign in plan.adjustments],
    }


def rebind(exhibit, learned, request):
    if learned is None or learned["packet"].get("request") != request.wire():
        return None
    labels = [terms(label) for label in learned["labels"]]
    matches = []
    for table in exhibit.tables.values():
        rows = [
            tuple(row for row in table.rows if terms(row.label) == label)
            for label in labels
        ]
        for base, total, *parts in product(*rows):
            plan = Plan(
                base.handle,
                total.handle,
                tuple(
                    (row.handle, sign)
                    for row, sign in zip(parts, learned["signs"], strict=True)
                ),
            )
            if certify(exhibit, plan, request=request):
                matches.append(plan)
    return matches[0] if len(matches) == 1 else None


def menu(exhibit, request, full=True):
    ranked = []
    for table in exhibit.tables.values():
        shown = [
            row
            for row in table.rows
            if measure_match(row.label, request)
            or any(component_match(row.label, part) for part in request.components)
        ]
        merit = (
            sum(
                any(component_match(row.label, p) for row in shown)
                for p in request.components
            ),
            sum(measure_match(row.label, request) for row in shown),
        )
        if shown:
            ranked.append((merit, table, shown))
    return [
        {
            "table": table.index,
            "heading": table.context,
            "rows": [
                row.wire() if full else row.wire() | {"values": [str(row.values[0])]}
                for row in shown[:20]
            ],
        }
        for _, table, shown in sorted(ranked, key=lambda x: x[0], reverse=True)[:3]
    ]


def model_plan(exhibit, request, bank, full, opaque=False, feedback=None):
    from scope_evidence_discovery import decode_payload

    prompt = (
        "Propose an executable table reconciliation for a financial harness. Find two source "
        "rows of the requested measure and the intervening adjustment terms in the same table. "
        "The base row is the earlier endpoint, and total is the later row incorporating "
        "the specified adjustment(s). Infer whether each term is added or subtracted from the "
        "values and the disclosure. Cross-check against additional periods when supplied. "
        'Answer only {"base":"table:row","total":"table:row","adjustments":[["table:row",1]]} '
        "with coefficients 1 or -1, or {} if insufficient evidence. "
    )
    charts = menu(exhibit, request, full)
    aliases = {}
    if opaque:
        for chart in charts:
            for row in chart["rows"]:
                key = f"R{len(aliases) + 1:03}"
                aliases[key] = row["row"]
                row["row"] = key
        prompt = prompt[: prompt.index("Answer only")] + (
            "Each source row has a reference like R001. Copy that reference exactly. "
            'Return only {"base":"R001","total":"R003","adjustments":[["R002",1]]} '
            "using your chosen references and signs, or {} if insufficient evidence. "
        )
    body = {
        "measure": request.measure,
        "adjustments": request.components,
        "base_row_must_include": request.base_required,
        "base_row_must_exclude": request.base_excluded,
        "charts": charts,
    }
    if feedback is not None:
        reverse = {value: key for key, value in aliases.items()}
        previous = map_handles(feedback["previous"], reverse.get)
        body["previous"] = previous.wire() if previous is not None else None
        body["verification"] = feedback["verification"]
        prompt += "Revise your previous proposal using the verifier feedback and return a fresh rule. "
    response = bank.get(prompt + "\n" + json.dumps(body, sort_keys=True))
    plan = compile_plan(decode_payload(response["text"]))
    return (map_handles(plan, aliases.get) if opaque else plan), response["key"]


def aggregate(results: Iterable[dict]):
    rows = tuple(results)
    return {
        "requests": len(rows),
        **{
            key: sum(r[key] for r in rows)
            for key in ("correct", "false_publish", "certified")
        },
    }


def revise_from_residual(rows, model, bank):
    source = "xom25q3_release/xom25q3wc"
    target = "xom25q3_exhibit/xom25q3wc"
    if source not in rows or target not in rows:
        return {}
    previous = compile_plan(
        model["opaque_history"]["trials"][source]["deployed"]["selected"]
    )
    _, exhibit, query, expected = rows[source]
    _, new_exhibit, _, new_expected = rows[target]
    if previous is None or certify(exhibit, previous, request=query) is not None:
        return {}
    query = Request(query.measure, query.components, ("asset sales",))
    terms_used = tuple(sign for _, sign in previous.adjustments)
    original_rows = tuple(exhibit.rows.get(handle) for handle in previous.handles)
    same_grid = (
        None not in original_rows
        and len({(row.table, row.track) for row in original_rows}) == 1
    )
    residuals = (
        [
            str(change - adjustment)
            for change, adjustment in witnesses(original_rows, terms_used)
        ]
        if same_grid
        else None
    )
    diagnostic = {
        "accepted": False,
        "residuals_in_disclosure_column_order": residuals,
        "same_source_table_and_period_grid": same_grid,
        "adjustments_between_endpoints": resolve(exhibit, previous) is not None,
        "base_matches_requested_scope": same_grid
        and within_scope(original_rows[0], query),
    }
    scores = {}
    for method, verification in (
        ("retry", {"accepted": False, "residuals_in_disclosure_column_order": None}),
        ("show_diagnostic", diagnostic),
    ):
        revision, key = model_plan(
            exhibit,
            query,
            bank,
            full=True,
            opaque=True,
            feedback={
                "previous": previous,
                "verification": verification,
            },
        )
        frozen = freeze(exhibit, revision, query)
        restored = json.loads(json.dumps(frozen))
        scores[method] = {
            "response": key,
            "verification": verification,
            "original": score(exhibit, revision, expected, request=query),
            "transfer": score(
                new_exhibit,
                rebind(new_exhibit, restored, query),
                new_expected,
                request=query,
            ),
        }
    compiled = discover(exhibit, query, scoped=True)
    frozen = json.loads(json.dumps(freeze(exhibit, compiled, query)))
    scores["compile_candidates"] = {
        "original": score(exhibit, compiled, expected, request=query),
        "transfer": score(
            new_exhibit, rebind(new_exhibit, frozen, query), new_expected, request=query
        ),
    }
    return scores


def run(with_model=False, live=False):
    exhibits = load_exhibits()
    cards, _ = load_cards()
    by_id = {c.key: c for c in cards}
    rows, summaries, gold, sources = {}, {}, {}, {}
    for key, (spec, exhibit) in exhibits.items():
        identifier = spec["card"]
        goals = [identifier, "xom25q3wc"] if identifier == "xom25q3" else [identifier]
        sources[key] = {
            "tables": exhibit.table_count,
            "numeric_rows": len(exhibit.rows),
            "url": spec["url"],
        }
        for goal in goals:
            card = by_id[goal]
            request = Request(*REQUESTS[goal])
            identity = f"{key}/{goal}"
            expected = expected_rows(exhibit, card)
            gold[identity] = [p.wire() for p in expected]
            rows[identity] = spec, exhibit, request, expected
    methods = {
        "text_only": (lambda doc, q: discover(doc, q, "text"), False, False),
        "current_relation": (lambda doc, q: discover(doc, q, "current"), False, False),
        "all_historical": (discover, True, False),
        "qualify_scope": (lambda doc, q: discover(doc, q, scoped=True), True, True),
    }
    cases = {}
    for method, (action, check, scope) in methods.items():
        trials = {
            key: score(
                exhibit, action(exhibit, query), target, check, query if scope else None
            )
            for key, (_, exhibit, query, target) in rows.items()
        }
        cases[method] = trials
        summaries[method] = aggregate(trials.values())
    migrations = {}
    for key, (spec, exhibit, request, expected) in rows.items():
        if spec["rendering"] != "press":
            continue
        goal = key.split("/")[1]
        previous = next(
            (
                entry
                for entry in rows.values()
                if entry[0]["rendering"] == "attachment"
                and entry[0]["card"] == spec["card"]
            ),
            None,
        )
        if previous is None:
            continue
        original = previous[1]
        plan = discover(original, request, scoped=True)
        frozen = freeze(original, plan, request)
        if frozen is None:
            continue
        restored = json.loads(json.dumps(frozen, sort_keys=True))
        if not validate_certificate(original, restored["packet"], request):
            raise ValueError(
                "Serialized certificate failed to verify in the original scope"
            )
        migrations[key] = {
            "blind_coordinate_copy": score(exhibit, plan, expected, use_gate=False),
            "accept_stale_certificate": validate_certificate(
                exhibit, restored["packet"], request
            ),
            "rebound": score(
                exhibit, rebind(exhibit, restored, request), expected, request=request
            ),
            "fresh_discovery": score(
                exhibit,
                discover(exhibit, request, scoped=True),
                expected,
                request=request,
            ),
            "scope_changed": original.source != exhibit.source,
        }
        blind_total = exhibit.rows.get(plan.total)
        migrations[key]["naive_total_value"] = (
            {
                "row": blind_total.handle,
                "label": blind_total.label,
                "value": str(blind_total.values[0]),
                "correct_source": any(
                    ref.total == blind_total.handle for ref in expected
                ),
            }
            if blind_total is not None
            else None
        )
    model = {}
    repair = {}
    if with_model:
        from campus_api import Campus, FLASH
        from scope_experiment import FlashBank

        bank = FlashBank(
            Campus(FLASH) if live else None,
            cache_path=RESPONSES,
            label="sec_document_evidence",
            ordinary_limit=220,
        )
        for context in ("current_only", "include_history", "opaque_history"):
            trials = {}
            for key, (_, exhibit, request, expected) in rows.items():
                if key.split("/")[0] not in {
                    "amd25q3_exhibit",
                    "amd26q3_release",
                    "intc25q2_exhibit",
                    "ibm25q2_release",
                    "xom25q3_release",
                    "ese26q3_10q",
                    "vfc25q3_10q",
                }:
                    continue
                plan, reply = model_plan(
                    exhibit,
                    request,
                    bank,
                    context != "current_only",
                    context == "opaque_history",
                )
                trials[key] = {
                    "deployed": score(exhibit, plan, expected, request=request),
                    "normalized_locators": score(
                        exhibit,
                        map_handles(plan, normalize_handle),
                        expected,
                        request=request,
                    ),
                    "without_verifying": score(exhibit, plan, expected, use_gate=False),
                    "response": reply,
                }
            model[context] = {
                "deployed": aggregate(r["deployed"] for r in trials.values()),
                "normalized_locators": aggregate(
                    r["normalized_locators"] for r in trials.values()
                ),
                "without_verifying": aggregate(
                    r["without_verifying"] for r in trials.values()
                ),
                "trials": trials,
            }
        repair = revise_from_residual(rows, model, bank)
    result = {
        "sources": sources,
        "oracle": gold,
        "summaries": summaries,
        "trials": cases,
        "migrations": migrations,
        "ambiguous_exact": {
            key: [
                {
                    "plan": plan.wire(),
                    "base_scope_matches": within_scope(exhibit.rows[plan.base], query),
                }
                for rank, plan in candidates
                if rank == candidates[0][0]
            ]
            for key, (_, exhibit, query, _) in rows.items()
            if (candidates := find_plans(exhibit, query))
            and discover(exhibit, query) is None
        },
        "model": model,
        "repair": repair,
    }
    OUT.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(
        f"Examined {len(rows)} source tasks from {len(exhibits)} complete HTML files."
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--no-model", action="store_true")
    args = parser.parse_args()
    run(
        with_model=not args.no_model and (args.live or RESPONSES.exists()),
        live=args.live,
    )
