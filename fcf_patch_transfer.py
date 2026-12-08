"""Search source exhibits, compile FCF rule edits, and replay later releases."""

import argparse
import json
import re
from dataclasses import dataclass
from decimal import Decimal

from build_data import DATA
from fcf_definition_evolution import alignment, compatible, load_source
from native_route_bench import OUT as RESULTS
from sec_html_index import digest, number

SOURCE = DATA / "fcf_transfer"
OUT = RESULTS / "fcf_patch_transfer.json"
RESPONSES = RESULTS / "fcf_patch_transfer_responses.jsonl"
METRIC = re.compile(r"(adjusted )?free cash flow")
OCF = re.compile(r"(?:net )?cash (?:flow[s]?|from|provided|used).*operating activities")
NOTE = re.compile(r"\b(?:amend|revis|redefin|renam|re-nam|chang|began report)", re.I)
OMIT = re.compile(r"\b(?:deduct|exclud|includ|add|subtract|remov)", re.I)
RENAME = re.compile(
    r"\b(?:(?:changed?|changes|changing)\s+(?:(?:the|its|our)\s+)?(?:name|title)|re-?nam(?:e|ed|es|ing))\b",
    re.I,
)
RENAMED_TO_ADJUSTED = re.compile(r'\bto\s+["“]?adjusted free cash flow\b', re.I)
PROSPECTIVE = re.compile(r"\b(?:will|plans? to|intend(?:s)? to)\b", re.I)
FLAT_HEADING = re.compile(r"reconciliation of (?:non.gaap )?free cash flow ", re.I)
AMOUNT = r"(?:\(\d[\d,]*(?:\.\d+)?\)|-?\d[\d,]*(?:\.\d+)?|[–—-])"
FLAT_ROW = re.compile(
    rf"([a-zA-Z][a-zA-Z ()/-]+?)\s+((?:\s*(?:\$\s*)?{AMOUNT}(?=\s|$)){{2,8}})"
)
QUERY = "free cash flow change definition adjusted exclude rename effective"
HOLDOUT = {
    "htz": ("keep", 0, {"adjusted": "-395"}, {"adjusted": "-466"}, {"adjusted": "162"}),
    "spt": (
        "amend",
        0,
        {"standard": "9311"},
        {"standard": "6557"},
        {"standard": "19480"},
    ),
    "tak": (
        "split",
        1,
        {"standard": "283.4"},
        {"standard": "112.9", "adjusted": "23.7"},
        {"standard": "344.4", "adjusted": "247.5"},
    ),
}


def label_key(label):
    label = re.sub(
        r"\s*(?:\*\s*\d+|\((?:non[- ]?(?:ifrs|gaap)|\d+)\))$", "", label.lower()
    )
    return re.sub(r"[^a-z]+", " ", label).strip()


def metric(label):
    key = label_key(label).removeprefix("non gaap ")
    match = METRIC.fullmatch(key)
    return ("adjusted" if match[1] else "standard") if match else None


@dataclass(frozen=True)
class Line:
    handle: str
    label: str
    values: tuple
    proof: object

    def public(self):
        return [self.handle, self.label, [str(v) for v in self.values]]


@dataclass(frozen=True)
class Bridge:
    base: Line
    adjustments: tuple[Line, ...]
    target: Line

    def public(self):
        return {
            "base": self.base.public(),
            "rows": [row.public() for row in self.adjustments],
            "reported": self.target.public(),
        }


def fits(target, inputs):
    if any(len(r.values) != len(target.values) for r in inputs):
        return False
    rows = zip(target.values, *(row.values for row in inputs), strict=True)
    for expected, *terms in rows:
        units = [
            Decimal(1).scaleb(min(0, x.as_tuple().exponent)) for x in (expected, *terms)
        ]
        if abs(expected - sum(terms)) > sum(units) / 2:
            return False
    return True


def source_line(doc, row, width):
    entries = row.entries[:width]
    return Line(
        row.handle,
        row.label,
        tuple(e.value for e in entries),
        [doc.receipt(e) for e in entries],
    )


def native_bridges(doc):
    for table in doc.tables.values():
        # A change column and a translated copy are derived from the two fiscal observations.
        derived_columns = "vs. PY" in table.context and "USD" in table.context
        for target in table.rows:
            if metric(target.label) is None:
                continue
            for base in table.rows:
                if not 0 < target.index - base.index <= 18 or not OCF.match(
                    label_key(base.label)
                ):
                    continue
                grid = alignment(table, base, target, False)
                if grid is None and not (
                    derived_columns and base.track[:2] == target.track[:2]
                ):
                    continue
                width = 2 if derived_columns else len(target.entries)
                head = source_line(doc, base, width)
                tail = source_line(doc, target, width)
                rows = []
                for row in table.rows:
                    if not base.index < row.index < target.index:
                        continue
                    aligned = (
                        row.track[:2] == base.track[:2]
                        if derived_columns
                        else compatible(row, base, grid[1])
                    )
                    if not aligned:
                        continue
                    line = source_line(doc, row, width)
                    subtotal = "cash flow" in label_key(row.label) and fits(
                        line, (head, *rows)
                    )
                    if not subtotal:
                        rows.append(line)
                if rows and fits(tail, (head, *rows)):
                    yield Bridge(head, tuple(rows), tail)


def flat_bridges(doc):
    for heading in FLAT_HEADING.finditer(doc.body):
        window = doc.body[heading.end() : heading.end() + 1800]
        rows = []
        for match in FLAT_ROW.finditer(window):
            start, end = (heading.end() + i for i in match.span())
            values = tuple(number(m[0]) for m in re.finditer(AMOUNT, match[2]))
            line = Line(f"text:{start}", match[1], values, doc.quote(start, end))
            rows.append(line)
            if len(rows) > 16:
                break
            if metric(line.label) is None:
                continue
            if (
                len(rows) >= 3
                and OCF.match(label_key(rows[0].label))
                and fits(line, rows[:-1])
            ):
                yield Bridge(rows[0], tuple(rows[1:-1]), line)
            break


def bridges(doc):
    out = {b.target.handle: b for b in native_bridges(doc)}
    if not out:
        out = {b.target.handle: b for b in flat_bridges(doc)}
    return out


def rule(bridge, terms):
    return {
        "base": base_key(bridge.base.label),
        "roles": sorted(label_key(row.label) for row in terms),
        "metric": metric(bridge.target.label),
    }


def base_key(label):
    key = label_key(label)
    if "operating activities" in key:
        scope = key.split("operating activities", 1)[1].strip()
        if "discontinued operations" in scope:
            return "discontinued operations"
        if "continuing operations" in scope:
            return "continuing operations"
        if scope.removesuffix("gaap").strip() in ("", "operating cash flow"):
            return "operating activities"
    return key


def rebuild(menu):
    rules = {}
    for bridge in menu.values():
        proposal = rule(bridge, bridge.adjustments)
        name = proposal["metric"]
        if name in rules and rules[name] != proposal:
            return {}
        rules[name] = proposal
    return rules


def nearest_policy(prior, current):
    """Match a prior formula to new names using row roles alone."""
    lineage = {}
    for name, policy in prior.items():
        old_roles = set(policy["roles"])
        similarity = {}
        for label, candidate in current.items():
            new_roles = set(candidate["roles"])
            similarity[label] = Decimal(len(old_roles & new_roles)) / len(
                old_roles | new_roles
            )
        if similarity:
            best = max(similarity.values())
            plausible = [
                label
                for label, score in similarity.items()
                if score == best and score > 0
            ]
            if len(plausible) == 1:
                lineage[name] = plausible[0]
    return lineage


def publish(book, menu, period):
    out = {}
    for name, policy in book.items():
        matches = [b for b in menu.values() if metric(b.target.label) == name]
        possibilities = {}
        for bridge in matches:
            if "base" in policy and base_key(bridge.base.label) != policy["base"]:
                continue
            observed = {label_key(row.label): row for row in bridge.adjustments}
            # Rebind to a full same-document bridge. Missing roles remain unobserved.
            if set(observed) <= set(policy["roles"]) and fits(
                bridge.target, (bridge.base, *observed.values())
            ):
                signature = (
                    str(bridge.target.values[period]),
                    base_key(bridge.base.label),
                    tuple(sorted(observed)),
                )
                possibilities[signature] = bridge
        if len(possibilities) == 1:
            (value, _, _), bridge = next(iter(possibilities.items()))
            out[name] = {
                "value": value,
                "unobserved_roles": sorted(
                    set(policy["roles"])
                    - {label_key(r.label) for r in bridge.adjustments}
                ),
                "evidence": [
                    bridge.base.proof,
                    *(row.proof for row in bridge.adjustments),
                    bridge.target.proof,
                ],
            }
    return out


def infer_action(prior, current, lineage):
    if not current:
        return "defer"
    if lineage.get("standard") == "adjusted" and set(current) == {
        "standard",
        "adjusted",
    }:
        return "split"
    if prior == current:
        return "keep"
    return "amend" if prior.keys() == current.keys() else "defer"


def query_terms(words):
    return {part[:5] for part in re.findall(r"[a-z]{3,}", words.lower())}


def search(doc, query, limit=4, transition=None):
    terms = query_terms(query)
    start = 0
    passages = []
    for end in [
        *(m.start() for m in re.finditer(r"(?<=[.!?])\s+(?=[A-Z])", doc.body)),
        len(doc.body),
    ]:
        if 35 <= end - start <= 950:
            passage = doc.quote(start, end)
            text = passage["text"]
            points = len(terms & query_terms(text))
            focused = re.search(r"\bfree cash flow\b", text, re.I)
            if focused:
                points += 2
            if (
                focused
                and transition == "split"
                and NOTE.search(text)
                and RENAME.search(text)
            ):
                points += 10
            if points:
                passages.append((points, len(text), start, passage))
        start = end
    ranked = sorted(passages, key=lambda p: (-p[0], p[1], p[2]))
    return {str(p[2]): p[3] for p in ranked[:limit]}


def compile_edit(doc, previous, menu, found, payload):
    action = payload.get("action")
    if action == "keep":
        return previous, action, None
    if action not in ("amend", "split", "future"):
        return previous, "defer", None
    citation = payload.get("cite")
    quoted = found.get(citation) if isinstance(citation, str) else None
    if not quoted or not doc.verify_quote(quoted):
        return previous, "defer", None
    text = quoted["text"].lower()
    if not (NOTE.search(text) and re.search(r"\bfree cash flow\b", text)):
        return previous, "defer", quoted
    if action == "future":
        return previous, "future" if PROSPECTIVE.search(text) else "defer", quoted
    if PROSPECTIVE.search(text):
        return previous, "defer", quoted

    edits = payload.get("formulas")
    if not isinstance(edits, dict) or set(edits) != (
        set(previous) if action == "amend" else {"standard", "adjusted"}
    ):
        return previous, "defer", quoted
    result = {}
    for name, spec in edits.items():
        if not isinstance(spec, dict) or not isinstance(spec.get("target"), str):
            return previous, "defer", quoted
        bridge = menu.get(spec["target"])
        rows = spec.get("terms")
        if (
            bridge is None
            or name != metric(bridge.target.label)
            or not isinstance(rows, list)
        ):
            return previous, "defer", quoted
        complete = {row.handle for row in bridge.adjustments}
        if (
            not all(isinstance(i, str) for i in rows)
            or len(rows) != len(complete)
            or set(rows) != complete
        ):
            return previous, "defer", quoted
        result[name] = rule(bridge, bridge.adjustments)
    if action == "amend":
        new_roles = {
            r
            for name in result
            for r in set(result[name]["roles"]) - set(previous[name]["roles"])
        }
        if not (OMIT.search(text) and any(phrase_overlap(r, text) for r in new_roles)):
            return previous, "defer", quoted
    if action == "split":
        if (
            not RENAMED_TO_ADJUSTED.search(text)
            or "standard" not in previous
            or not RENAME.search(text)
            or payload.get("continuation") != "adjusted"
        ):
            return previous, "defer", quoted
    return result, action, quoted


def phrase_overlap(role, passage):
    words = query_terms(role) - {"cash", "payme", "relat", "other"}
    return bool(words) and words <= query_terms(passage)


def rectify_split(doc, prior, menu, found, proposal):
    """Supply the operation and its alias from structure, while retaining the agent's row program."""
    structural = nearest_policy(prior, rebuild(menu))
    formulas = proposal.get("formulas")
    if structural.get("standard") != "adjusted" or not isinstance(formulas, dict):
        return None
    if set(formulas) != {"standard", "adjusted"}:
        return None
    for handle in found:
        candidate = proposal | {
            "action": "split",
            "continuation": structural["standard"],
            "cite": handle,
        }
        plan, action, proof = compile_edit(doc, prior, menu, found, candidate)
        if action == "split":
            return plan, action, proof, candidate
    return None


def stage_forecast(doc, prior, menu, found):
    """Record a prospective rename without installing a new rule."""
    if rebuild(menu).keys() != prior.keys():
        return None
    candidates = {
        key: proof
        for key, proof in found.items()
        if doc.verify_quote(proof)
        and RENAME.search(proof["text"])
        and RENAMED_TO_ADJUSTED.search(proof["text"])
    }
    if not candidates or any(
        not PROSPECTIVE.search(p["text"]) for p in candidates.values()
    ):
        return None
    citation = next(iter(candidates))
    plan, action, proof = compile_edit(
        doc, prior, menu, found, {"action": "future", "cite": citation}
    )
    return proof if action == "future" and plan == prior else None


def proposals(bank, prior, menu, doc, method, supplied=None):
    from scope_evidence_discovery import decode_payload

    setup = {
        "installed": {
            k: {field: v for field, v in plan.items() if field != "base"}
            for k, plan in prior.items()
        },
        "current_table_rows": [p.public() for p in menu.values()],
    }
    query = QUERY
    response_keys = []
    if method == "agent_search":
        prompt = (
            "You are maintaining an issuer's as-published free cash flow definitions. "
            "You may search the full new filing once. Suggest a short text query to find evidence "
            'that the scope or naming is modified or stays stable. Return JSON {"query":"..."}.\n'
            + json.dumps(setup, sort_keys=True)
        )
        response = bank.get(prompt)
        response_keys.append(response["key"])
        hint = decode_payload(response["text"]).get("query")
        if isinstance(hint, str) and 0 < len(hint) <= 180:
            query = hint
    found = (
        supplied
        if supplied is not None
        else {}
        if method == "without_text"
        else search(doc, query)
    )
    prompt = (
        "Produce an executable current-filing edit to a versioned free cash flow validator. "
        "Choose action keep, amend, split, future, or defer. Keep means the old meaning still applies. "
        "Amend means a change in the meaning under an existing published name. Split means the old name was replaced "
        "by a two-name family. Future means an announcement only. Do not transfer a change to another metric. "
        "For amend or split, cite one returned passage id and emit all current printed signed adjustment row "
        "ids for each resulting metric. For split, emit continuation to name the new key for the old definition. "
        "No base or subtotal in terms. Metric key 'standard' covers Free Cash Flow "
        "including 'Non-GAAP Free Cash Flow'. 'adjusted' covers explicitly Adjusted Free Cash Flow. "
        + (
            "If you choose future, cite the passage that announces the future change. "
            if method == "advance_notice"
            else ""
        )
        + 'Return JSON {"action":"...","cite":"passage id","continuation":"metric key","formulas":'
        '{"standard":{"target":"reported row id","terms":["adjustment row id"]}}}.\n'
        + json.dumps(
            setup | {"passages": {k: v["text"] for k, v in found.items()}},
            sort_keys=True,
        )
    )
    response = bank.get(prompt)
    response_keys.append(response["key"])
    payload = decode_payload(response["text"])
    return (
        payload,
        found,
        {
            "query": query if found and supplied is None else None,
            "calls": response_keys,
        },
    )


def contrast_probes(bank, docs):
    """Expose an adjacent metric's change and a future notice as distinct commit-gate checks."""
    hertz = docs["htz_change"]
    sibling = {
        key: proof
        for key, proof in search(
            hertz, "revised definition adjusted net income effective", 16
        ).items()
        if NOTE.search(proof["text"])
        and "definition" in proof["text"].lower()
        and "net income" in proof["text"].lower()
        and "free cash flow" not in proof["text"].lower()
    }
    if not sibling:
        raise ValueError("Missing source evidence for the sibling-metric control")
    hertz_passages = search(hertz, QUERY, 3) | dict(list(sibling.items())[:1])
    takeda = docs["tak_old"]
    takeda_passages = search(takeda, QUERY, transition="split")
    if not any(
        RENAME.search(p["text"]) and PROSPECTIVE.search(p["text"])
        for p in takeda_passages.values()
    ):
        raise ValueError("Missing source evidence for the advance-notice control")
    scenarios = (
        (
            "sibling_metric",
            hertz,
            rebuild(bridges(docs["htz_old"])),
            hertz_passages,
            "keep",
        ),
        ("advance_notice", takeda, rebuild(bridges(takeda)), takeda_passages, "future"),
    )
    out = {}
    for name, document, prior, passages, expected in scenarios:
        menu = bridges(document)
        payload, found, trace = proposals(
            bank, prior, menu, document, name, supplied=passages
        )
        plan, action, proof = compile_edit(document, prior, menu, found, payload)
        pending = (
            stage_forecast(document, prior, menu, found) if action == "defer" else None
        )
        out[name] = {
            "action": action,
            "expected": expected,
            "prior_retained": plan == prior,
            "dispatch": payload,
            "evidence": proof,
            "action_after_forecast_compiler": "future" if pending else action,
            "pending_notice": pending,
            "retrieved": found,
            "calls": trace["calls"],
        }
    return out


def open_version(stored, accession, document):
    item = stored.get(accession)
    if not item or item["document"] != document.source:
        return {}, {}
    witness = item["witness"]
    if witness is not None and not document.verify_quote(witness):
        return {}, {}
    return item["policy"], item["continuation"]


def run(with_model=False, live=False):
    index = (SOURCE / "sources.json").read_bytes()
    specs = json.loads(index)
    docs = {k: load_source(v, v["accession"], SOURCE) for k, v in specs.items()}
    modes = ("frozen", "table_rebuild") + (
        (
            "without_text",
            "fixed_search",
            "agent_search",
            "fixed_search_compiler",
            "agent_search_compiler",
            "targeted_research_compiler",
        )
        if with_model
        else ()
    )
    bank = None
    if with_model:
        from campus_api import Campus, FLASH
        from scope_experiment import FlashBank

        bank = FlashBank(
            Campus(FLASH) if live else None,
            cache_path=RESPONSES,
            label="fcf_patch_transfer",
            ordinary_limit=440,
        )

    cases = {}
    for name, (expected, period, old_gold, change_gold, after_gold) in HOLDOUT.items():
        stages = [f"{name}_{suffix}" for suffix in ("old", "change", "after")]
        old, edit, after = [bridges(docs[key]) for key in stages]
        installed = rebuild(old)
        if values(publish(installed, old, period)) != old_gold:
            raise ValueError(f"Historical anchor unavailable: {name}")
        outcomes = {}
        model_runs = {}
        for mode in modes:
            trace, source, proposal = {}, None, {}
            if mode == "frozen":
                plan, action = installed, "keep"
                lineage = {key: key for key in installed}
            elif mode == "table_rebuild":
                plan = rebuild(edit)
                lineage = nearest_policy(installed, plan)
                action = infer_action(installed, plan, lineage)
            else:
                document = docs[stages[1]]
                initial = (
                    "agent_search"
                    if mode == "targeted_research_compiler"
                    else mode.removesuffix("_compiler")
                )
                if initial not in model_runs:
                    model_runs[initial] = proposals(
                        bank, installed, edit, document, initial
                    )
                original, found, trace = model_runs[initial]
                proposal = original
                trace = trace | {"retrieved": found}
                plan, action, source = compile_edit(
                    document, installed, edit, found, proposal
                )
                if mode.endswith("_compiler") and action == "defer":
                    recovered = rectify_split(
                        document, installed, edit, found, proposal
                    )
                    if not recovered and mode == "targeted_research_compiler":
                        followup = search(document, QUERY, transition="split")
                        trace["followup"] = followup
                        recovered = rectify_split(
                            document, installed, edit, followup, proposal
                        )
                    if recovered:
                        plan, action, source, proposal = recovered
                        trace["operation_recompiled"] = True
                trace["model_proposal"] = original
                lineage = (
                    {"standard": proposal["continuation"]}
                    if action == "split"
                    else {key: key for key in installed}
                )
            old_accession, current_accession = (
                specs[k]["accession"] for k in stages[:2]
            )
            released = json.loads(
                json.dumps(
                    {
                        old_accession: {
                            "continuation": {key: key for key in installed},
                            "policy": installed,
                            "document": docs[stages[0]].source,
                            "witness": None,
                        },
                        current_accession: {
                            "continuation": lineage,
                            "policy": plan,
                            "document": docs[stages[1]].source,
                            "witness": source if action in ("amend", "split") else None,
                        },
                    }
                )
            )
            legacy, _ = open_version(released, old_accession, docs[stages[0]])
            current, continuation = open_version(
                released, current_accession, docs[stages[1]]
            )
            replay = [
                publish(legacy, old, period),
                publish(current, edit, period),
                publish(current, after, period),
            ]
            measured = tuple(values(r) for r in replay)
            legacy_metric = next(iter(old_gold))
            designated_alias = "adjusted" if expected == "split" else legacy_metric
            outcomes[mode] = {
                "action": action,
                "decision": action == expected,
                "proposed": proposal,
                "commit_evidence": source,
                "store": released,
                "queries": trace,
                "correct": [
                    r == gold
                    for r, gold in zip(
                        measured, (old_gold, change_gold, after_gold), strict=True
                    )
                ],
                "proved_update": action == expected
                and action in ("amend", "split")
                and source is not None,
                "continued_prior_metric": (
                    continuation.get(legacy_metric) == designated_alias
                    and measured[2].get(designated_alias)
                    == after_gold[designated_alias]
                ),
                "replay": replay,
            }
        cases[name] = {"expect_action": expected, "runs": outcomes, "sources": stages}
    package = {
        "sources_sha256": digest(index),
        "cases": cases,
        "controls": contrast_probes(bank, docs) if with_model else {},
        "totals": {
            mode: {
                "decision": sum(
                    item["runs"][mode]["decision"] for item in cases.values()
                ),
                "proved_update": sum(
                    item["runs"][mode]["proved_update"] for item in cases.values()
                ),
                "continuation": sum(
                    item["runs"][mode]["continued_prior_metric"]
                    for item in cases.values()
                ),
                "correct_by_stage": [
                    sum(item["runs"][mode]["correct"][idx] for item in cases.values())
                    for idx in range(3)
                ],
            }
            for mode in modes
        },
    }
    OUT.write_text(json.dumps(package, indent=2, sort_keys=True) + "\n")
    return package


def values(packet):
    return {k: v["value"] for k, v in packet.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    answers = run(with_model=args.live or RESPONSES.exists(), live=args.live)
    for case, item in answers["cases"].items():
        print(case, {k: (v["action"], v["correct"]) for k, v in item["runs"].items()})
