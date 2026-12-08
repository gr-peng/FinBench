"""Learn an executable SEC exhibit selector from counterexamples."""

import argparse
import json
import re
from collections import Counter
from dataclasses import dataclass, replace
from datetime import timedelta
from hashlib import sha256
from itertools import combinations, product
from urllib.parse import urlparse

from build_data import DATA
from fetch_data import FIRMS
from native_route_bench import OUT as RESULTS
from standalone_witness_discovery import Archive, exhibit_filing_index

CARDS = DATA / "sec_exhibit_cards.json"
OUT = RESULTS / "sec_exhibit_evolution.json"
RESPONSES = RESULTS / "sec_exhibit_evolution_responses.jsonl"
FIELDS = ("end", "duration", "cash_basis", "purchase_basis")
SPLITS = ("calibration", "heldout", "diagnostic", "temporal")
CASH_LABEL = re.compile(r"operat(?:ing|ions).{0,34}cash|cash.{0,40}operat(?:ing|ions)")
EQUIPMENT_LABEL = re.compile(
    r"\b(?:property|properties|equipment|capital expenditur\w*)"
)
PURCHASE = re.compile(r"\b(?:purchase|acqui|addition)\w*")
CASH_MODIFIER = re.compile(
    r"\b(?:excl\w*|asset sales|continuing|discontinued|non-gaap)\b"
)
CAPEX_MODIFIER = re.compile(r"\b(?:net|leas\w*|includ\w*)\b")
QUARTER = re.compile(
    r"\b(?:three months|13 weeks|12 weeks|quarter ended|q[1-4]|[1-4]q\d{2})\b"
)
NONQUARTER = re.compile(
    r"\b(?:ttm|trailing|rolling|ytd|six months|nine months|36 weeks)\b"
)
LITERAL_RULES = (
    "period_allow",
    "period_deny",
    "cash_allow",
    "cash_deny",
    "equipment_allow",
    "equipment_deny",
)


@dataclass(frozen=True)
class Cell:
    handle: str
    title: str
    label: str
    heading: str
    end: str
    amount: int

    def document(self):
        return {
            "cell": self.handle,
            "section": self.title,
            "row": self.label,
            "column": self.heading,
            "displayed_end": self.end,
            "usd_millions": self.amount,
        }


@dataclass(frozen=True)
class Case:
    key: str
    issuer: str
    split: str
    claim: str
    end: str
    difference: int
    exhibit: str
    url: str
    cells: tuple
    witnesses: frozenset
    controlled: bool = False

    def observation(self):
        return {
            "id": self.key,
            "issuer": self.issuer,
            "metric": self.claim,
            "quarter_end": self.end,
            "ytd_bridge_usd_millions": self.difference,
            "exhibit": self.exhibit,
            "rows": [cell.document() for cell in self.cells],
        }


def load_cases():
    raw = CARDS.read_bytes()
    docs = json.loads(raw)
    source = Archive()
    accepted, permitted = exhibit_filing_index()
    tasks = {
        (t.issuer, t.accession, t.kind): t for t in source.tasks if not t.controlled
    }
    cases = []
    seen = set()
    for entry in docs:
        issuer, filing, exhibit = (entry[k] for k in ("issuer", "filing", "exhibit"))
        cik = FIRMS[issuer]
        before = accepted[cik, filing]
        earlier = accepted[cik, exhibit]
        exhibit_root = f"/Archives/edgar/data/{cik}/{exhibit.replace('-', '')}/"
        url = urlparse(entry["url"])
        if (
            url.scheme != "https"
            or url.netloc != "www.sec.gov"
            or not url.path.startswith(exhibit_root)
            or (earlier, exhibit) not in permitted[cik]
            or not before - timedelta(days=7) <= earlier < before
        ):
            raise ValueError(f"Invalid source for {issuer} {exhibit}")
        cells = []
        for tab, table in enumerate(entry["tables"]):
            for row, line in enumerate(table["rows"]):
                for col, (column, amount) in enumerate(
                    zip(table["columns"], line["values"], strict=True)
                ):
                    if type(amount) is not int:
                        raise ValueError("All projected cells use integer USD millions")
                    cells.append(
                        Cell(
                            f"{tab}.{row}.{col}",
                            table["title"],
                            line["label"],
                            column["heading"],
                            column["end"],
                            amount,
                        )
                    )
        handles = {cell.handle for cell in cells}
        for claim, witness_handles in entry["witnesses"].items():
            task = tasks[issuer, filing, claim]
            delta, remainder = divmod(task.components[0].difference, 1_000_000)
            if (
                source.oracle(task) != "missing"
                or remainder
                or not set(witness_handles) <= handles
                or task.key in seen
            ):
                raise ValueError(f"Invalid base-filing case {task.key}")
            seen.add(task.key)
            cases.append(
                Case(
                    task.key,
                    issuer,
                    entry["split"],
                    claim,
                    task.end,
                    delta,
                    exhibit,
                    entry["url"],
                    tuple(cells),
                    frozenset(witness_handles),
                )
            )
    return cases, sha256(raw).hexdigest()


def amount(case, cell):
    return abs(cell.amount) if case.claim == "equipment" else cell.amount


def family(case, cell):
    label = cell.label.lower()
    return bool(
        (CASH_LABEL if case.claim == "operating_cash" else EQUIPMENT_LABEL).search(
            label
        )
    )


def quarter_heading(cell):
    heading = cell.heading.lower()
    return bool(QUARTER.search(heading)) and not NONQUARTER.search(
        f"{cell.title.lower()} {heading}"
    )


def selector(case, enabled):
    selected = []
    for cell in case.cells:
        if not family(case, cell):
            continue
        if "end" in enabled and cell.end != case.end:
            continue
        if "duration" in enabled and not quarter_heading(cell):
            continue
        label = cell.label.lower()
        if (
            case.claim == "operating_cash"
            and "cash_basis" in enabled
            and CASH_MODIFIER.search(label)
        ):
            continue
        if (
            case.claim == "equipment"
            and "purchase_basis" in enabled
            and (
                CAPEX_MODIFIER.search(label)
                or not PURCHASE.search(label)
                or "equipment" not in label
            )
        ):
            continue
        selected.append(cell)
    return tuple(selected)


def counterfactuals(case):
    """Give real distractor rows the candidate amount in explicitly edited excerpts."""
    seen, output = set(), []
    for cell in selector(case, ()):
        if cell.handle in case.witnesses:
            continue
        kind = (
            "different_end"
            if cell.end != case.end
            else "period"
            if cell not in selector(case, {"duration"})
            else "basis"
        )
        if kind in seen:
            continue
        seen.add(kind)
        edited = replace(
            cell,
            amount=-abs(case.difference)
            if case.claim == "equipment"
            else case.difference,
        )
        output.append(
            replace(
                case,
                key=f"{case.key}/{kind}",
                cells=(edited,),
                witnesses=frozenset(),
                controlled=True,
            )
        )
    return output


def score(case, selected):
    references = tuple(c for c in case.cells if c.handle in case.witnesses)
    true_amounts = {amount(case, c) for c in references}
    picked = {c.handle for c in selected}
    proposed = {amount(case, c) for c in selected} == {case.difference}
    eligible = true_amounts == {case.difference}
    contained = bool(picked) and picked <= case.witnesses
    return {
        "eligible": eligible,
        "published": proposed,
        "correct_release": proposed and eligible and contained,
        "false_release": proposed and not (eligible and contained),
        "exact_selection": picked == case.witnesses,
        "inadmissible_reads": len(picked - case.witnesses),
        "reference_amounts": sorted(true_amounts),
        "selected": sorted(picked),
    }


def evaluate(cases, action):
    rows = {case.key: score(case, action(case)) for case in cases}
    keys = (
        "eligible",
        "published",
        "correct_release",
        "false_release",
        "exact_selection",
        "inadmissible_reads",
    )
    return {
        "episodes": len(rows),
        **{key: sum(row[key] for row in rows.values()) for key in keys},
        "trials": rows,
    }


def available_plans():
    return tuple(
        frozenset(key for key, enabled in zip(FIELDS, mask, strict=True) if enabled)
        for mask in product((False, True), repeat=len(FIELDS))
    )


def compatible(case, rule):
    return {cell.handle for cell in selector(case, rule)} == case.witnesses


def select_plan(calibration, budget, active):
    pool = available_plans()
    cases = list(calibration)
    observations = []
    for _ in range(budget):
        if len(pool) <= 1 or not cases:
            break
        if active:

            def disagreement(case):
                bins = Counter(
                    tuple(cell.handle for cell in selector(case, rule)) for rule in pool
                )
                return len(pool) ** 2 - sum(size**2 for size in bins.values())

            case = max(cases, key=disagreement)
            if not disagreement(case):
                break
            cases.remove(case)
        else:
            case = cases.pop(0)
        observations.append(case.key)
        pool = tuple(rule for rule in pool if compatible(case, rule))
    return pool, observations


def consensus(case, plans):
    candidates = {selector(case, plan) for plan in plans}
    return candidates.pop() if len(candidates) == 1 else ()


def uniform_labels(calibration, heldout, budgets=(1, 2, 4)):
    """Evaluate all equal-size sets of audit labels on the same deployment."""
    rules = available_plans()
    complete = (1 << len(rules)) - 1
    compatible_masks = [
        sum(1 << i for i, rule in enumerate(rules) if compatible(case, rule))
        for case in calibration
    ]
    deployments = {}
    summary = {}
    for budget in budgets:
        counts = Counter(subsets=0, full=0, false_release=0, correct_releases=0)
        for subset in combinations(compatible_masks, budget):
            mask = complete
            for item in subset:
                mask &= item
            if mask not in deployments:
                viable = [rule for i, rule in enumerate(rules) if mask & (1 << i)]
                deployments[mask] = evaluate(
                    heldout, lambda case: consensus(case, viable)
                )
            totals = deployments[mask]
            counts["subsets"] += 1
            counts["correct_releases"] += totals["correct_release"]
            counts["false_release"] += totals["false_release"]
            counts["full"] += (
                totals["correct_release"] == totals["eligible"]
                and totals["false_release"] == 0
            )
        summary[str(budget)] = dict(counts)
    return summary


def response_plan(bank, examples, previous=None):
    from scope_evidence_discovery import decode_payload

    prompt = (
        "You are editing a verifier for quarterly US operating cash flow and cash "
        "purchases of property and equipment. An earlier SEC exhibit is already authenticated. "
        "Any rule for selecting evidence must generalize to other issuers. Choose which "
        "existing guards the deployed selector should enable. end checks the fiscal end, "
        "duration requires standalone quarter rather than year-to-date or trailing, "
        "cash_basis excludes adjusted or partial operating cash, and purchase_basis "
        "requires a gross purchase/additions line rather than net or combined capex. "
        "The rule selects evidence before its amount is compared with the YTD difference. "
        'Return JSON exactly {"guards": [...]} with a list of these four names. '
        "Each labeled case names the independently accepted source cells (possibly none). "
    )
    record = {
        "cases": [
            case.observation() | {"audited_witness_cells": sorted(case.witnesses)}
            for case in examples
        ],
        "previous": previous,
    }
    response = bank.get(prompt + "\n" + json.dumps(record, sort_keys=True))
    return compile_guards(decode_payload(response["text"])), response["key"]


def compile_guards(action):
    if not isinstance(action, dict) or set(action) != {"guards"}:
        return None
    value = action["guards"]
    if isinstance(value, list) and all(
        isinstance(x, str) and x in FIELDS for x in value
    ):
        return frozenset(value)
    return None


def case_labels(cases):
    return [
        case.observation() | {"audited_witness_cells": sorted(case.witnesses)}
        for case in cases
    ]


def compile_literals(action):
    if (
        not isinstance(action, dict)
        or set(action) != {*LITERAL_RULES, "check_end"}
        or type(action["check_end"]) is not bool
    ):
        return None
    plan = {"check_end": action["check_end"]}
    for field in LITERAL_RULES:
        value = action[field]
        if not isinstance(value, list) or len(value) > 24:
            return None
        if field.endswith("_allow") and not value:
            return None
        clauses = []
        for clause in value:
            if (
                not isinstance(clause, list)
                or not 1 <= len(clause) <= 4
                or any(
                    not isinstance(term, str) or not 2 <= len(term.strip()) <= 72
                    for term in clause
                )
            ):
                return None
            clauses.append(tuple(term.strip().lower() for term in clause))
        plan[field] = tuple(clauses)
    return plan


def literal_selector(case, plan, bind_period=False):
    if plan is None:
        return ()

    def match(text, clauses):
        return any(all(term in text for term in clause) for clause in clauses)

    role = "cash" if case.claim == "operating_cash" else "equipment"
    picked = []
    for cell in case.cells:
        if (bind_period or plan["check_end"]) and cell.end != case.end:
            continue
        heading, label = cell.heading.lower(), cell.label.lower()
        period_matches = (
            quarter_heading(cell)
            if bind_period
            else (
                match(heading, plan["period_allow"])
                and not match(cell.title.lower() + " " + heading, plan["period_deny"])
            )
        )
        if (
            period_matches
            and match(label, plan[role + "_allow"])
            and not match(label, plan[role + "_deny"])
        ):
            picked.append(cell)
    return tuple(picked)


def generated_patch(bank, labeled, feedback=None):
    from scope_evidence_discovery import decode_payload

    prompt = (
        "Implement a portable selector for SEC earnings releases. Given a fiscal quarter end "
        "and a request for total operating cash flow or gross cash purchases of property "
        "and equipment, identify the correct exhibit cell before comparing amounts. "
        "An audited example shows all acceptable cell handles in its supplied excerpt. "
        "Different issuers express the same row and column concept in different words and dates. "
        "Do not use amounts, accession numbers, issuer names, or years as selectors. "
        "Return only a JSON object with check_end (boolean), period_allow, period_deny, "
        "cash_allow, cash_deny, equipment_allow, equipment_deny. Each *_allow or *_deny "
        "is a list of clauses. Each clause is a list (1 to 4 strings) of required "
        "case-insensitive substrings. The clauses are ORed. Empty deny lists never match. "
        "Positive period applies to the column text. Negative period applies to the section "
        "and column text together. Cash and equipment rules apply to row text. "
        "Form a generalized policy, including the most likely alternative literal "
        "expression of the same accounting concept."
    )
    payload = {"cases": case_labels(labeled), "feedback": feedback}
    response = bank.get(prompt + "\n" + json.dumps(payload, sort_keys=True))
    return compile_literals(decode_payload(response["text"])), response["key"]


def iterate_literal_model(bank, observed, all_calibration):
    stages = []
    checked = list(observed)
    previous, feedback = None, None
    for _ in range(3):
        candidate, key = generated_patch(bank, checked, feedback)
        stages.append((candidate, key, tuple(case.key for case in checked)))
        mistakes = [
            (case, score(case, literal_selector(case, candidate)))
            for case in all_calibration
        ]
        mistakes = [
            (case, state) for case, state in mistakes if not state["exact_selection"]
        ]
        if not mistakes:
            break
        rejected, state = max(
            mistakes,
            key=lambda item: (
                item[1]["false_release"],
                item[0] not in checked,
                item[1]["inadmissible_reads"],
            ),
        )
        feedback = {
            "previous": candidate,
            "fault": rejected.key,
            "selected": state["selected"],
        }
        if rejected not in checked:
            checked.append(rejected)
        if len(stages) > 1 and candidate == previous:
            break
        previous = candidate
    return stages


def run(with_model=False, live=False):
    natural, snapshot = load_cases()
    controlled = [test for case in natural for test in counterfactuals(case)]
    all_cases = natural + controlled
    calibration = [case for case in all_cases if case.split == "calibration"]
    groups = {
        f"{split}/{origin}": [
            case
            for case in (natural if origin == "natural" else controlled)
            if case.split == split
        ]
        for split in SPLITS
        for origin in ("natural", "controlled")
    }
    methods = {
        "companyfacts_only": lambda _: (),
        "first_plausible_value": lambda c: selector(c, ())[:1],
        "find_matching_value": lambda c: tuple(
            p for p in selector(c, ()) if amount(c, p) == c.difference
        )[:1],
        "exact_quarter": lambda c: selector(c, {"end", "duration"}),
        "all_guards": lambda c: selector(c, FIELDS),
    }
    diagnostics = {}
    for mode in ("fixed", "active"):
        plans, observations = select_plan(calibration, 4, mode == "active")
        methods[mode] = lambda c, rules=plans: consensus(c, rules)
        diagnostics[mode] = {
            "observations": observations,
            "remaining": sorted(sorted(plan) for plan in plans),
        }
    if with_model:
        from campus_api import Campus, FLASH
        from scope_experiment import FlashBank

        campus = Campus(FLASH) if live else None
        bank = FlashBank(
            campus,
            cache_path=RESPONSES,
            label="sec_exhibit_evolution",
            ordinary_limit=260,
        )
        # The same frozen calibration examples feed both model conditions.
        healthy = [
            case for case in natural if case.split == "calibration" and case.witnesses
        ][:2]
        extras = [
            case
            for case in calibration
            if case.key in diagnostics["active"]["observations"]
        ]
        initial, key = response_plan(bank, healthy)
        revised, key2 = response_plan(
            bank,
            healthy + [case for case in extras if case not in healthy],
            {"guards": sorted(initial) if initial is not None else None},
        )
        for name, rule, response in (
            ("model_initial", initial, key),
            ("model_revised", revised, key2),
        ):
            methods[name] = (
                lambda c, plan=rule: selector(c, plan) if plan is not None else ()
            )
            diagnostics[name] = {
                "plan": sorted(rule) if rule is not None else None,
                "response": response,
            }
        literal_bank = FlashBank(
            campus,
            cache_path=RESPONSES,
            label="sec_exhibit_evolution",
            ordinary_limit=500,
        )
        for stage, (rule, response, seen) in enumerate(
            iterate_literal_model(
                literal_bank,
                healthy + [case for case in extras if case not in healthy],
                calibration,
            )
        ):
            name = f"generated_selectors_{stage}"
            methods[name] = lambda c, plan=rule: literal_selector(c, plan)
            methods[name + "_bound_period"] = lambda c, plan=rule: literal_selector(
                c, plan, bind_period=True
            )
            diagnostics[name] = {
                "plan": rule,
                "response": response,
                "observations": seen,
            }

    artifact = {
        "source_card_sha256": snapshot,
        "issuers": {
            split: sorted({case.issuer for case in natural if case.split == split})
            for split in SPLITS
        },
        "scores": {
            name: {group: evaluate(rows, policy) for group, rows in groups.items()}
            for name, policy in methods.items()
        },
        "plans": diagnostics,
        "uniform_label_subsets": uniform_labels(
            calibration, groups["heldout/natural"] + groups["heldout/controlled"]
        ),
        "source_cases": {
            case.key: {
                "url": case.url,
                "claim": case.claim,
                "quarter_end": case.end,
                "target_usd_millions": case.difference,
                "witnesses": sorted(case.witnesses),
            }
            for case in natural
        },
    }
    OUT.write_text(json.dumps(artifact, indent=2, sort_keys=True) + "\n")
    print(
        f"Evaluated {len(natural)} native exhibit requests and {len(controlled)} edited excerpts."
    )
    return artifact


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--no-model", action="store_true")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--case")
    args = parser.parse_args()
    if args.list or args.case:
        native, _ = load_cases()
        cases = {case.key: case for case in native}
        cases.update(
            (test.key, test) for case in native for test in counterfactuals(case)
        )
        if args.case is None:
            print(json.dumps(sorted(cases)))
        elif args.case not in cases:
            parser.error("unknown case")
        else:
            case = cases[args.case]
            print(json.dumps(case.observation()), flush=True)
            try:
                action = json.loads(input())
            except (ValueError, EOFError):
                parser.error("expected a JSON selector")
            guards = compile_guards(action)
            literal = compile_literals(action)
            if guards is not None:
                selected = selector(case, guards)
            elif literal is not None:
                selected = literal_selector(case, literal)
            else:
                parser.error("expected guard names or a literal selector")
            print(json.dumps(score(case, selected), sort_keys=True))
    else:
        run(
            with_model=not args.no_model and (args.live or RESPONSES.exists()),
            live=args.live,
        )
