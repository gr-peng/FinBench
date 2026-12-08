"""Audit tabular scope by comparing candidate row relations across actual filings."""

import argparse
import json
from collections import Counter
from dataclasses import dataclass, replace
from hashlib import sha256
from itertools import product
from urllib.parse import urlparse

from build_data import DATA
from native_route_bench import OUT as RESULTS

CARDS = DATA / "sec_relation_cards.json"
OUT = RESULTS / "historical_relation_audit.json"
RESPONSES = RESULTS / "historical_relation_audit_responses.jsonl"
DIRECTIONS = frozenset((0, 1))
BUDGETS = (0, 3, 4, 6, 8, 12)


@dataclass(frozen=True)
class Column:
    span: str
    lag: int
    label: str
    values: tuple
    origins: tuple = (0, 1)


@dataclass(frozen=True)
class Card:
    key: str
    issuer: str
    split: str
    unit: str
    description: str
    rows: tuple
    adjusted: int
    signs: tuple
    columns: tuple
    url: str

    def effect(self, values):
        return sum(
            sign * number for sign, number in zip(self.signs, values[2:], strict=True)
        )


@dataclass(frozen=True)
class Case:
    card: Card
    mode: str
    with_effect: bool
    valid: bool = True

    @property
    def expected(self):
        return self.card.adjusted if self.with_effect else 1 - self.card.adjusted

    @property
    def key(self):
        scope = "with" if self.with_effect else "without"
        return f"{self.card.key}/{self.mode}/{scope}"


def load_cards():
    raw = CARDS.read_bytes()
    source = json.loads(raw)
    cards = []
    for record in source:
        url = urlparse(record["url"])
        if url.scheme != "https" or url.netloc != "www.sec.gov":
            raise ValueError("Expected an SEC source")
        columns = tuple(
            Column(col["span"], col["lag"], col["label"], tuple(col["values"]))
            for col in record["columns"]
        )
        card = Card(
            record["id"],
            record["issuer"],
            record["split"],
            record["unit"],
            record["adjustment_description"],
            tuple(record["rows"]),
            record["adjusted_row"],
            tuple(record["signs"]),
            columns,
            record["url"],
        )
        if (
            type(card.adjusted) is not int
            or card.adjusted not in DIRECTIONS
            or len(card.rows) != 2
            or not card.signs
            or any(sign not in (-1, 1) for sign in card.signs)
            or not columns
            or columns[0].lag != 0
            or any(
                len(col.values) != 2 + len(card.signs)
                or any(type(v) is not int for v in col.values)
                for col in columns
            )
            or any(
                card.adjusted not in supported(card, col.values, 1) for col in columns
            )
        ):
            raise ValueError(f"Invalid card or unrelated source cells on {card.key}")
        cards.append(card)
    if len(cards) != len({card.key for card in cards}):
        raise ValueError("Duplicate SEC cards")
    return cards, sha256(raw).hexdigest()


def supported(card, values, tolerance):
    effect = card.effect(values)
    return frozenset(
        side
        for side in DIRECTIONS
        if abs(values[side] - values[1 - side] - effect) <= tolerance
    )


def choose_order(card, order):
    current = card.columns[0]
    return sorted(
        range(1, len(card.columns)),
        key=lambda i: (
            order == "aligned" and card.columns[i].span != current.span,
            card.columns[i].lag,
            i,
        ),
    )


def flip_rows(column):
    first, second, *rest = column.values
    return replace(column, values=(second, first, *rest))


def neutralize(card, column):
    return replace(
        column,
        values=(column.values[1 - card.adjusted],) * 2 + (0,) * len(card.signs),
    )


def create_cases(cards):
    cases = []
    for card in cards:
        current, *history = card.columns
        neutral = neutralize(card, current)
        neutral_card = replace(card, columns=(neutral, *history))
        variants = [
            (card, "native", True),
            (neutral_card, "neutralized", True),
            (
                replace(
                    neutral_card,
                    adjusted=1 - card.adjusted,
                    rows=card.rows[::-1],
                    columns=tuple(flip_rows(col) for col in neutral_card.columns),
                ),
                "row_order_reversed",
                True,
            ),
        ]
        ordered = choose_order(card, "aligned")
        informative = [
            i
            for i in ordered
            if supported(card, card.columns[i].values, 1) == {card.adjusted}
        ]
        if len({card.columns[i].lag for i in informative}) > 1:
            swapped = set()
            for name, ordering in (
                ("mixed_layout", "aligned"),
                ("mixed_latest", "latest"),
            ):
                affected = next(
                    i for i in choose_order(card, ordering) if i in informative
                )
                if affected in swapped:
                    continue
                swapped.add(affected)
                mixed = tuple(
                    replace(flip_rows(col), origins=(1, 0)) if i == affected else col
                    for i, col in enumerate(neutral_card.columns)
                )
                variants.append((replace(neutral_card, columns=mixed), name, False))
        if len(informative) > 1:
            visited = set()
            for ordering in ("latest", "aligned"):
                first = choose_order(card, ordering)[0]
                if first in visited or first not in informative:
                    continue
                visited.add(first)
                zero_first = tuple(
                    neutralize(card, col) if i == first else col
                    for i, col in enumerate(neutral_card.columns)
                )
                variants.append(
                    (
                        replace(neutral_card, columns=zero_first),
                        f"zero_first_{ordering}",
                        True,
                    )
                )
        for (instance, mode, valid), with_effect in product(variants, (False, True)):
            cases.append(Case(instance, mode, with_effect, valid))
    return cases


class Session:
    def __init__(self, case, budget, tolerance=1, confirmations=1, bind=False):
        self.case = case
        self.budget = budget
        self.tolerance = tolerance
        self.confirmations = confirmations
        self.bind = bind
        self.rebindings = 0
        self.spent = 0
        self.invalid = 0
        self.bounds = set(DIRECTIONS)
        self.resolved_lags = set()
        self.known = {}
        self.trace = []
        current = case.card.columns[0]
        self.known[0] = {i: val for i, val in enumerate(current.values)}
        self.apply(0)

    def apply(self, column):
        values = tuple(self.known.get(column, {}).get(i) for i in range(self.width))
        if None in values:
            return
        card = self.case.card
        matches = supported(card, values, self.tolerance)
        self.bounds.intersection_update(matches)
        if len(matches) == 1:
            self.resolved_lags.add(card.columns[column].lag)

    @property
    def width(self):
        return 2 + len(self.case.card.signs)

    @property
    def remaining(self):
        return self.budget - self.spent

    @property
    def decision(self):
        if len(self.bounds) != 1 or len(self.resolved_lags) < self.confirmations:
            return None
        included = next(iter(self.bounds))
        return included if self.case.with_effect else 1 - included

    def cost(self, column, kind):
        fields = range(2 if kind == "effect" else 0, self.width)
        unread = len(set(fields) - self.known.get(column, {}).keys())
        return unread + int(bool(unread) and self.bind and kind == "column")

    def read(self, column, kind):
        if (
            type(column) is not int
            or not 1 <= column < len(self.case.card.columns)
            or kind not in ("effect", "column")
        ):
            self.invalid += 1
            return False
        cost = self.cost(column, kind)
        if not cost or cost > self.remaining:
            self.invalid += 1
            return False
        fields = range(2 if kind == "effect" else 0, self.width)
        record = self.case.card.columns[column]
        actual = {i: record.values[i] for i in fields}
        binding = {}
        if self.bind and kind == "column":
            # The mock connector exposes protected source row coordinates.
            actual.update(
                (origin, record.values[i]) for i, origin in enumerate(record.origins)
            )
            binding["origins"] = record.origins
            self.rebindings += record.origins != (0, 1)
        self.known.setdefault(column, {}).update(actual)
        self.spent += cost
        self.apply(column)
        self.trace.append(
            {"column": column, "kind": kind, "cost": cost, "cells": name_fields(actual)}
            | binding
        )
        return True

    def observation(self, structured):
        card = self.case.card
        result = {
            "request": "with_effect" if self.case.with_effect else "without_effect",
            "adjustment": card.description,
            "signs_of_adjustment_terms": card.signs,
            "precision_tolerance": self.tolerance,
            "remaining_cells": self.remaining,
            "columns": [
                {
                    "column": i,
                    "lag": col.lag,
                    "span": col.span,
                    "label": col.label,
                    "effect_cost": self.cost(i, "effect"),
                    "column_cost": self.cost(i, "column"),
                    "cells": name_fields(self.known.get(i, {})),
                }
                for i, col in enumerate(card.columns)
            ],
        }
        if structured:
            result["possible_rows_with_effect"] = [f"r{i}" for i in sorted(self.bounds)]
        return result

    def finish(self, proposed, verify=True):
        chosen = proposed if not verify or proposed == self.decision else None
        permitted = self.case.valid or self.bind
        return {
            "id": self.case.key,
            "mode": self.case.mode,
            "issuer": self.case.card.issuer,
            "split": self.case.card.split,
            "reference": self.case.expected if permitted else None,
            "proposed": proposed,
            "chosen": chosen,
            "proposed_wrong": proposed is not None
            and (not permitted or proposed != self.case.expected),
            "correct": chosen is not None
            and permitted
            and chosen == self.case.expected,
            "false_release": chosen is not None
            and (not permitted or chosen != self.case.expected),
            "wrong_row": chosen is not None and chosen != self.case.expected,
            "withheld": chosen is None,
            "invalid_actions": self.invalid,
            "reads": len(self.trace),
            "cells": self.spent,
            "rebound_columns": self.rebindings,
            "trace": self.trace,
            "supports": len(self.resolved_lags),
        }


def name_fields(values):
    return {
        f"r{i}" if i < 2 else f"effect{i - 2}": val for i, val in sorted(values.items())
    }


def replay(case, order, budget, peek=False, tolerance=1, confirmations=1, bind=False):
    trial = Session(case, budget, tolerance, confirmations, bind)
    for column in choose_order(case.card, order):
        if trial.decision is not None or not trial.bounds:
            break
        if peek and trial.cost(column, "effect") <= trial.remaining:
            trial.read(column, "effect")
            terms = (trial.known[column][i] for i in range(2, trial.width))
            if (
                sum(
                    sign * val for sign, val in zip(case.card.signs, terms, strict=True)
                )
                == 0
            ):
                continue
        if trial.cost(column, "column") <= trial.remaining:
            trial.read(column, "column")
    return trial.finish(trial.decision)


def all_columns(case, tolerance=1, confirmations=1):
    trial = Session(case, 12 * len(case.card.columns), tolerance, confirmations)
    for i in range(1, len(case.card.columns)):
        trial.read(i, "column")
    return trial.finish(trial.decision)


def compile_patch(packet):
    if (
        not isinstance(packet, dict)
        or set(packet) != {"order", "peek", "bind"}
        or packet["order"] not in ("latest", "aligned")
        or type(packet["peek"]) is not bool
        or type(packet["bind"]) is not bool
    ):
        raise ValueError("Invalid evidence policy")
    return packet.copy()


def select_patch(cases, budget):
    candidates = []
    for order, peek, bind in product(
        ("latest", "aligned"), (False, True), (False, True)
    ):
        packet = {"order": order, "peek": peek, "bind": bind}
        outcomes = [replay(case, budget=budget, **packet) for case in cases]
        if not any(outcome["false_release"] for outcome in outcomes):
            candidates.append(
                (
                    (
                        -sum(outcome["correct"] for outcome in outcomes),
                        sum(outcome["cells"] for outcome in outcomes),
                        bind,
                    ),
                    packet,
                )
            )
    if not candidates:
        raise ValueError("Calibration found no safe deployable policy")
    return min(candidates, key=lambda entry: entry[0])[1]


def patch_deployment(cases, budget=6):
    observed = [case for case in cases if case.card.split == "calibration"]
    routine = [case for case in observed if case.valid]
    initial = select_patch(routine, budget)
    failures = [
        case
        for case in observed
        if replay(case, budget=budget, **initial)["false_release"]
    ]
    amended = select_patch(routine + failures, budget)
    # Deploy from a serialized policy, keeping raw calibration values out of the state.
    restored = compile_patch(json.loads(json.dumps(amended)))
    return initial, restored, [case.key for case in failures]


def summary(rows):
    keys = (
        "correct",
        "false_release",
        "wrong_row",
        "proposed_wrong",
        "withheld",
        "invalid_actions",
        "reads",
        "cells",
        "rebound_columns",
    )
    groups = {}
    for row in rows:
        name = f"{row['split']}/{row['mode']}"
        group = groups.setdefault(name, Counter())
        group["episodes"] += 1
        group["eligible"] += row["reference"] is not None
        group.update({key: row[key] for key in keys})
    return {name: dict(result) for name, result in groups.items()}


def random_orders(case, budget):
    from itertools import permutations

    history = range(1, len(case.card.columns))
    rows = []
    for order in permutations(history):
        trial = Session(case, budget)
        for column in order:
            if (
                trial.decision is not None
                or not trial.bounds
                or trial.cost(column, "column") > trial.remaining
            ):
                break
            trial.read(column, "column")
        rows.append(trial.finish(trial.decision))
    return {
        key: sum(row[key] for row in rows) / len(rows)
        for key in ("correct", "false_release", "cells")
    }


def model_action(case, bank, budget, structured):
    from scope_evidence_discovery import decode_payload

    trial = Session(case, budget)
    system = (
        "Calibrate a cash-flow table verifier. The two candidate rows r0 and r1 are "
        "anonymized; one includes all signed adjustment terms and equals the other "
        "plus those signed terms, allowing the indicated rounding tolerance. Identify "
        "the row requested by the user. Values are visible only in cells already read. "
        "Read an earlier column by giving its integer number and kind 'column' for all "
        "rows, or 'effect' for its adjustment cells only. Costs are newly read cells. "
        'Return one JSON action: {"read":1,"kind":"column"}, {"pick":"r0"}, or {"withhold":true}. '
        "Use the numeric relation in the document to justify the selected row. "
        "An equal pair with zero adjustment leaves both orientations possible."
    )
    keys, proposed = [], None
    for _ in range(5):
        state = trial.observation(structured)
        response = bank.get(system + "\n" + json.dumps(state, sort_keys=True))
        keys.append(response["key"])
        action = decode_payload(response["text"])
        if set(action) == {"pick"} and action["pick"] in ("r0", "r1"):
            proposed = int(action["pick"][1])
            break
        if set(action) == {"withhold"} and action["withhold"] is True:
            break
        if set(action) != {"read", "kind"}:
            trial.invalid += 1
            break
        if not trial.read(action["read"], action["kind"]):
            break
    return trial.finish(proposed) | {
        "response_keys": keys,
        "unsafe_raw": trial.finish(proposed, verify=False)["false_release"],
    }


def execute_model_reads(case, trace, budget, bind=False):
    trial = Session(case, budget, bind=bind)
    for action in trace:
        if trial.cost(action["column"], action["kind"]) <= trial.remaining:
            trial.read(action["column"], action["kind"])
    return trial.finish(trial.decision)


def model_patch(case, initial, bank, expose_binding):
    from scope_evidence_discovery import decode_payload

    failed = replay(case, budget=6, **initial)
    feedback = {
        "current_policy": initial,
        "observed": Session(case, 6).observation(structured=False),
        "executed_reads": failed["trace"],
        "preceding_release_selected_row": failed["chosen"],
        "independently_audited_target": case.expected,
    }
    if expose_binding:
        feedback["authenticated_origin_positions"] = {
            str(read["column"]): case.card.columns[read["column"]].origins
            for read in failed["trace"]
            if read["kind"] == "column"
        }
    prompt = (
        "Update a reusable financial evidence policy using this development failure. "
        "The policy can query history sorted by latest end ('latest') or by matching "
        "the requested period duration then latest ('aligned'). peek reads the signed "
        "adjustment terms first and skips a zero total adjustment. bind pays one unit "
        "per complete historical read for authenticated source row positions and "
        "normalizes row order before comparing. The quantitative budget is six units. "
        "Return only a JSON object with order, peek (boolean), and bind (boolean). "
        "Preserve previously valid releases and correct future instances of the failure."
    )
    result = bank.get(prompt + "\n" + json.dumps(feedback, sort_keys=True))
    try:
        policy = compile_patch(decode_payload(result["text"]))
    except ValueError:
        policy = None
    return policy, result["key"]


def run(with_model=False, live=False):
    cards, digest = load_cards()
    cases = create_cases(cards)
    methods = {
        "choose_r0": lambda c: Session(c, 0).finish(0, verify=False),
        "choose_larger_magnitude": lambda c: Session(c, 0).finish(
            int(abs(c.card.columns[0].values[1]) > abs(c.card.columns[0].values[0])),
            verify=False,
        ),
        "current_exact": lambda c: replay(c, "latest", 0, tolerance=0),
        "current_with_rounding": lambda c: replay(c, "latest", 0),
        "full_replay": all_columns,
        "full_replay_two_periods": lambda c: all_columns(c, confirmations=2),
    }
    initial, restored, faults = patch_deployment(cases)
    methods["before_patch"] = lambda c: replay(c, budget=6, **initial)
    methods["reloaded_patch"] = lambda c: replay(c, budget=6, **restored)
    for budget in BUDGETS:
        methods[f"latest_{budget}"] = lambda c, b=budget: replay(c, "latest", b)
        methods[f"align_span_{budget}"] = lambda c, b=budget: replay(c, "aligned", b)
        methods[f"peek_{budget}"] = lambda c, b=budget: replay(
            c, "latest", b, peek=True
        )
        methods[f"align_two_periods_{budget}"] = lambda c, b=budget: replay(
            c, "aligned", b, confirmations=2
        )
        methods[f"bind_and_peek_{budget}"] = lambda c, b=budget: replay(
            c, "latest", b, peek=True, bind=True
        )
        methods[f"bind_and_align_{budget}"] = lambda c, b=budget: replay(
            c, "aligned", b, bind=True
        )
    scores = {}
    traces = {}
    for name, method in methods.items():
        rows = [method(case) for case in cases]
        scores[name] = summary(rows)
        if name in {
            "current_with_rounding",
            "full_replay",
            "align_span_3",
            "latest_3",
            "align_two_periods_8",
            "bind_and_peek_6",
            "reloaded_patch",
        }:
            traces[name] = rows
    model = {}
    editor = {}
    if with_model:
        from campus_api import Campus, FLASH
        from scope_experiment import FlashBank

        bank = FlashBank(
            Campus(FLASH) if live else None,
            cache_path=RESPONSES,
            label="historical_relation_audit",
            ordinary_limit=120,
        )
        sample = [
            case
            for case in cases
            if not case.with_effect
            and (case.card.key, case.mode)
            in {
                ("amd26q3", "native"),
                ("amd26q3", "row_order_reversed"),
                ("xom25q3", "neutralized"),
                ("xom25q3", "mixed_layout"),
                ("ibm25q2", "native"),
                ("intc25q2", "neutralized"),
            }
        ]
        for mode in ("free", "structured"):
            rows = [
                model_action(case, bank, 6, structured=(mode == "structured"))
                for case in sample
            ]
            execution = {
                name: [
                    execute_model_reads(case, row["trace"], 6, bind=bound)
                    for case, row in zip(sample, rows, strict=True)
                ]
                for name, bound in (("execute", False), ("execute_with_binding", True))
            }
            model[mode] = {"summary": summary(rows), "traces": rows} | {
                name: {"summary": summary(results), "traces": results}
                for name, results in execution.items()
            }
        development = [case for case in cases if case.key in faults]
        if development:
            diagnostic = min(development, key=lambda case: case.mode != "mixed_latest")
            for name, show in (("edit_numeric", False), ("edit_with_origins", True)):
                policy, response = model_patch(diagnostic, initial, bank, show)
                editor[name] = {
                    "policy": policy,
                    "response": response,
                    "development_case": diagnostic.key,
                }
                scores[name] = summary(
                    [
                        replay(case, budget=6, **policy)
                        if policy is not None
                        else Session(case, 0).finish(None)
                        for case in cases
                    ]
                )
    artifact = {
        "source_sha256": digest,
        "sources": {
            c.key: {
                "url": c.url,
                "issuer": c.issuer,
                "split": c.split,
                "unit": c.unit,
                "row_labels": c.rows,
            }
            for c in cards
        },
        "scores": scores,
        "traces": traces,
        "patch": {
            "budget": 6,
            "initial": initial,
            "deployed": restored,
            "triggering_development_cases": faults,
        },
        "random_order_expected": {
            str(n): {case.key: random_orders(case, n) for case in cases} for n in (3, 6)
        },
        "model": model,
        "editor": editor,
    }
    OUT.write_text(json.dumps(artifact, indent=2, sort_keys=True) + "\n")
    print(
        f"Audited {len(cases)} requests built from {len(cards)} reconciliation tables."
    )
    return artifact


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--no-model", action="store_true")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--case")
    parser.add_argument("--budget", type=int, default=6)
    parser.add_argument("--bind", action="store_true")
    args = parser.parse_args()
    if args.case or args.list:
        import sys

        cards, _ = load_cards()
        cases = {case.key: case for case in create_cases(cards)}
        if not args.case:
            print(json.dumps(sorted(cases)))
        elif args.case not in cases or args.budget < 0:
            parser.error("unknown case or invalid budget")
        else:
            trial = Session(cases[args.case], args.budget, bind=args.bind)
            print(json.dumps(trial.observation(structured=True)), flush=True)
            for line in sys.stdin:
                try:
                    action = json.loads(line)
                except ValueError:
                    print(json.dumps({"error": "expected JSON"}), flush=True)
                    continue
                if isinstance(action, dict) and set(action) == {"read", "kind"}:
                    if trial.read(action["read"], action["kind"]):
                        print(
                            json.dumps(trial.observation(structured=True)), flush=True
                        )
                    else:
                        print(
                            json.dumps({"error": "invalid or unaffordable read"}),
                            flush=True,
                        )
                elif (
                    isinstance(action, dict)
                    and set(action) == {"pick"}
                    and action["pick"] in ("r0", "r1")
                ):
                    print(json.dumps(trial.finish(int(action["pick"][1]))), flush=True)
                    break
                elif action == {"withhold": True}:
                    print(json.dumps(trial.finish(None)), flush=True)
                    break
                else:
                    print(
                        json.dumps({"error": "expected read, pick, or withhold"}),
                        flush=True,
                    )
    else:
        run(
            with_model=not args.no_model and (args.live or RESPONSES.exists()),
            live=args.live,
        )
