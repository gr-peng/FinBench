"""Restricted programs for choosing a paid successor-contract notice at a live fork."""

from dataclasses import dataclass
from functools import cache
import json

from vintage_fork_proposal import DEFINITIONS


NOTICES = {
    "next_snapshot": "whether the successor release offers the cheap snapshot",
    "prolonged_outage": "whether snapshots stay unavailable through all remaining releases",
}
TAPES = ("cheap", "outage", "prolonged")


def signal(tape, name):
    expected = {"next_snapshot": "cheap", "prolonged_outage": "prolonged"}
    return int(tape == expected[name])


@dataclass
class Desk:
    tape: str
    fee: int
    invert: bool = False
    noticed: str | None = None
    paid: int = 0

    def buy(self, name):
        if self.noticed is not None or name not in NOTICES or self.tape not in TAPES:
            raise ValueError("Only one applicable named receipt may be purchased")
        self.noticed = name
        self.paid = self.fee
        return signal(self.tape, name) ^ int(self.invert)


def leaf(program, observed):
    while isinstance(program, dict) and "field" in program:
        program = program["le"] if observed[program["field"]] <= program["cutoff"] else program["gt"]
    return program


def decision(program, observed, desk, force=False):
    action = leaf(program, observed)
    if isinstance(action, int):
        if force:
            desk.buy("next_snapshot")
        return action
    return action["one"] if desk.buy(action["notice"]) else action["zero"]


def parse(program, depth=2):
    if type(program) is int and program in (0, 1):
        return program
    if not isinstance(program, dict):
        raise ValueError("A terminal program must be an action or a notice choice")
    if set(program) == {"notice", "zero", "one"}:
        if (not isinstance(program["notice"], str) or program["notice"] not in NOTICES or
                any(type(program[x]) is not int or program[x] not in (0, 1) for x in ("zero", "one"))):
            raise ValueError("Invalid query or terminal action")
        return program
    if (not depth or set(program) != {"field", "cutoff", "le", "gt"} or
            not isinstance(program["field"], str) or program["field"] not in DEFINITIONS or
            type(program["cutoff"]) is not int):
        raise ValueError("Splits must use live fields with an integer threshold and depth at most two")
    return {**program, "le": parse(program["le"], depth - 1), "gt": parse(program["gt"], depth - 1)}


def parse_response(raw):
    text = (raw or "").strip()
    if text.startswith("```json\n") and text.endswith("```"):
        text = text[8:-3].strip()
    try:
        result = json.loads(text)
    except (ValueError, TypeError):
        return {}, 1
    if not isinstance(result, dict) or set(result) != {"candidates"} or not isinstance(result["candidates"], list) or len(result["candidates"]) != 3:
        return {}, 1
    parsed, rejected = {}, 0
    for i, program in enumerate(result["candidates"]):
        try:
            parsed[f"p{i}"] = parse(program)
        except ValueError:
            rejected += 1
    return parsed, rejected


def paid_cost(program, row, fee):
    desk = Desk(row["tape"], fee)
    return decision(program, row["fields"], desk) * row["delta"] + desk.paid


def leaves(queries):
    yield 0
    yield 1
    for notice in queries:
        yield {"notice": notice, "zero": 0, "one": 1}
        yield {"notice": notice, "zero": 1, "one": 0}


def empirical_fit(rows, depth, queries, fee, require_no_harm=False):
    terminals = list(leaves(queries))
    table = tuple(tuple(paid_cost(program, row, fee) for row in rows) for program in terminals)

    @cache
    def solve(ids, capacity):
        feasible = (i for i in range(len(terminals))
                    if not require_no_harm or all(table[i][j] <= 0 for j in ids))
        i = min(feasible, key=lambda c: (sum(table[c][j] for j in ids), c))
        best = (sum(table[i][j] for j in ids), 0, terminals[i])
        if capacity == 0:
            return best
        for field in DEFINITIONS:
            values = sorted({rows[j]["fields"][field] for j in ids})
            for k in values[:-1]:
                lhs = tuple(j for j in ids if rows[j]["fields"][field] <= k)
                rhs = tuple(j for j in ids if rows[j]["fields"][field] > k)
                if min(len(lhs), len(rhs)) < 3:
                    continue
                cost_l, count_l, left = solve(lhs, capacity - 1)
                cost_r, count_r, right = solve(rhs, capacity - 1)
                rank = cost_l + cost_r, count_l + count_r + 1
                if rank < best[:2]:
                    best = (*rank, {"field": field, "cutoff": k, "le": left, "gt": right})
        return best

    return solve(tuple(range(len(rows))), depth)[2]
