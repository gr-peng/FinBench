"""Synthesize a sound one-slot reader using order types, then execute the exported SQL."""

from contextlib import closing
from itertools import product
import operator
import sqlite3

import market_origin_memory as mem

PROTOCOL = mem.data.origin.data.BASE / "origin_synthesis_protocol.json"
OUT = mem.RESULTS / "origin_synthesized_reader.json"
CMP = {
    "<": operator.lt,
    "<=": operator.le,
    "=": operator.eq,
    ">=": operator.ge,
    ">": operator.gt,
}


GOLD = ((0, 1), (0, 2), (1, 2))


def histories(n=6, edges=GOLD):
    obs = {}
    worlds = 0
    for times in product(range(n), repeat=3):
        if not all(times[i] <= times[j] for i, j in edges):
            continue
        r, b, first = times
        for last, q, kind, oldkind in product(range(n), range(n), (0, 1), (0, 1)):
            truth = int((r if kind else b) >= q)
            stamp = r if oldkind else b
            for form, v in ((0, 0), (1, int(stamp >= last)), (2, b), (3, r)):
                state = (
                    kind,
                    q,
                    first,
                    form,
                    v,
                    oldkind if form else 0,
                    last if form else 0,
                )
                obs[state] = obs.get(state, 0) | (1 << truth)
                worlds += 1
    return worlds, obs


def build_rules(states, evidence):
    size = len(states)
    universe = (1 << size) - 1

    def mask(flags):
        # Pack little-endian bits with linear allocation once for each atomic predicate.
        packed = bytearray((size + 7) // 8)
        for i, on in enumerate(flags):
            if on:
                packed[i // 8] |= 1 << (i % 8)
        return int.from_bytes(packed, "little")

    possible = {action: mask(x == 1 << action for x in evidence) for action in (0, 1)}

    def by_field(idx, values, label):
        return [("", universe)] + [
            (f":{label}={v}", mask(s[idx] == v for s in states)) for v in values
        ]

    forms = by_field(3, range(4), "form")
    kinds = by_field(0, (0, 1), "kind")
    oldkinds = by_field(5, (0, 1), "oldkind")
    oldkinds.extend(
        [
            (f":oldkind{op}:kind", mask((s[0] == s[5]) == same for s in states))
            for op, same in (("=", True), ("!=", False))
        ]
    )
    bits = by_field(4, (0, 1), "v")
    comparisons = []
    for idx, name in ((None, "0"), (2, ":first"), (4, ":v"), (6, ":oldq")):
        for token, cmp in CMP.items():
            matched = mask(cmp(s[1], 0 if idx is None else s[idx]) for s in states)
            comparisons.append((name, f":q{token}{name}", matched))
    candidates = {}
    enumerated = 0
    for form, kind, oldkind, bit in product(forms, kinds, oldkinds, bits):
        if bit[0] and form[0] != ":form=1":
            continue
        context = form[1] & kind[1] & oldkind[1] & bit[1]
        if not context:
            continue
        for rhs, comparison, pred in comparisons:
            if rhs == ":v" and form[0] not in (":form=2", ":form=3"):
                continue
            covered = context & pred
            if not covered:
                continue
            enumerated += 1
            expr = " AND ".join(
                x for x in (form[0], kind[0], oldkind[0], bit[0], comparison) if x
            )
            for act in (0, 1):
                if not covered & ~possible[act]:
                    k = (act, covered)
                    if k not in candidates or (len(expr), expr) < (
                        len(candidates[k]),
                        candidates[k],
                    ):
                        candidates[k] = expr
    remaining = possible[0] | possible[1]
    rules = []
    while remaining:
        choices = [
            ((covered & remaining).bit_count(), len(expr), expr, act, covered)
            for (act, covered), expr in candidates.items()
        ]
        count, _, expression, act, taken = min(
            choices, key=lambda x: (-x[0], x[1], x[2], x[3])
        )
        if not count:
            raise ValueError("Grammar cannot cover determinate histories")
        rules.append(dict(when=expression, action=act, new_states=count))
        remaining &= ~taken
    return rules, dict(
        nonempty_candidates=enumerated,
        unique_sound_covers=len(candidates),
        determinate_old=possible[0].bit_count(),
        determinate_fresh=possible[1].bit_count(),
        ambiguous=size - (possible[0] | possible[1]).bit_count(),
    )


def synthesize(edges, *, compare_manual=False):
    worlds, table = histories(edges=edges)
    states = sorted(table)
    rules, stats = build_rules(states, [table[s] for s in states])
    sql = (
        "CASE "
        + " ".join(f"WHEN {r['when']} THEN {r['action']}" for r in rules)
        + " ELSE 2 END"
    )
    with closing(sqlite3.connect(":memory:")) as db:
        _, choose, error = mem.compile_program(db, {"write": "physical", "read": sql})
        if error:
            raise ValueError(error)
        for state in states:
            k, q, first, form, v, oldk, oldq = state
            f = mem.public(
                max(first, q, oldq),
                q,
                k,
                first,
                (form, v, oldk, oldq, max(first, oldq)),
            )
            expected = {1: 0, 2: 1, 3: 2}[table[state]]
            if choose(f) != expected or (
                compare_manual and mem.certificate(f) != expected
            ):
                raise ValueError(
                    "Exported SQL or manual bounds disagree with a compatible-world set"
                )
    return dict(
        sql=sql,
        rules=rules,
        rank_world_enumerations=worlds,
        unique_public_states=len(states),
        stats=stats,
    )


def run():
    record = synthesize(GOLD, compare_manual=True)
    record["protocol_sha256"] = mem.data.files.sha(PROTOCOL.read_bytes())
    mem.data.files.save(OUT, record)
    print(
        "Verified executable proof reader",
        len(record["rules"]),
        record["unique_public_states"],
        record["stats"],
        flush=True,
    )


def submissions():
    run = mem.data.files.load(OUT)
    if run["protocol_sha256"] != mem.data.files.sha(PROTOCOL.read_bytes()):
        raise ValueError("Changed reader synthesis specification")
    return {
        "synth/" + w: {"write": w, "read": run["sql"]}
        for w in ("bit", "physical", "root", "caller")
    }


if __name__ == "__main__":
    run()
