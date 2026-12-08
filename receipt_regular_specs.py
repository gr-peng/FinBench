"""Generate and certify finite monitors for financial sign sequences with the campus model."""

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import groupby, product
import json

from notice_scope_evolution import decode
import quantlib_calendar_data as files
import receipt_legacy_migration as legacy

PROTOCOL = legacy.PROTOCOL.parent / "regular_migration_protocol.json"
RESPONSES = legacy.RESPONSES.parent / "receipt_regular_responses.jsonl"
FROZEN = legacy.FROZEN.parent / "receipt_regular_policies.json"
TASKS = {
    "adjacent": (
        "At least once, two consecutive months were both high.",
        "Accept when the historical sequence contains a run of two or more high months.",
    ),
    "recent": (
        "Among the last up to three months, at least two are high. Use all available months if there are fewer than three.",
        "Ignore all but the latest three positions. Raise the flag whenever at least two of the remaining observations exceed the threshold.",
    ),
    "rebound": (
        "A high month immediately followed by a low month immediately followed by a high month has occurred anywhere.",
        "Find one contiguous high, low, high pattern. Once a rebound like this has occurred, the flag stays true.",
    ),
    "regime": (
        "Start with the regime flag off. Scanning months in order, switch it on after any two consecutive high months, off after any two consecutive low months. Other observations leave the regime unchanged. Report the final flag.",
        "A most-recent high-high pair means on and a most-recent low-low pair means off; whichever of these pair endings is later determines the current state. With no such pair, return off.",
    ),
    "two_spells": (
        "There must be two DISTINCT high spells, each lasting at least two consecutive months. A low month must separate the two spells. A single long high spell counts once.",
        "Accept after observing at least two stretches of uninterrupted high months of length at least two, separated by at least one low month. Extra high months in the same stretch do not create another qualifying spell.",
    ),
}


def truth(task, bits):
    if task == "adjacent":
        return any(a and b for a, b in zip(bits, bits[1:]))
    if task == "recent":
        return sum(bits[-3:]) >= 2
    if task == "rebound":
        return any(tuple(bits[i : i + 3]) == (1, 0, 1) for i in range(len(bits) - 2))
    if task == "regime":
        for i in range(len(bits) - 1, 0, -1):
            if bits[i] == bits[i - 1]:
                return bool(bits[i])
        return False
    if task == "two_spells":
        return (
            sum(1 for high, run in groupby(bits) if high and sum(1 for _ in run) >= 2)
            >= 2
        )
    raise ValueError("Unknown financial monitor")


@dataclass(frozen=True)
class Automaton:
    moves: tuple
    accepting: frozenset
    start: int = 0

    def flag(self, bits):
        state = self.start
        for b in bits:
            state = self.moves[state][b]
        return state in self.accepting


def reference(task):
    if task == "adjacent":
        return Automaton(((0, 1), (0, 2), (2, 2)), frozenset({2}))
    if task == "recent":
        return Automaton(
            tuple(tuple(((q << 1) | b) & 7 for b in (0, 1)) for q in range(8)),
            frozenset(q for q in range(8) if q.bit_count() >= 2),
        )
    if task == "rebound":
        return Automaton(((0, 1), (2, 1), (0, 3), (3, 3)), frozenset({3}))
    if task == "regime":
        return Automaton(((1, 2), (1, 2), (1, 4), (1, 4), (3, 4)), frozenset({3, 4}))
    if task == "two_spells":
        return Automaton(
            ((0, 1), (0, 2), (3, 2), (3, 4), (3, 5), (5, 5)), frozenset({5})
        )
    raise ValueError("No reference automaton")


def parse(obj):
    if not isinstance(obj, dict):
        raise ValueError("Expected an automaton object")
    moves, accepting, start = (
        obj.get("transitions"),
        obj.get("accepting"),
        obj.get("start"),
    )
    if not isinstance(moves, list) or not 1 <= len(moves) <= 32:
        raise ValueError("Expected one to 32 transition rows")

    def valid(s):
        return type(s) is int and 0 <= s < len(moves)

    if (
        not valid(start)
        or not isinstance(accepting, list)
        or not all(map(valid, accepting))
    ):
        raise ValueError("Invalid start or accepting state")
    if not all(
        isinstance(r, list) and len(r) == 2 and all(map(valid, r)) for r in moves
    ):
        raise ValueError("Each state needs two valid destination indices")
    return Automaton(tuple(map(tuple, moves)), frozenset(accepting), start)


def witness(machine, target):
    todo = deque([(machine.start, target.start, ())])
    seen = {(machine.start, target.start)}
    while todo:
        a, b, word = todo.popleft()
        if (a in machine.accepting) != (b in target.accepting):
            return word
        for sign in (0, 1):
            dest = machine.moves[a][sign], target.moves[b][sign]
            if dest not in seen:
                seen.add(dest)
                todo.append((*dest, word + (sign,)))
    return None


def agreeing_word(machine, target, length):
    frontier = {(machine.start, target.start): ()}
    for _ in range(length):
        following = {}
        for (a, b), w in frontier.items():
            for sign in (0, 1):
                dest = machine.moves[a][sign], target.moves[b][sign]
                following.setdefault(dest, w + (sign,))
        frontier = following
    return next(
        (
            w
            for (a, b), w in frontier.items()
            if (a in machine.accepting) == (b in target.accepting)
        ),
        None,
    )


def feedback(obj, task):
    target = reference(task)
    try:
        machine = parse(obj)
    except ValueError as e:
        return dict(error=str(e)), dict(input=[0], label=truth(task, (0,)))
    failure = witness(machine, target)
    if failure is None:
        return dict(verified_equivalent=True), dict(input=[0], label=truth(task, (0,)))
    control = None
    for n in dict.fromkeys((len(failure), *range(11))):
        control = agreeing_word(machine, target, n)
        if control is not None:
            break
    item = (
        dict(
            input=list(control),
            label=target.flag(control),
            length_matched=len(control) == len(failure),
        )
        if control is not None
        else dict(no_agreeing_example_available=True)
    )
    return dict(
        input=list(failure),
        label=target.flag(failure),
        proposal_flag=machine.flag(failure),
    ), item


def freeze(live=False):
    from campus_api import Campus, FLASH
    from scope_experiment import FlashBank

    bank = FlashBank(
        Campus(FLASH, flash_output_cap=1200) if live else None,
        cache_path=RESPONSES,
        ordinary_limit=1200,
        label="receipt_regular_monitors",
    )

    def train(spec):
        task, variant = spec
        prompt = (
            "Construct a deterministic finite automaton for a financial alert over monthly threshold signs. "
            "Input uses 0 for low and 1 for high, oldest month first. Each finite input, including an empty input, "
            "ends immediately after its last sign. Specification: "
            + TASKS[task][variant]
            + " Return a single JSON "
            "object with start (integer initial state), accepting (list of accepting state indices), transitions "
            "(an array indexed by states 0 through N-1; each row is [destination on 0,destination on 1]). "
            "At most 32 states. No commentary, names, missing rows or end-of-input symbol."
        )

        def submit(text):
            row = bank.get(text)
            obj = decode(row)
            keep = {k: obj.get(k) for k in ("start", "accepting", "transitions")}
            proof, _ = feedback(keep, task)
            return dict(
                source=keep,
                equivalent=proof.get("verified_equivalent", False),
                witness=proof,
                key=row["key"],
                usage=row["usage"],
                finish_reason=row["finish_reason"],
            )

        initial = submit(prompt)
        evidence, control = feedback(initial["source"], task)
        review = (
            prompt
            + "\nYour preceding proposal: "
            + json.dumps(initial["source"], sort_keys=True)
            + ". Review and resubmit a complete automaton."
        )
        return f"{task}/{variant}", dict(
            initial=initial,
            blind=submit(review),
            verified=submit(
                review + "\nVerifier feedback: " + json.dumps(evidence, sort_keys=True)
            ),
            control=submit(
                review + "\nVerified example: " + json.dumps(control, sort_keys=True)
            ),
            control_evidence=control,
        )

    with ThreadPoolExecutor(max_workers=3 if live else 1) as pool:
        policies = dict(pool.map(train, product(TASKS, range(2))))
    files.save(
        FROZEN,
        dict(programs=policies, protocol_sha256=files.sha(PROTOCOL.read_bytes())),
    )
    print(
        "Language-equivalent financial monitors",
        {
            k: sum(r[k]["equivalent"] for r in policies.values())
            for k in ("initial", "blind", "verified", "control")
        },
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--live-campus", action="store_true")
    args = parser.parse_args()
    freeze(args.live_campus) if args.live_campus or args.freeze else parser.print_help()
