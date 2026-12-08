"""Evaluate a one-call choice of harness representation on predeclared new alert semantics."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import groupby, product
import json

from notice_scope_evolution import decode
import quantlib_calendar_data as files
import receipt_financial_labels as observed
import receipt_financial_recurrence as reducers
import receipt_financial_regeneration as previous
import receipt_legacy_data as data
import receipt_legacy_scaling as scaling
import receipt_regular_bench as bench
import receipt_regular_specs as spec

PROTOCOL = spec.PROTOCOL.parent / "financial_format_transfer_protocol.json"
RESPONSES = spec.RESPONSES.parent / "receipt_format_transfer_responses.jsonl"
FROZEN = spec.FROZEN.parent / "receipt_format_transfer_policies.json"
OUT = spec.FROZEN.parent / "receipt_format_transfer_benchmark.json"
ARMS = ("dfa", "regex", "reducer", "choose", "choose_with_history")
TASKS = {
    "one_spell": (
        "Exactly one distinct nonempty stretch of consecutive high months has occurred so far. A stretch at the start counts.",
        "There must be one and only one block of 1s separated from any other block by 0s. A solitary 1 counts as a block; a history with no 1s fails.",
    ),
    "recovery": (
        "At some point two consecutive low months occurred and, after those two lows, three consecutive high months occurred. Any number of intervening months is allowed.",
        "Raise once a low-low spell has been followed later by a high-high-high spell. Their order matters; they need not touch.",
    ),
    "end_rebound": (
        "The most recent three months, in order, are low, low, high. Fewer than three months cannot satisfy the rule.",
        "Only a high latest month immediately preceded by at least two consecutive low months qualifies. A past recovery with a different ending does not qualify.",
    ),
    "recent_four": (
        "At least three of the last up to four months are high. Use the entire available window if fewer than four months exist.",
        "Ignore observations older than the fourth month from the end. Among the remaining months, count three or more above threshold.",
    ),
    "asymmetric": (
        "Begin off. Upon a run of three consecutive high months switch on; upon a run of two consecutive low months switch off. Report the current flag. All other observations preserve its value.",
        "The most recent completed HHH or LL trigger controls the regime: HHH means on, LL means off. Until either trigger occurs it is off. Extra months of the same sign may repeat the trigger.",
    ),
    "ending_spell": (
        "The current trailing run of consecutive high months has length exactly two or exactly three. Any longer or shorter trailing run fails.",
        "At the end of the record there must be a final stretch of two or three highs, beginning at the start or immediately after a low. Four highs at the end do not qualify.",
    ),
}
CONTRACT = (
    "Return only JSON with fields format and program. Choose from these equivalent kinds of finite sequence monitor. "
    "dfa: program has integer start, array accepting, array transitions indexed by state, rows [next_on_0,next_on_1], 1..32 states. "
    "regex: program has one string pattern that must FULL-match the sequence. Use binary literals, [01], dot, ordinary parentheses, "
    "concatenation, |, *, +, ?, and repetitions bounded up to twelve. No special groups, lookarounds, or lazy quantifiers. "
    "reducer: program has an integer seed in 0..31 and SQLite scalar-expression strings step and accept. Start at seed. "
    "Step replaces state :s given next bit :b, all reachable states must stay in 0..31. Accept sees only the final :s and returns 0 or 1. "
    "You may use integer arithmetic, comparisons, CASE, bitwise &, |, ~, <<, >>, with no arrays, custom functions, queries or XOR operator."
)


def truth(task, word):
    s = "".join(map(str, word))
    if task == "one_spell":
        return sum(1 for v, _ in groupby(s) if v == "1") == 1
    if task == "recovery":
        first = s.find("00")
        return first >= 0 and "111" in s[first + 2 :]
    if task == "end_rebound":
        return s.endswith("001")
    if task == "recent_four":
        return s[-4:].count("1") >= 3
    if task == "asymmetric":
        high = s.rfind("111")
        low = s.rfind("00")
        return high >= 0 and (low < 0 or high + 2 > low + 1)
    if task == "ending_spell":
        return len(s) - len(s.rstrip("1")) in (2, 3)
    raise ValueError("Unknown held alert")


def reachable(start, transition, flag):
    states = [start]
    ids = {start: 0}
    moves = []
    accept = set()
    for j, s in enumerate(states):
        if flag(s):
            accept.add(j)
        row = []
        for b in (0, 1):
            dest = transition(s, b)
            if dest not in ids:
                ids[dest] = len(states)
                states.append(dest)
            row.append(ids[dest])
        moves.append(tuple(row))
    return spec.Automaton(tuple(moves), frozenset(accept))


def reference(task):
    if task == "one_spell":
        return reachable(
            (0, 0),
            lambda s, b: (min(2, s[0] + (b == 1 and s[1] == 0)), b),
            lambda s: s[0] == 1,
        )
    if task == "recovery":
        return spec.Automaton(
            ((1, 0), (2, 0), (2, 3), (2, 4), (2, 5), (5, 5)), frozenset({5})
        )
    if task == "end_rebound":
        return reachable("", lambda s, b: (s + str(b))[-3:], lambda s: s == "001")
    if task == "recent_four":
        return reachable(0, lambda s, b: (s * 2 + b) % 16, lambda s: s.bit_count() >= 3)
    if task == "asymmetric":

        def evolve(s, b):
            flag, run = s
            run = min(3, max(0, run) + 1) if b else max(-2, min(0, run) - 1)
            return (True if run == 3 else False if run == -2 else flag), run

        return reachable((False, 0), evolve, lambda s: s[0])
    if task == "ending_spell":
        return reachable(
            0, lambda s, b: min(4, s + 1) if b else 0, lambda s: s in (2, 3)
        )
    raise ValueError("Unknown held reference")


def audit():
    former = [spec.reference(t) for t in spec.TASKS]
    checked = 0
    for task in TASKS:
        h = reference(task)
        if any(spec.witness(h, a) is None for a in former):
            raise ValueError("Repeated specification")
        former.append(h)
        for n in range(11):
            for w in product((0, 1), repeat=n):
                if h.flag(w) != truth(task, w):
                    raise ValueError("Reference disagrees with independent predicate")
                checked += 1
    return checked


def string_adapter(frozen, decisions):
    """Post-hoc serialization sensitivity; keep regex syntax and source text unchanged."""
    rows = {}
    cells = defaultdict(Counter)
    for key, r in frozen["models"].items():
        task, _, arm = key.split("/")
        base = decisions[key]
        recovered = (
            r["form"] == "regex"
            and isinstance(r["source"], str)
            and arm in ("regex", "choose", "choose_with_history")
        )
        valid = "error" not in base
        equivalent = base["equivalent"]
        example = base.get("counterexample")
        if recovered:
            try:
                machine = previous.compile_source("regex", {"pattern": r["source"]})
            except ValueError:
                pass
            else:
                valid = True
                example = spec.witness(machine, reference(task))
                equivalent = example is None
        rows[key] = dict(
            wrapped=recovered,
            valid=valid,
            equivalent=equivalent,
            counterexample=example,
        )
        cells[arm].update(
            submitted=1, wrapped=recovered, valid=valid, equivalent=equivalent
        )
    return dict(cells=cells, decisions=rows)


def dev_record():
    raw = files.load(previous.OUT)["decisions"]
    stream = files.load(reducers.OUT)["results"]
    return {
        task: {
            form: sum(
                bool(
                    (stream if form == "reducer" else raw)[
                        f"{task}/{v}/zero"
                        if form == "reducer"
                        else f"{task}/{v}/{form}/zero"
                    ]["equivalent"]
                )
                for v in range(2)
            )
            for form in ARMS[:3]
        }
        for task in spec.TASKS
    }


def freeze(live=False):
    from campus_api import Campus, FLASH
    from scope_experiment import FlashBank

    bank = FlashBank(
        Campus(FLASH, flash_output_cap=1200) if live else None,
        cache_path=RESPONSES,
        ordinary_limit=1200,
        label="receipt_format_transfer",
    )
    hist = dev_record()

    def ask(cell):
        task, v, arm = cell
        prompt = (
            "Write one exact reusable financial alert, reading months from oldest to newest. High is 1 and low is 0. "
            "All finite inputs including short and empty inputs are covered. Rule: "
            + TASKS[task][v]
            + " "
            + CONTRACT
        )
        prompt += (
            (" You must use " + arm + ".")
            if arm in ARMS[:3]
            else " Choose exactly one of dfa, regex and reducer yourself."
        )
        if arm == "choose_with_history":
            prompt += (
                " Development results on other alerts, number of globally correct programs out of two per interface: "
                + json.dumps(hist, sort_keys=True)
            )
        r = bank.get(prompt)
        obj = decode(r)
        return f"{task}/{v}/{arm}", dict(
            form=obj.get("format"),
            source=obj.get("program"),
            key=r["key"],
            usage=r["usage"],
            finish_reason=r["finish_reason"],
        )

    with ThreadPoolExecutor(max_workers=3 if live else 1) as pool:
        models = dict(pool.map(ask, product(TASKS, range(2), ARMS)))
    files.save(
        FROZEN,
        dict(
            models=models,
            history=hist,
            protocol_sha256=files.sha(PROTOCOL.read_bytes()),
        ),
    )
    print("Frozen one-call transfer", len(models), flush=True)


def run():
    f = files.load(FROZEN)
    if f["protocol_sha256"] != files.sha(PROTOCOL.read_bytes()):
        raise ValueError("Held transfer protocol mismatch")
    checked = audit()
    corpus = observed.inventories()
    cells = defaultdict(Counter)
    choices = defaultdict(Counter)
    decisions = {}
    machines = {}
    for key, row in f["models"].items():
        task, _, arm = key.split("/")
        form = row["form"]
        cells[arm].update(
            submitted=1,
            input_tokens=row["usage"]["prompt_tokens"],
            output_tokens=row["usage"]["completion_tokens"],
        )
        choices[arm][str(form)] += 1
        try:
            if (
                form not in ARMS[:3]
                or (arm in ARMS[:3] and form != arm)
                or not isinstance(row["source"], dict)
            ):
                raise ValueError("Invalid format or program object")
            m = (
                reducers.compile_reducer(row["source"])
                if form == "reducer"
                else previous.compile_source(form, row["source"])
            )
        except ValueError as e:
            cells[arm]["invalid"] += 1
            decisions[key] = dict(equivalent=False, error=str(e))
            continue
        fail = spec.witness(m, reference(task))
        misses = {
            g: sum(n for w, n in pop.items() if m.flag(w) != truth(task, w))
            for g, pop in corpus.items()
            if g != "early_cpi"
        }
        decisions[key] = dict(
            equivalent=fail is None, counterexample=fail, misses=misses
        )
        cells[arm].update(valid=1, equivalent=fail is None)
        if fail is None:
            machines[key] = m
    deployed = {}
    for task in TASKS:
        key = next(
            (
                k
                for a in ("choose", "choose_with_history", "regex", "reducer", "dfa")
                for v in (0, 1)
                if (k := f"{task}/{v}/{a}") in machines
            ),
            None,
        )
        deployed[task] = key
    res = defaultdict(Counter)
    for ep in data.history({}, (12, 36), (1, 7), (-5000, 0, 2500, 10000)):
        for task, key in deployed.items():
            if key is None:
                continue
            labels = bench.native(task, ep, truth)
            for view in scaling.VIEWS:
                _, stats = bench.receiver(machines[key], ep, view, labels)
                stats.pop("max_frontier", None)
                res[f"{task}/{view}"].update(stats)
    union = sum(
        any(decisions[f"{t}/{i}/{a}"]["equivalent"] for a in ARMS[:3])
        for t, i in product(TASKS, (0, 1))
    )
    # Replay the model's format choice against the separately sampled, forced programs.
    # This descriptive control uses no extra queries and cannot be deployed at one-call cost.
    routing_replay = {}
    for arm in ARMS[3:]:
        counts = Counter()
        paired = {}
        for task, v in product(TASKS, (0, 1)):
            row = f"{task}/{v}"
            key = f"{row}/{arm}"
            form = f["models"][key]["form"]
            forced = (
                decisions[f"{row}/{form}"]["equivalent"] if form in ARMS[:3] else False
            )
            chosen = decisions[key]["equivalent"]
            counts.update(
                submitted=1,
                actual=chosen,
                independently_forced=forced,
                actual_only=chosen and not forced,
                forced_only=forced and not chosen,
            )
            paired[row] = dict(form=form, actual=chosen, independently_forced=forced)
        routing_replay[arm] = dict(counts=counts, paired=paired)
    files.save(
        OUT,
        dict(
            decisions=decisions,
            cells=cells,
            choices=choices,
            posthoc_regex_string_adapter=string_adapter(f, decisions),
            posthoc_fixed_program_routing=routing_replay,
            source_occurrences={g: sum(pop.values()) for g, pop in corpus.items()},
            deployed=deployed,
            additional_purchase_fixed_union=union,
            migration=res,
            checked_native_labels=checked,
            frozen_sha256=files.sha(FROZEN.read_bytes()),
        ),
    )
    print(
        "One-call transfer",
        {a: r["equivalent"] for a, r in cells.items()},
        dict(choices),
        "fixed union",
        union,
        deployed,
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--live-campus", action="store_true")
    args = parser.parse_args()
    freeze(args.live_campus) if args.live_campus or args.freeze else run()
