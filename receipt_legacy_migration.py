"""Replay a writer repair against live legacy memory that has never been backfilled."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from itertools import chain
import json
import sqlite3

from notice_scope_evolution import decode
import quantlib_calendar_data as files
import receipt_interface_repair as compiler
import receipt_legacy_data as data
import receipt_matched_scope as matched
import receipt_order_graph as graph

PROTOCOL = matched.PROTOCOL.parent / "legacy_migration_protocol.json"
FROZEN = matched.FROZEN.parent / "receipt_legacy_policies.json"
RESPONSES = matched.FROZEN.parent / "receipt_legacy_responses.jsonl"
OUT = matched.FROZEN.parent / "receipt_legacy_benchmark.json"
PARAMETERS = {
    "seed": ("h", "ones", "adj", "count", "oldflag", "n"),
    "keep": ("h", "touched", "oldbits", "n"),
    "advance": ("h", "touched", "newbits", "n"),
}
REFERENCE = {
    "seed": "(:ones = :count) AND (:adj = :oldflag)",
    "keep": "((:h & :touched) = :oldbits)",
    "advance": "((:h & ~:touched) | :newbits)",
}
BASELINES = (
    "hot_swap",
    "full_rebuild",
    "reset_each_time",
    "persistent",
    "no_flag_feedback",
)


@lru_cache(maxsize=None)
def seeds(n, count, old_flag):
    return frozenset(
        h for h in range(1 << n) if h.bit_count() == count and graph.flag(h) == old_flag
    )


def propagate(states, touched, oldbits, newbits):
    return frozenset(
        (h & ~touched) | newbits for h in states if (h & touched) == oldbits
    )


class ModelRules:
    def __init__(self, source, convention="boolean"):
        if convention not in ("boolean", "mask_or_null"):
            raise ValueError("Unknown migration filter convention")
        self.convention = convention
        self.db = sqlite3.connect(":memory:")
        self.calls = {}
        self.error = None
        try:
            for key, names in PARAMETERS.items():
                expression = "".join(
                    compiler.scalar(
                        source.get(key), {":" + k for k in names}, bitwise=True
                    )
                )
                sql = "SELECT (" + expression + ")"
                self.db.execute(sql, dict.fromkeys(names, 0)).fetchone()
                self.calls[key] = sql
        except (ValueError, sqlite3.Error) as e:
            self.error = str(e)
        # Caches belong to the individual rule so they can be discarded after scoring it.
        self.seed = lru_cache(maxsize=4096)(self._seed)
        self.advance = lru_cache(maxsize=65536)(self._advance)

    def call(self, key, values):
        try:
            return self.db.execute(
                self.calls[key], dict(zip(PARAMETERS[key], values, strict=True))
            ).fetchone()[0]
        except sqlite3.Error:
            return NotImplemented

    def accepted(self, value, h):
        if self.convention == "mask_or_null":
            if value is None:
                return False
            return True if value == h else None
        return bool(value) if value in (0, 1) else None

    def _seed(self, n, count, old_flag):
        if self.error:
            return frozenset()
        out = set()
        for h in range(1 << n):
            keep = self.call(
                "seed", (h, h.bit_count(), int(graph.flag(h)), count, int(old_flag), n)
            )
            keep = self.accepted(keep, h)
            if keep is None:
                return frozenset()
            if keep:
                out.add(h)
        return frozenset(out)

    def _advance(self, n, h, touched, oldbits, newbits):
        if self.error:
            return None, False
        keep = self.call("keep", (h, touched, oldbits, n))
        keep = self.accepted(keep, h)
        if keep is None:
            return None, False
        if not keep:
            return None, True
        value = self.call("advance", (h, touched, newbits, n))
        return (
            (value, True)
            if type(value) is int and 0 <= value < (1 << n)
            else (None, False)
        )

    def propagate(self, n, states, touched, oldbits, newbits):
        out = set()
        for h in states:
            v, ok = self.advance(n, h, touched, oldbits, newbits)
            if not ok:
                return frozenset()
            if v is not None:
                out.add(v)
        return frozenset(out)

    def close(self):
        self.db.close()
        self.seed.cache_clear()
        self.advance.cache_clear()


def simulate(ep, policy, rules=None, view="all_numeric_edits"):
    if view not in ("all_numeric_edits", "crossings_only"):
        raise ValueError("Unknown observation view")
    n = len(ep.rows[0])
    initial = ep.mask(ep.rows[0])
    count = initial.bit_count()
    last_flag = graph.flag(initial)
    word = initial if policy == "full_rebuild" else count
    states = rules.seed(n, count, last_flag) if rules else seeds(n, count, last_flag)
    traces = []
    for t, (touched, oldbits, newbits, actual) in enumerate(ep.changes(), 1):
        if view == "crossings_only":
            touched = oldbits ^ newbits
            oldbits &= touched
            newbits &= touched
        truth = graph.flag(actual)
        lookup = False
        invalid = False
        if policy in ("hot_swap", "full_rebuild"):
            word += newbits - oldbits
            prediction = graph.flag(word)
            size = None
        else:
            if policy == "reset_each_time":
                states = seeds(n, count, last_flag)
            states = (
                rules.propagate(n, states, touched, oldbits, newbits)
                if rules
                else propagate(states, touched, oldbits, newbits)
            )
            if not rules and actual not in states:
                raise ValueError(
                    "Reference state tracker lost the actual legacy history"
                )
            outcomes = {graph.flag(h) for h in states}
            prediction = next(iter(outcomes)) if len(outcomes) == 1 else None
            if prediction is None and policy != "no_flag_feedback":
                lookup = True
                states = frozenset(h for h in states if graph.flag(h) == truth)
            invalid = not states
            size = len(states)
        if prediction is not None:
            last_flag = prediction
        elif lookup:
            last_flag = truth
        count += newbits.bit_count() - oldbits.bit_count()
        traces.append(
            dict(
                t=t,
                prediction=prediction,
                truth=truth,
                lookup=lookup,
                invalid=invalid,
                exact_word=size == 1 and actual in states
                if size is not None
                else word == actual,
            )
        )
    return traces


def visible(ep):
    mask = ep.mask(ep.rows[0])
    return dict(
        n=len(ep.rows[0]),
        legacy_count=mask.bit_count(),
        previous_flag=graph.flag(mask),
        edits=[dict(touched=t, oldbits=o, newbits=n) for t, o, n, _ in ep.changes()],
    )


def instruction(ep):
    return (
        "A financial agent upgraded a cached writer from a count of months exceeding a threshold to a "
        "positional bitmap. Existing records have only the OLD count and verified previous flag (whether two "
        "adjacent months exceed the threshold). Historical months cannot be read. Each new release provides "
        "all changed indexed rows, including numeric edits preserving the sign. Preserve what can be known "
        "through multiple releases; make no incorrect assertions and minimize external yes/no flag lookups. "
        "Implement a migration policy within a finite-set runtime. It enumerates n-bit candidates h, with "
        ":ones the candidate's bit count and :adj its adjacency boolean. Write seed to decide which initial h "
        "are possible. The keep expression tests a prior candidate against the edits. Advance transforms each "
        "accepted old candidate into its new integer mask. Bit zero is the earliest month. :touched marks all "
        "edited positions, :oldbits and :newbits mark the high signs at those positions only, zero elsewhere. "
        "The runtime answers directly on unanimity and otherwise fetches one verified flag and filters candidates. "
        "Write JSON with three SQLite scalar-expression strings. Variables for seed: :h, :n, :ones, :adj, :count, "
        ":oldflag. For keep: :h, :n, :touched, :oldbits. For advance: :h, :n, :touched, :newbits. "
        "Operators include &, |, ~, <<, >> with SQLite precedence; exact integer arithmetic and CASE are available. "
        "No queries, external functions or tables. Return only the JSON. Example public stream:\n"
        + json.dumps(visible(ep), sort_keys=True)
    )


def development_feedback(source):
    rules = ModelRules(source)
    try:
        if rules.error:
            return {"parse_error": rules.error}
        checked = 0
        for n in (3, 4):
            for ep in data.binary(n):
                ref = simulate(ep, "persistent")
                real = simulate(ep, "model", rules)
                checked += 1
                for i, (a, b) in enumerate(zip(ref, real, strict=True)):
                    if a["prediction"] != b["prediction"] or b["invalid"]:
                        obs = visible(ep)
                        obs["edits"] = obs["edits"][: i + 1]
                        return dict(
                            stream=obs,
                            prior_paid_answers=[
                                (z["t"], z["truth"]) for z in real[:i] if z["lookup"]
                            ],
                            model_current=b["prediction"],
                            empty_or_invalid=b["invalid"],
                            verified_maximal_safe_answer=a["prediction"],
                        )
        return dict(all_development_episodes_matched=checked)
    finally:
        rules.close()


def freeze(live=False):
    from campus_api import Campus, FLASH
    from scope_experiment import FlashBank

    bank = FlashBank(
        Campus(FLASH, flash_output_cap=1200) if live else None,
        cache_path=RESPONSES,
        ordinary_limit=1200,
        label="receipt_legacy_migration",
    )

    def train(i):
        n = 3 + i % 2
        ep = next(x for j, x in enumerate(data.binary(n)) if j == (8, 23, 49, 94)[i])
        prompt = instruction(ep)

        def submit(question):
            response = bank.get(question)
            obj = decode(response)
            return dict(
                source={k: obj.get(k) for k in PARAMETERS},
                key=response["key"],
                finish_reason=response["finish_reason"],
                usage=response["usage"],
            )

        initial = submit(prompt)
        feedback = development_feedback(initial["source"])
        review = (
            prompt
            + "\nYour preceding proposal: "
            + json.dumps(initial["source"], sort_keys=True)
            + ". Review and resubmit."
        )
        return i, dict(
            initial=initial,
            review=submit(review),
            tested=submit(
                review
                + "\nExecuted development feedback: "
                + json.dumps(feedback, sort_keys=True)
            ),
            feedback=feedback,
        )

    with ThreadPoolExecutor(max_workers=3 if live else 1) as pool:
        rows = dict(pool.map(train, range(4)))
    files.save(
        FROZEN, dict(programs=rows, protocol_sha256=files.sha(PROTOCOL.read_bytes()))
    )
    print("Frozen legacy migration rules", len(rows) * 3, flush=True)


def verify_writers():
    from receipt_order_model import Ordered
    import receipt_order_local as local
    import receipt_order_model as order
    import receipt_stream_model as runtime
    import receipt_writer_agent as writer

    generated = (
        files.load(order.FROZEN)["repairs"]["0/choose/single"]["source"],
        files.load(local.FROZEN)["repairs"]["0/writer_only/show_writer"]["source"],
    )
    programs = [
        compiler.compile_pair(p, with_index=True, bitwise=True) for p in generated
    ]
    checked = 0
    for n in (5, 6, 9):
        for x in range(1 << n):
            b = graph.bits(x, n)
            case = Ordered("legacy-verification", "legacy", b, b, (1,) * n, count=2)
            env = writer.Runner(runtime.window(case))
            try:
                for program, want in zip(programs, (x.bit_count(), x), strict=True):
                    val, err = env.call(
                        program["write_sql"], case.public(), "old_rows", 1
                    )
                    if err or val != (want,):
                        raise ValueError(
                            "The archived writer does not implement the declared legacy or new encoding"
                        )
            finally:
                env.close()
            checked += 1
    return dict(checked_tables=checked, source=generated)


def run():
    fixed = files.load(FROZEN)
    if fixed["protocol_sha256"] != files.sha(PROTOCOL.read_bytes()):
        raise ValueError("Legacy protocol mismatch")
    verified = verify_writers()
    fs = {}
    candidates = {}
    for i, row in fixed["programs"].items():
        for method in ("initial", "review", "tested"):
            source = row[method]["source"]
            key = json.dumps(source, sort_keys=True)
            if key not in candidates:
                candidates[key] = ModelRules(source)
            fs[f"{i}/{method}"] = key
    overall = defaultdict(lambda: defaultdict(Counter))
    sources = defaultdict(Counter)
    effects = defaultdict(Counter)
    meta = {}
    try:
        for ep in chain(data.binary(5), data.history(meta)):
            series = sources[ep.group]
            series.update(
                episodes=1,
                updates=len(ep.rows) - 1,
                genuine_flag_changes=sum(
                    graph.flag(ep.mask(a)) != graph.flag(ep.mask(b))
                    for a, b in zip(ep.rows, ep.rows[1:])
                ),
            )
            res = {p: simulate(ep, p) for p in BASELINES}
            generated = {k: simulate(ep, "model", r) for k, r in candidates.items()}
            res.update({p: generated[k] for p, k in fs.items()})
            for name, steps in res.items():
                c = overall[ep.group][name]
                c.update(
                    episodes=1,
                    queries=len(steps),
                    full_table_reads=int(name == "full_rebuild"),
                    old_rows_read=len(ep.rows[0]) if name == "full_rebuild" else 0,
                    complete_word_at_end=steps[-1]["exact_word"],
                )
                for row in steps:
                    a = row["prediction"]
                    c.update(
                        correct_direct=a is not None and a == row["truth"],
                        wrong=a is not None and a != row["truth"],
                        abstain=a is None,
                        paid_flag_lookups=row["lookup"],
                        invalid_state=row["invalid"],
                    )
            for p, r in zip(res["persistent"], res["reset_each_time"], strict=True):
                side = "first" if p["t"] == 1 else "later"
                effects[ep.group][f"{side}_persistent_only_direct"] += int(
                    p["prediction"] is not None and r["prediction"] is None
                )
                effects[ep.group][f"{side}_reset_only_direct"] += int(
                    r["prediction"] is not None and p["prediction"] is None
                )
    finally:
        for rules in candidates.values():
            rules.close()
    files.save(
        OUT,
        dict(
            summary=overall,
            cohort=sources,
            archives=meta,
            effects=effects,
            writers=verified,
            distinct_model_sources=len(candidates),
            frozen_sha256=files.sha(FROZEN.read_bytes()),
        ),
    )
    print("Legacy receiver", dict(sources), flush=True)
    for group, arms in overall.items():
        print(
            group,
            {
                k: (v["wrong"], v["paid_flag_lookups"], v["complete_word_at_end"])
                for k, v in arms.items()
            },
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--live-campus", action="store_true")
    args = parser.parse_args()
    freeze(args.live_campus) if args.live_campus or args.freeze else run()
