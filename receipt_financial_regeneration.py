"""Regenerate missing candidate monitors from a bounded number of observed financial labels."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import json
import random

from notice_scope_evolution import decode
import quantlib_calendar_data as files
import receipt_financial_labels as observed
import receipt_regex_compiler as regex
import receipt_regular_specs as spec

PROTOCOL = spec.PROTOCOL.parent / "financial_regeneration_protocol.json"
RESPONSES = spec.RESPONSES.parent / "receipt_financial_regeneration_responses.jsonl"
FROZEN = spec.FROZEN.parent / "receipt_financial_regeneration_policies.json"
OUT = spec.FROZEN.parent / "receipt_financial_regeneration_benchmark.json"
FORMS = ("dfa", "regex")
EVIDENCE = ("zero", "four")


def examples(task, words, counts, original):
    machines, _, _ = observed.pool(task, original)
    pred = [sum(int(h.flag(w)) << i for i, h in enumerate(machines)) for w in words]
    seed = observed.seed_int(task, 0)
    _, selected = observed.acquire(
        words,
        counts,
        pred,
        len(machines),
        lambda w: spec.truth(task, w),
        "disagreement",
        seed,
        (4,),
    )
    used = {tuple(x["word"]) for x in selected}
    rest = [w for w in words if w not in used]
    random.Random(seed).shuffle(rest)
    for w in rest[: 4 - len(selected)]:
        selected.append(dict(word=w, answer=spec.truth(task, w)))
    return selected


def compile_source(form, source):
    return (
        spec.parse(source)
        if form == "dfa"
        else regex.compile_pattern(source.get("pattern"))
    )


def freeze(live=False):
    from campus_api import Campus, FLASH
    from scope_experiment import FlashBank

    bank = FlashBank(
        Campus(FLASH, flash_output_cap=1200) if live else None,
        cache_path=RESPONSES,
        ordinary_limit=1200,
        label="receipt_financial_regeneration",
    )
    # Reconstruct the public development pool from the early CPI file alone.
    import receipt_legacy_data as data

    pop = Counter()
    for ep in data.history(
        {}, (12, 36), (1, 7), (-5000, 0, 2500, 10000), groups=("cpi",)
    ):
        if ep.releases[-1] <= "2010-12":
            for vals in ep.rows:
                pop[tuple(int(x > ep.threshold) for x in vals)] += 1
    words = sorted(pop, key=lambda w: (len(w), w))
    original = files.load(spec.FROZEN)["programs"]
    blocks = {
        t: examples(t, words, [pop[w] for w in words], original) for t in spec.TASKS
    }

    def train(cell):
        task, variant, form, evidence = cell
        prompt = (
            "Write a reusable financial alert for a sequence of months, oldest first. A high month is encoded as 1, "
            "low as 0. The complete sequence, including short and empty inputs, must satisfy the following rule. "
            + spec.TASKS[task][variant]
            + " "
        )
        if form == "dfa":
            prompt += (
                "Return only JSON with integer start, list accepting, and transitions whose row i is [next state on 0, "
                "next state on 1]. States are 0 to N-1, maximum 32. Accept if the final state is accepting."
            )
        else:
            prompt += (
                "Return only JSON with string field pattern, a conventional regular expression for a FULL match. "
                "Allowed: 0, 1, dot for either sign, [01], parentheses, concatenation, |, *, +, ?, and bounded repeats "
                "up to twelve. Group with ordinary parentheses. No lookarounds, backreferences or embedded code."
            )
        if evidence == "four":
            prompt += (
                "\nFour verified historical CPI sequences and their correct labels: "
                + json.dumps(
                    [
                        dict(sequence="".join(map(str, e["word"])), flag=e["answer"])
                        for e in blocks[task]
                    ],
                    sort_keys=True,
                )
            )
        row = bank.get(prompt)
        obj = decode(row)
        keys = ("start", "accepting", "transitions") if form == "dfa" else ("pattern",)
        return f"{task}/{variant}/{form}/{evidence}", dict(
            source={k: obj.get(k) for k in keys},
            key=row["key"],
            finish_reason=row["finish_reason"],
            usage=row["usage"],
        )

    with ThreadPoolExecutor(max_workers=3 if live else 1) as pool:
        models = dict(pool.map(train, product(spec.TASKS, range(2), FORMS, EVIDENCE)))
    files.save(
        FROZEN,
        dict(
            models=models,
            evidence=blocks,
            available_words=len(words),
            protocol_sha256=files.sha(PROTOCOL.read_bytes()),
        ),
    )
    print("Frozen regenerated proposals", len(models), flush=True)


def run():
    f = files.load(FROZEN)
    if f["protocol_sha256"] != files.sha(PROTOCOL.read_bytes()):
        raise ValueError("Regeneration protocol mismatch")
    # The evaluation universe is constructed only after proposals are frozen.
    corpus = observed.inventories()
    decisions = {}
    cells = defaultdict(Counter)
    recovered = defaultdict(set)
    for label, row in f["models"].items():
        task, _, form, evidence = label.split("/")
        cell = f"{form}/{evidence}"
        try:
            m = compile_source(form, row["source"])
        except ValueError as e:
            decisions[label] = dict(error=str(e), equivalent=False)
            cells[cell].update(proposals=1, invalid=1)
            continue
        witness = spec.witness(m, spec.reference(task))
        misses = {
            group: sum(
                freq for w, freq in words.items() if m.flag(w) != spec.truth(task, w)
            )
            for group, words in corpus.items()
        }
        decisions[label] = dict(
            error=None,
            equivalent=witness is None,
            witness=witness,
            states=len(m.moves),
            misses=misses,
        )
        cells[cell].update(
            proposals=1,
            correct=witness is None,
            invalid=0,
            passes_early_cpi=misses["early_cpi"] == 0,
        )
        if witness is None and task != "adjacent":
            recovered[cell].add(task)
    selected = {}
    for task, form, evidence in product(spec.TASKS, FORMS, EVIDENCE):
        options = [f"{task}/{i}/{form}/{evidence}" for i in (0, 1)]
        keep = next(
            (
                k
                for k in options
                if decisions[k].get("misses", {}).get("early_cpi") == 0
            ),
            None,
        )
        selected[f"{task}/{form}/{evidence}"] = dict(
            chosen=keep, result=decisions[keep] if keep else None
        )
    alias_audit = {}
    for label, row in f["models"].items():
        task, _, form, _ = label.split("/")
        if form != "regex":
            continue
        try:
            relaxed = regex.compile_pattern(
                row["source"].get("pattern"), equivalent_syntax=True
            )
            diff = spec.witness(relaxed, spec.reference(task))
            alias_audit[label] = dict(
                compiled=True, equivalent=diff is None, witness=diff
            )
        except ValueError as exc:
            alias_audit[label] = dict(compiled=False, equivalent=False, error=str(exc))
    files.save(
        OUT,
        dict(
            decisions=decisions,
            cells=cells,
            recovered_from_four={k: sorted(recovered[k]) for k in cells},
            selected_by_first_cpi_pass=selected,
            posthoc_noncapturing_and_lazy_audit=alias_audit,
            frozen_sha256=files.sha(FROZEN.read_bytes()),
        ),
    )
    print(
        "Formal correctness after regeneration",
        dict(cells),
        {k: sorted(v) for k, v in recovered.items()},
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--live-campus", action="store_true")
    args = parser.parse_args()
    freeze(args.live_campus) if args.live_campus or args.freeze else run()
