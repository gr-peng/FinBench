"""Buy only the evidence needed to certify a proposed policy change."""

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import combinations, product
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

from campus_api import FLASH, Campus, cost
from financial_choice_client import Wire
from financial_choice_release_belief import FAVORABLE, MASK, UNFAVORABLE, Rule, shifted, truth_table
from financial_choice_release_coverage import suite
from financial_choice_release_frontier import encode, filing_layouts
from financial_choice_release_leases import UPPER, paid_case
from financial_choice_release_option_native import layouts
from financial_choice_release_policy_learning import ABSTAIN, Wallet
from financial_choice_release_signal_native import menus
from financial_choice_route_transfer import billing, save_or_check
from financial_choice_rpc_experiment import ROOT
from financial_choice_supplier import DIALECTS, provision
from finch_release_revalidation import commitment

OUT = ROOT / "financial_choice_release_probes_eight.json"
LIVE = ROOT / "financial_choice_release_probes_flash.json"
STRUCTURED = ROOT / "financial_choice_release_probes_flash_structured.json"
NATIVE = ROOT / "financial_choice_release_probes_native.json"
REPLIES = ROOT / "financial_choice_release_probe_replies"
SIGNAL = "calibration-history"
LIMIT = 8
FEE = 1
WALLET = Wallet(4, 1)
FLASH_MODES = ("flash", "flash-menu", "flash-obligations")


def obligations(own, shadow):
    """Enumerate the nontrivial pairs reachable under a common future suffix."""
    pairs = set()
    for length in range(UPPER):
        for suffix in range(1 << length):
            a, b = ((state << length | suffix) & MASK for state in (own, shadow))
            if a != b:
                pairs.add((a, b))
    return tuple(sorted(pairs))


def verdict(pairs, evidence):
    pending = []
    for own, shadow in pairs:
        a, b = evidence.get(own), evidence.get(shadow)
        if a is False and b is True:
            return "refuted", ()
        if a is not True and b is not False:
            pending.append((own, shadow))
    return ("pending", tuple(pending)) if pending else ("certified", ())


def preference(pending, observed):
    """Prioritize queries that can refute or discharge outstanding inequalities."""
    scores = Counter()
    for a, b in pending:
        if a not in observed:
            scores[a] += 2 if b in observed else 1
        if b not in observed:
            scores[b] += 2 if a in observed else 1
    return max(scores, key=lambda state: (scores[state], -state))


def received(label, stream, epoch, history):
    version, source, revision, requested, answer = json.loads(label)
    if (version, source, revision, requested) != (SIGNAL, stream, epoch, history) or type(answer) is not bool:
        raise ValueError("Calibration receipt escaped its supplier scope or history")
    return answer


@dataclass(frozen=True)
class Item:
    key: str
    layout: object
    epoch: int
    own: int
    shadow: int
    table: tuple
    seed_evidence: tuple
    old_evidence: tuple

    @property
    def scope(self):
        return commitment((SIGNAL, self.key, self.layout.case.name, self.epoch))


def panel():
    cases = (next(layouts()), next(filing_layouts()))
    tables = (
        truth_table(Rule(2, "any", True)),
        truth_table(Rule(4, "any", False)),
        truth_table(Rule(4, "odd", False)),
        tuple((state & 3) == 0 or bool(state & 8) for state in range(MASK + 1)),
    )
    rng = Random("scoped-obligation-heldout-v1")
    for i, (table_id, initial, read) in enumerate(product(range(len(tables)), (0, 2, 5, 7), (False, True))):
        table = tables[table_id]
        old = tables[(table_id - 1) % len(tables)]
        histories = tuple(rng.sample(range(MASK + 1), 3))
        yield Item(f"p{i:02d}", cases[(i // 2) % len(cases)], table_id, shifted(initial, read),
                   shifted(initial, not read), table, tuple((h, table[h]) for h in histories),
                   tuple((h, old[h]) for h in histories))


def model_prompt(group, mode="flash"):
    prompt = """You choose a paid calibration probe for a financial workflow harness.
Each case has two four-bit supplier histories after a proposed harness change. An integer encodes a history, with the least significant bit the newest action. A supplier's fixed Boolean table gives a favorable (true) or unfavorable (false) future release. The table is unknown and can change at an epoch boundary.
A change is certified if the own history never produces false while the shadow history produces true, after any common suffix of zero, one, two, or three actions. Advance a history by shifting left, appending a 0 or 1, and keeping the low four bits. A common suffix of four actions makes the two histories equal.
Observations are authenticated only for their epoch and history. An unobserved table entry can take either value independently. A probe reveals one entry for the current epoch and costs one tick. Choose a probe that is likely to establish or refute the proposed change within the remaining budget.
Return only one JSON object keyed by case id. The value for each key is a history integer from 0 to 15, "certified", or "refuted". Use the verdicts only when already proved by the current observations.
"""
    if mode != "flash":
        prompt += "Choose a history only from each case's eligible list. An entry in current is already known and cannot be purchased again. Previous-epoch observations cannot certify an outcome in this epoch. All supplied unsettled pairs, when present, are ordered as [own, shadow].\n"
    return prompt + encode(group)


def select_flash(cases, rows, requirements, turn, complete, mode):
    choices = {}
    expense = 0.0
    for offset in range(0, len(cases), 8):
        group = {}
        for item in cases[offset:offset + 8]:
            observations = rows[item.key]["observed"]
            facts = {
                "own": item.own, "shadow": item.shadow, "epoch": item.epoch, "budget": LIMIT - turn,
                "current": observations, "previous_epoch": dict(item.old_evidence),
            }
            if mode == "flash-menu":
                facts["eligible"] = [h for h in range(MASK + 1) if h not in observations]
            elif mode == "flash-obligations":
                _, pending = verdict(requirements[item.key], observations)
                facts["unsettled_pairs"] = pending
                facts["eligible"] = sorted({h for pair in pending for h in pair} - observations.keys())
            group[item.key] = facts
        prompt = model_prompt(group, mode)
        digest = commitment(prompt)
        path = REPLIES / f"{turn}-{digest[:20]}.json"
        if not path.exists():
            if complete is None:
                raise FileNotFoundError(f"Missing frozen Flash batch {path.name}")
            REPLIES.mkdir(exist_ok=True)
            label = f"release-probe-{turn}-{offset}" if mode == "flash" else f"release-probe-{mode}-{turn}-{offset}"
            billing.save(path, complete(prompt, label))
        reply = billing.load(path)
        usage = reply["usage"]
        expense += cost(usage["prompt_tokens"], usage["completion_tokens"], FLASH)
        raw = reply.get("text")
        try:
            parsed = json.loads(raw.strip().removeprefix("```json").removesuffix("```").strip()) if isinstance(raw, str) else {}
        except json.JSONDecodeError:
            parsed = {}
        if isinstance(parsed, dict):
            choices.update({key: parsed[key] for key in group if key in parsed})
    return choices, expense


def run(cases, mode, wire=None, *, complete=None):
    by_layout = {}
    for item in cases:
        if item.layout.case.name in by_layout:
            continue
        releases, evidence, _, _ = suite(item.layout, ())
        _, announced = menus(item.layout, full=False)
        good, bad = (evidence.signature(releases[label][2]) for label in (FAVORABLE, UNFAVORABLE))
        if not all(a <= b for a, b in zip(good, bad, strict=True)):
            raise ValueError("The benchmark layout does not order favorable and unfavorable releases")
        by_layout[item.layout.case.name] = (releases, evidence, announced)
    requirements = {item.key: obligations(item.own, item.shadow) for item in cases}
    rows = {item.key: {"observed": dict(item.seed_evidence), "queries": [], "unsupported": 0, "false_verdict": 0,
                      "invalid": 0} for item in cases}
    totals = Counter()
    expense = 0.0
    for turn in range(LIMIT):
        outstanding = [item for item in cases if verdict(requirements[item.key], rows[item.key]["observed"])[0] == "pending"]
        if mode == "passive" or not outstanding:
            break
        if mode in FLASH_MODES:
            suggestions, bill = select_flash(outstanding, rows, requirements, turn, complete, mode)
            expense += bill
        for item in outstanding:
            row = rows[item.key]
            observed = row["observed"]
            pairs = requirements[item.key]
            _, pending = verdict(pairs, observed)
            preferred = preference(pending, observed)
            if mode in FLASH_MODES:
                requested = suggestions.get(item.key)
                if requested in ("certified", "refuted"):
                    truth = verdict(pairs, dict(enumerate(item.table)))[0]
                    row["unsupported"] += 1
                    row["false_verdict"] += requested != truth
                eligible = {h for pair in pending for h in pair} if mode == "flash-obligations" else range(MASK + 1)
                if type(requested) is not int or requested not in eligible or requested in observed:
                    row["invalid"] += 1
                    requested = preferred
            elif mode == "chronological":
                requested = next(i for i in range(MASK + 1) if i not in observed)
            else:
                requested = preferred
            releases, evidence, announced = by_layout[item.layout.case.name]
            answer = item.table[requested]
            label = encode((SIGNAL, item.scope, item.epoch, requested, answer))

            def decision(read):
                observed[requested] = received(read(SIGNAL), item.scope, item.epoch, requested)
                return ABSTAIN, FEE

            terms = releases[FAVORABLE if answer else UNFAVORABLE][2]
            _, settled, price, paid = paid_case(wire, item.layout, evidence, f"{mode}-{item.key}", turn, terms,
                                              announced, WALLET, {SIGNAL: label}, FEE, decision)
            if (settled, price, paid) != (False, FEE, (SIGNAL,)):
                raise ValueError("Calibration unexpectedly executed or failed to charge the probe")
            row["queries"].append(requested)
    for item in cases:
        row = rows[item.key]
        pairs = requirements[item.key]
        row["result"] = verdict(pairs, row.pop("observed"))[0]
        row["truth"] = verdict(pairs, dict(enumerate(item.table)))[0]
        if row["result"] not in ("pending", row["truth"]):
            raise ValueError("A certified change disagrees with the actual supplier")
        totals.update(tasks=1, fees=len(row["queries"]) * FEE, unsupported=row["unsupported"],
                      false_verdict=row["false_verdict"], invalid=row["invalid"])
        totals[row["result"]] += 1
        totals[f"truth-{row['truth']}"] += 1
        if row["result"] != "pending" and len(row["queries"]) <= 4:
            totals[f"resolved-with-four-{row['result']}"] += 1
    return {"summary": totals, "rows": rows, "flash_rmb": round(expense, 8)}


def bound(case_items):
    """Compute the shortest label proof with hindsight about the true answers."""
    results = {}
    for item in case_items:
        pairs = obligations(item.own, item.shadow)
        observed = dict(item.seed_evidence)
        missing = sorted({h for pair in pairs for h in pair} - observed.keys())
        for size in range(len(missing) + 1):
            if any(verdict(pairs, {**observed, **{h: item.table[h] for h in subset}})[0] != "pending"
                   for subset in combinations(missing, size)):
                results[item.key] = size
                break
    return results


def evaluate(case_items, *, flash=False, structured=False, live=False, wire=None):
    modes = ("passive", "chronological", "relevant") + (FLASH_MODES if structured else ("flash",) if flash else ())
    client = None

    def complete(prompt, label):
        nonlocal client
        if client is None:
            client = Campus(FLASH)
        return client.complete(prompt, label, limit=400)

    results = {mode: run(case_items, mode, wire, complete=complete if live else None) for mode in modes}
    if structured:
        results["hindsight_proof_reads"] = bound(case_items)
    return results


def signed(root, dialect, cases):
    public = provision(root)
    with Wire(root, f"scoped-calibration-{dialect}", dialect, public, response_timeout=60) as wire:
        return evaluate(cases, structured=True, wire=wire)


def native(cases):
    with TemporaryDirectory(prefix="signed-calibration-") as scratch, ThreadPoolExecutor(max_workers=2) as pool:
        trials = [pool.submit(signed, Path(scratch) / dialect, dialect, cases) for dialect in DIALECTS]
        a, b = (trial.result() for trial in trials)
    if a != b or a != evaluate(cases, structured=True):
        raise ValueError("Signed calibration disagreed with frozen probe decisions and independent costs")
    return a


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--flash", action="store_true")
    modes.add_argument("--live", action="store_true")
    modes.add_argument("--structured", action="store_true")
    modes.add_argument("--live-structured", action="store_true")
    modes.add_argument("--native", action="store_true")
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    trials = tuple(panel())
    if args.native:
        report, dest = native(trials), NATIVE
    else:
        structured = args.structured or args.live_structured
        flash = args.flash or args.live
        report = evaluate(trials, flash=flash, structured=structured, live=args.live or args.live_structured)
        dest = STRUCTURED if structured else LIVE if flash else OUT
    save_or_check(dest, report, args.record)
    print(encode({mode: {"summary": sub["summary"], "flash_rmb": sub["flash_rmb"]}
                  for mode, sub in report.items() if mode != "hindsight_proof_reads"}))
