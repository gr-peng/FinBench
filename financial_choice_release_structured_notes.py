"""Extract semantic fields from supplier notes before scoring response-rule candidates."""

import argparse
import json
import math
from collections import Counter, defaultdict
from itertools import product

from campus_api import FLASH, Campus, cost
from financial_choice_release_belief import KINDS, Rule, truth_table
from financial_choice_release_frontier import encode
from financial_choice_release_priors import (
    CODE, HOLDOUT_OUT, HOLDOUT_STYLES, RULES, batches, masses, model_scores, prompt as candidate_prompt, rule_note,
)
from financial_choice_route_transfer import billing, save_or_check
from financial_choice_rpc_experiment import ROOT
from finch_release_revalidation import commitment

OUT = ROOT / "financial_choice_release_structured_notes.json"
BALANCED_OUT = ROOT / "financial_choice_release_structured_notes_balanced.json"
REVISION_TASKS = ROOT / "financial_choice_release_structured_note_revision_tasks.json"
REVISION_OUT = ROOT / "financial_choice_release_structured_notes_revision.json"
REVISION_CONTROL = ROOT / "financial_choice_release_structured_notes_revision_control.json"
RAW = ROOT / "financial_choice_release_structured_note_replies"
FENCE = chr(96) * 3


def prompt(group, balanced=False, single_source=False):
    example = {"note_ex": {"range": {"start": 12, "end": 14, "current": 15}, "expired_offset": None,
                           "window_length": None, "trigger": "odd", "favorable_when": "not_triggered"}}
    polarity = "If failure preserves favorable terms, use not_triggered. "
    if balanced:
        polarity = (
            "Read the operative favorable-terms sentence for each item. 'Passing the test preserves favorable terms' "
            "means triggered. 'Failure of the test preserves favorable terms' means not_triggered. "
            "For a starting-category note, an unfavorable start followed by favorable terms on toggling means triggered. "
            "A favorable start followed by unfavorable terms means not_triggered. "
        )
        example["note_ex_pass"] = {**example["note_ex"], "favorable_when": "triggered"}
    source = ("Each item may contain two versions. Use the operative circular alone for all fields. The archived "
              "circular is excluded from every field, even if it contains a clearer numeric range. " if single_source else "")
    return (
        "Extract explicit fields from each supplier note for a cash settlement simulator. "
        + source
        +
        "Reply with one JSON object keyed by input id. Return the inclusive range only when the note gives "
        "a start, end and current ledger position. Return expired_offset only when the note specifies how many slots "
        "behind the current request the first expired row sits. In that case give the quoted offset, without arithmetic. "
        "Return window_length only when the note states a length directly. Omit no keys and use null for unknowns. "
        "Trigger is any, all, odd, or null. Any means at least one funded row, all means every eligible row is funded, "
        "and odd means an extra funded row toggles the category or funded rows cancel in pairs. "
        "Favorable_when is triggered, not_triggered, or null. " + polarity
        + "Read each note independently. Example JSON " + encode(example) + "\nInput notes " + encode(group)
    )


def compile_support(record):
    required = {"range", "expired_offset", "window_length", "trigger", "favorable_when"}
    if not isinstance(record, dict) or required != record.keys():
        return None
    length, offset, interval = (record[key] for key in ("window_length", "expired_offset", "range"))
    dimensions = []
    if interval is not None:
        if not isinstance(interval, dict) or set(interval) != {"start", "end", "current"}:
            return None
        first, last, current = (interval[key] for key in ("start", "end", "current"))
        if any(type(i) is not int for i in (first, last, current)) or not first <= last == current - 1:
            return None
        dimensions.append(last - first + 1)
    if offset is not None:
        if type(offset) is not int:
            return None
        dimensions.append(offset - 1)
    if length is not None:
        if type(length) is not int:
            return None
        dimensions.append(length)
    if any(n not in (1, 2, 3, 4) for n in dimensions) or len(set(dimensions)) > 1:
        return None
    trigger, favorable = record["trigger"], record["favorable_when"]
    if trigger not in (*KINDS, None) or favorable not in ("triggered", "not_triggered", None):
        return None
    horizons = (dimensions[0],) if dimensions else (1, 2, 3, 4)
    triggers = (trigger,) if trigger is not None else KINDS
    directions = (favorable == "not_triggered",) if favorable is not None else (False, True)
    return {CODE[truth_table(Rule(h, k, q))] for h, k, q in product(horizons, triggers, directions)}


def load_replies(cards, live, balanced=False, *, labels=False, api=None, single_source=False):
    proposals, bills = {}, []
    for i, identifiers in enumerate(batches(cards)):
        group = {opaque: cards[key]["note"] for opaque, key in identifiers.items()}
        request = candidate_prompt(group) if labels else prompt(group, balanced, single_source)
        path = RAW / (commitment(request)[:22] + ".json")
        if not path.exists():
            if not live:
                raise FileNotFoundError(f"Missing frozen structured note reply {path.name}")
            if api is None:
                api = Campus(FLASH, flash_output_cap=1536)
            RAW.mkdir(exist_ok=True)
            label = "candidate" if labels else "instruction" if single_source else "balanced" if balanced else "typed"
            billing.save(path, api.complete(request, f"release-structured-note-{label}-{i}", limit=1400))
        reply = billing.load(path)
        usage = reply["usage"]
        bills.append({"id": reply["billing_id"],
                      "rmb": cost(usage["prompt_tokens"], usage["completion_tokens"], FLASH)})
        message = reply.get("text") or ""
        try:
            body = json.loads(message.strip().removeprefix(FENCE + "json").removesuffix(FENCE).strip())
        except (ValueError, AttributeError):
            body = {}
        for opaque, key in identifiers.items():
            answer = body.get(opaque) if isinstance(body, dict) else None
            proposals[key] = model_scores(answer) if labels else answer
    return proposals, bills


def evaluate(cards, proposals, bills):
    rows, totals = {}, defaultdict(Counter)
    for key, card in cards.items():
        support = compile_support(proposals[key])
        weights = {"flash": card["masses"]["flash"],
                   "typed-10": {label: 10 if label in (support or ()) else 1 for label in RULES},
                   "typed-100": {label: 100 if label in (support or ()) else 1 for label in RULES}}
        rows[key] = {"parsed": proposals[key], "support": sorted(support or ()), "masses": weights}
        for mode, masses in weights.items():
            winner = max(masses.values())
            tied = sum(value == winner for value in masses.values())
            probability = masses[card["truth"]] / sum(masses.values())
            totals[f"{card['style']}/{mode}"].update(
                cards=1, top_one=(masses[card["truth"]] == winner) / tied,
                log_loss=-math.log(probability), invalid=(support is None and mode.startswith("typed")),
            )
    summary = {k: {name: round(value, 8) for name, value in counts.items()} for k, counts in totals.items()}
    return {"summary": summary, "cards": rows, "api_usage": bills, "flash_rmb": sum(row["rmb"] for row in bills)}


def note_weights(cards, rule, epoch, mode):
    source = f"{CODE[truth_table(rule)]}/{HOLDOUT_STYLES[epoch % len(HOLDOUT_STYLES)]}"
    return {RULES[key]: weight for key, weight in cards[source]["masses"][mode].items()}


def revision_cards():
    tests = {"any": "At least one of those entries must be funded to satisfy the test.",
             "all": "The test is satisfied only if no eligible entry is unpaid.",
             "odd": "Cancel funded entries in pairs. The test is satisfied if one entry remains."}
    cards = {}
    for label, rule in RULES.items():
        older = Rule(rule.horizon % 4 + 1, KINDS[(KINDS.index(rule.kind) + 1) % len(KINDS)], not rule.quiet)
        archived = "Archived circular 41, retained for reconciliation only. " + rule_note(older, "dated-range")
        when = "fails" if rule.quiet else "succeeds"
        current = (f"Operative circular 42 supersedes circular 41 in full. Review exactly {rule.horizon} trailing "
                   f"entries, excluding this request. {tests[rule.kind]} Apply the favorable terms if the test {when}.")
        for style, sequence in (("archive-first", (archived, current)), ("current-first", (current, archived))):
            cards[f"{label}/{style}"] = {"truth": label, "style": style, "note": "\n".join(sequence)}
    return cards


def bind_revision(note, revision):
    prefix = f"Operative circular {revision} "
    operative = [line for line in note.splitlines() if line.startswith(prefix)]
    if len(operative) != 1:
        raise ValueError("Expected a single operative section under the revision manifest")
    return operative[0]


def revision_controls(cards, baseline, live):
    if baseline["manifest"] != commitment(cards):
        raise ValueError("The comparison belongs to a different revision corpus")
    api = Campus(FLASH, flash_output_cap=1536) if live else None
    compiled = {key: {**card, "masses": baseline["cards"][key]["masses"]} for key, card in cards.items()}
    bound = {key: {**card, "note": bind_revision(card["note"], 42)} for key, card in cards.items()}
    instructed, instruction_bills = load_replies(cards, live, balanced=True, api=api, single_source=True)
    routed, routed_bills = load_replies(bound, live, balanced=True, api=api)
    return {"manifest": baseline["manifest"], "summary": {
        "merged": baseline["summary"],
        "instruction": evaluate(compiled, instructed, instruction_bills)["summary"],
        "bound": evaluate(compiled, routed, routed_bills)["summary"],
    }, "cards": {key: {"instruction": instructed[key], "bound": routed[key]} for key in cards},
        "api_usage": instruction_bills + routed_bills,
        "flash_rmb": sum(bill["rmb"] for bill in instruction_bills + routed_bills)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--record", action="store_true")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--balanced", action="store_true")
    modes.add_argument("--revision", action="store_true")
    modes.add_argument("--revision-control", action="store_true")
    args = parser.parse_args()
    if args.revision_control:
        result = revision_controls(billing.load(REVISION_TASKS), billing.load(REVISION_OUT), args.live)
        save_or_check(REVISION_CONTROL, result, args.record)
        print(encode({"summary": result["summary"], "flash_rmb": result["flash_rmb"]}))
        raise SystemExit(0)
    if args.revision:
        cards = revision_cards()
        save_or_check(REVISION_TASKS, cards, args.record)
        api = Campus(FLASH, flash_output_cap=1536) if args.live else None
        direct, direct_bills = load_replies(cards, args.live, labels=True, api=api)
        typed, typed_bills = load_replies(cards, args.live, balanced=True, api=api)
        compiled = {key: {**card, "masses": {"flash": masses(direct[key])}} for key, card in cards.items()}
        result = evaluate(compiled, typed, direct_bills + typed_bills)
        result["manifest"] = commitment(cards)
        save_or_check(REVISION_OUT, result, args.record)
        print(encode({"summary": result["summary"], "flash_rmb": result["flash_rmb"]}))
        raise SystemExit(0)
    cards = billing.load(HOLDOUT_OUT)["cards"]
    result = evaluate(cards, *load_replies(cards, args.live, args.balanced))
    save_or_check(BALANCED_OUT if args.balanced else OUT, result, args.record)
    print(encode({"summary": result["summary"], "flash_rmb": result["flash_rmb"]}))
