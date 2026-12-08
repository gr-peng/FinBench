"""Use documentation forecasts to price evidence while preserving proof support."""

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from itertools import product
from random import Random

from campus_api import FLASH, Campus, cost
from financial_choice_release_belief import KINDS, Rule, truth_table
from financial_choice_release_frontier import encode
from financial_choice_route_transfer import billing, save_or_check
from financial_choice_rpc_experiment import ROOT
from finch_release_revalidation import commitment

OUT = ROOT / "financial_choice_release_priors_blind.json"
HOLDOUT_OUT = ROOT / "financial_choice_release_priors_language_holdout.json"
RAW = ROOT / "financial_choice_release_priors_replies"
WORDS = ("zero", "one", "two", "three", "four")
STYLES = ("procedure", "dispute", "partial")
HOLDOUT_STYLES = ("dated-range", "exceptions")


def catalogue():
    behavior = {}
    for spec in product(range(1, 5), KINDS, (False, True)):
        h = Rule(*spec)
        behavior.setdefault(truth_table(h), h)
    return {f"r{i:02d}": rule for i, rule in enumerate(behavior.values())}


RULES = catalogue()
CODE = {truth_table(rule): label for label, rule in RULES.items()}


def rule_note(rule, style):
    """Controlled operator language with direct, indirect, and incomplete cues."""
    window = WORDS[rule.horizon]
    gate = {
        "any": "a single paid read anywhere in the window puts the request in the marked bucket",
        "all": "the marked bucket is reached only when every slot in the window was a paid read",
        "odd": "starting in the unmarked bucket, each paid read flips the bucket once",
    }[rule.kind]
    notes = {
        "any": "filling the window is unnecessary; one marked slot is sufficient and zero is insufficient",
        "all": "leaving even a single slot unmarked fails the bucket test",
        "odd": "a pair of reads cancels at reconciliation; one left over changes the bucket",
    }[rule.kind]
    if style == "procedure":
        effect = "Do not use the favorable catalog from the marked bucket" if rule.quiet else (
            "Use the favorable catalog only from the marked bucket"
        )
        return f"Release procedure for the last {window} slots: {gate}. {effect}."
    if style == "dispute":
        effect = "Rejected the favorable release on a request in the marked bucket; approved an unmarked one" if rule.quiet else (
            "Rejected the favorable release on an unmarked request; approved a request in the marked bucket"
        )
        return f"Closed dispute on a {window}-slot trailing ledger. Counterparty ruled that {notes}. {effect}."
    if style == "partial":
        return f"Operator handoff: activity more than {window} slots back is ignored. " + (
            "A history of all quiet slots was eligible for the favorable catalog. Other cases were not inspected."
            if rule.bit(0) else "A history of all quiet slots was ineligible for the favorable catalog. Other cases were not inspected."
        )
    if style == "dated-range":
        calculation = {
            "any": "one funded row is sufficient for the test",
            "all": "the test fails if there is an unfunded row anywhere in the interval",
            "odd": "cross out funded rows in pairs; the test passes exactly when one funded row remains",
        }[rule.kind]
        result = ("Failure of the test preserves favorable terms" if rule.quiet
                  else "Passing the test preserves favorable terms")
        return (f"Current release is at ledger position 107. Use entries {107 - rule.horizon} through 106, inclusive. "
                f"Ignore earlier and current entries. This is the test: {calculation}. {result}.")
    if style == "exceptions":
        calculation = {
            "any": "funding the first empty position is enough; funding more positions does not change the category again",
            "all": "the category never changes while any eligible position is still unpaid",
            "odd": "funding one extra position always toggles the category",
        }[rule.kind]
        start = "favorable" if rule.quiet else "unfavorable"
        end = "unfavorable" if rule.quiet else "favorable"
        return (f"The first expired entry sits {rule.horizon + 1} places behind the current request, which is excluded. "
                f"Start with all eligible entries unpaid and classify the release as {start}. "
                f"On toggling from the starting category its terms become {end}. In the final recount, {calculation}.")
    raise ValueError(f"Unknown note style: {style}")


def packet(styles=STYLES):
    return {f"{label}/{style}": {"truth": label, "style": style, "note": rule_note(rule, style)}
            for label, rule in RULES.items() for style in styles}


def keyword(note):
    text = note.lower()
    horizon = next((i for i, word in enumerate(WORDS) if i and re.search(rf"\b{word}(?:-slot| slots)", text)), None)
    kind = next((kind for kind, clue in (("any", "single paid read"), ("all", "every slot"), ("odd", "flips the bucket"))
                 if clue in text), None)
    sign = (True if "do not use" in text or "was eligible" in text else
            False if "only from" in text or "was ineligible" in text else None)
    return {label: int(rule.horizon == horizon) * 2 + int(rule.kind == kind) * 2 + int(rule.quiet == sign) * 2
            for label, rule in RULES.items()}


def pattern(note):
    text = note.lower()
    horizon = next((i for i, word in enumerate(WORDS) if i and re.search(rf"\b{word}(?:-slot| slots)", text)), None)
    cues = {
        "any": ("a single paid read", "one marked slot is sufficient"),
        "all": ("every slot", "a single slot unmarked"),
        "odd": ("flips the bucket", "a pair of reads cancels"),
    }
    kind = next((kind for kind, phrases in cues.items() if any(phrase in text for phrase in phrases)), None)
    sign = (
        True if any(clue in text for clue in ("do not use", "was eligible", "release on a request in the marked"))
        else False if any(clue in text for clue in ("only from", "was ineligible", "release on an unmarked"))
        else None
    )
    return {label: 10 if all(expected is None or actual == expected for actual, expected in
                             zip((rule.horizon, rule.kind, rule.quiet), (horizon, kind, sign), strict=True)) else 0
            for label, rule in RULES.items()}


def batches(cases):
    ids = list(cases)
    Random("operational-note-priors-opaque-v1").shuffle(ids)
    for offset in range(0, len(ids), 6):
        yield {f"note_{i + 173:03d}": key for i, key in enumerate(ids[offset:offset + 6], offset)}


def prompt(group):
    spec = {
        label: {"history_slots": rule.horizon, "bucket": rule.kind,
                "favorable_release_from": "unmarked" if rule.quiet else "marked"}
        for label, rule in RULES.items()
    }
    sample_id = "note_000" if "note_173" in group else "note_173"
    intro = (
        "You interpret informal supplier notes for a financial harness. Score supported hypotheses. "
        "The trailing history excludes the current action. In the any bucket, at least one slot is a paid read. "
        "In the all bucket, every trailing slot is a paid read. In the odd bucket, an odd number of trailing slots "
        "are paid reads. The history slot cap is an advertised maximum and redundant caps give equivalent rules. "
        "A note can leave several rules equally plausible. Reply with a JSON object keyed by item id. "
        'Each value is a sparse object mapping candidate ids to integer confidence points from 0 to 10. '
        "Give plausible alternatives comparable scores, and omit rules for which you see no support. "
        "A zero score never removes a rule. Use only ids from the catalogue. Example: "
        + encode({sample_id: {"r01": 7, "r09": 4}}) + ". "
        "Do not output commentary.\n"
    )
    return intro + encode({"catalogue": spec, "notes": group})


def model_scores(proposal):
    if isinstance(proposal, list):
        if any(not isinstance(item, dict) or len(item) != 1 for item in proposal):
            return None
        merged = {key: val for item in proposal for key, val in item.items()}
        if len(merged) != len(proposal):
            return None
        proposal = merged
    if not isinstance(proposal, dict) or not proposal or any(
        label not in RULES or type(value) is not int or not 0 <= value <= 10
        for label, value in proposal.items()
    ):
        return None
    return {label: proposal.get(label, 0) for label in RULES}


def replay_cards(cases, live=False, name="opaque"):
    RAW.mkdir(exist_ok=True)
    client = None
    replies = {}
    bills = []
    for offset, identifiers in enumerate(batches(cases)):
        group = {opaque: cases[key]["note"] for opaque, key in identifiers.items()}
        text = prompt(group)
        path = RAW / (commitment(text)[:22] + ".json")
        if not path.exists():
            if not live:
                raise FileNotFoundError(f"Missing frozen Flash request {path.name}")
            if client is None:
                client = Campus(FLASH, flash_output_cap=1024)
            billing.save(path, client.complete(text, f"release-prior-{name}-{offset}", limit=850))
        reply = billing.load(path)
        usage = reply["usage"]
        bills.append({"id": reply["billing_id"], "rmb": cost(usage["prompt_tokens"], usage["completion_tokens"], FLASH)})
        raw = reply.get("text")
        try:
            data = json.loads(raw.strip().removeprefix("```json").removesuffix("```").strip()) if isinstance(raw, str) else {}
        except json.JSONDecodeError:
            data = {}
        for opaque, key in identifiers.items():
            replies[key] = model_scores(data.get(opaque)) if isinstance(data, dict) else None
    return replies, bills


def masses(scores, *, steady=1, strength=1):
    # Forecast prior only. No model score can shrink the evidence-supported set.
    return {label: steady + strength * (scores or {}).get(label, 0) for label in RULES}


def analysis(cases, replies, bills):
    summary = defaultdict(Counter)
    items = {}
    for key, item in cases.items():
        model = replies[key]
        modes = {"uniform": masses(None), "keyword": masses(keyword(item["note"])),
                 "pattern": masses(pattern(item["note"])), "flash": masses(model)}
        for name, weights in modes.items():
            total = sum(weights.values())
            probability = weights[item["truth"]] / total
            top = max(weights.values())
            tied = sum(weight == top for weight in weights.values())
            true_on_top = weights[item["truth"]] == top
            summary[item["style"], name].update(
                cards=1, truth_probability=probability, log_loss=-math.log(probability),
                rank_accuracy=true_on_top / tied, invalid=name == "flash" and model is None,
                brier=sum((w / total - (rule == item["truth"])) ** 2 for rule, w in weights.items()),
            )
        items[key] = {**item, "model_scores": model, "masses": modes}
    totals = {f"{style}/{name}": {k: round(v, 8) for k, v in row.items()} for (style, name), row in summary.items()}
    return {"summary": totals, "cards": items, "api_usage": bills,
            "flash_rmb": round(sum(b["rmb"] for b in bills), 8)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--heldout", action="store_true")
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    cases = packet(HOLDOUT_STYLES if args.heldout else STYLES)
    replies, bills = replay_cards(cases, args.live, "holdout" if args.heldout else "opaque")
    result = analysis(cases, replies, bills)
    save_or_check(HOLDOUT_OUT if args.heldout else OUT, result, args.record)
    print(encode(result["summary"]))
