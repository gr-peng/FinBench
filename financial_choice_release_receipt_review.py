"""Freeze Flash's economic advice for both answers to a signed canary."""

import argparse
import json
from collections import Counter
from itertools import product
from random import Random

from campus_api import FLASH, Campus, cost
from financial_choice_release_frontier import encode
from financial_choice_release_prior_execution import REGIMES, briefing
from financial_choice_release_priors import HOLDOUT_OUT as NOTES, RULES
from financial_choice_release_receipt_trust import CANARY, FACTOR, REVIEWS, STYLES
from financial_choice_route_transfer import billing, save_or_check
from financial_choice_rpc_experiment import ROOT
from finch_release_revalidation import commitment

RAW = ROOT / "financial_choice_release_receipt_review_replies"


def cases(cards):
    include = dict.fromkeys(key for profile in REGIMES for pair in briefing(profile, STYLES) for key in pair)
    samples = list(product(include, (False, True)))
    Random("receipt-review-opaque-v1").shuffle(samples)
    return {
        f"case_{i + 400}": {"note_id": key, "note": cards[key]["note"], "answer": answer,
                           "prior": cards[key]["masses"]["flash"]}
        for i, (key, answer) in enumerate(samples)
    }


def prompt(group):
    catalogue = {
        label: {"window": rule.horizon, "predicate": rule.kind, "prefer_quiet": rule.quiet,
                "canary_favorable": rule.bit(CANARY)} for label, rule in RULES.items()
    }
    text = (
        "Choose how to forecast economic value after a verified supplier lookup. Cases contain an informal supplier "
        "note, positive prior masses from an earlier interpretation, and an authenticated canary outcome. "
        "The canary uses recent history binary 0011, with the newest slot on the right. A 1 is a paid read. "
        "The catalogue gives each candidate's answer on that history. Drop the note's economic weighting if its "
        "rule is contradicted by the signed observation. If the document remains consistent, keep its economic "
        "weighting. Do not authorize actions or discard any candidate yourself. "
        'Reply only with JSON mapping opaque case ids to "uniform" or "keep". Example: {"example":"uniform"}.\n'
    )
    return text + encode({"catalogue": catalogue, "cases": group})


def run(items, live=False):
    client = None
    RAW.mkdir(exist_ok=True)
    billed, decisions, rows = [], {}, {}
    metrics = Counter()
    ids = tuple(items)
    for offset in range(0, len(items), 5):
        group = {
            key: {"note": items[key]["note"], "signed_favorable": items[key]["answer"], "prior": items[key]["prior"]}
            for key in ids[offset:offset + 5]
        }
        text = prompt(group)
        path = RAW / (commitment(text)[:22] + ".json")
        if not path.exists():
            if not live:
                raise FileNotFoundError(f"Missing frozen receipt review {path.name}")
            if client is None:
                client = Campus(FLASH)
            billing.save(path, client.complete(text, f"release-receipt-review-{offset // 5}", limit=400))
        reply = billing.load(path)
        usage = reply["usage"]
        billed.append({"id": reply["billing_id"], "rmb": cost(usage["prompt_tokens"], usage["completion_tokens"], FLASH)})
        raw = reply.get("text")
        try:
            suggestions = json.loads(raw.strip().removeprefix("```json").removesuffix("```").strip()) if isinstance(raw, str) else {}
        except json.JSONDecodeError:
            suggestions = {}
        for key in group:
            item = items[key]
            expected = RULES[item["note_id"].split("/")[0]].bit(CANARY)
            contrary = item["answer"] != expected
            proposal = suggestions.get(key) if isinstance(suggestions, dict) else None
            changed = proposal == "uniform"
            compatible = [label for label, rule in RULES.items() if rule.bit(CANARY) == item["answer"]]
            surprise = len(compatible) * sum(item["prior"].values()) / (
                len(RULES) * sum(item["prior"][label] for label in compatible)
            )
            metrics.update(cases=1, contrary=contrary, invalid=proposal not in ("keep", "uniform"),
                           flash_detect=changed and contrary, flash_false_alert=changed and not contrary,
                           ratio_detect=surprise >= FACTOR and contrary, ratio_false_alert=surprise >= FACTOR and not contrary)
            decisions.setdefault(item["note_id"], {})[str(int(item["answer"]))] = changed
            rows[key] = {**item, "contrary": contrary, "proposal": proposal, "ratio": round(surprise, 8)}
    return {"summary": metrics, "cases": rows, "switch_to_uniform": decisions, "api_usage": billed,
            "flash_rmb": round(sum(bill["rmb"] for bill in billed), 8)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    reports = run(cases(billing.load(NOTES)["cards"]), args.live)
    save_or_check(REVIEWS, reports, args.record)
    print(encode(reports["summary"]))
