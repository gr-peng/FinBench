"""Evaluate model choices on claim menus captured before a real acquisition."""

import argparse
from collections import Counter
import json
from unittest.mock import patch

from campus_api import Campus, FLASH, cost
import vintage_queue_byproduct_evidence_experiment as study

REQUESTS = study.SUMMARY.with_name(f"{study.NAME}_policy_requests.json")
RESPONSES = study.SUMMARY.with_name(f"{study.NAME}_policy_responses.json")
REPORT = study.SUMMARY.with_name(f"{study.NAME}_policy_report.json")


def capture():
    base = study.run.claim_choice
    cfg = study.files.load(study.PROTOCOL)
    cfg.update(policies=["pay_if_useful"], conditions=["striped4"])
    data = study.parent.parent.parent.old.prior
    assets = study.files.load(data.MANIFEST)
    groups, seen = Counter(), set()
    selected = []

    def collect(compiler, task, state, mask, offers, fee, cap, ticks, clock):
        result = base(compiler, task, state, mask, offers, fee, cap, ticks, clock)
        remaining = cap - state.paid
        old = study.run.plan_for(compiler, task, state, mask, remaining, ticks, clock)
        baseline = old.mean if old is not None else task[0].cost * clock
        options = []
        for i, offer in enumerate(offers, 1):
            after = mask | study.run.bits(compiler, offer.job, offer.fields)
            plan = study.run.plan_for(compiler, task, state, after, remaining - fee / clock, ticks, clock)
            options.append(dict(i=i, price=fee,
                                estimated_cost_after=round(plan.mean, 6) if plan else None,
                                worst_after=plan.worst if plan else None, new_proof=bool(after != mask)))
        answer = offers.index(result) + 1 if result is not None else 0
        position = "free" if not task[0].cost else "beneficial" if answer else "unused"
        item = dict(remaining=round(remaining * clock), step_paid=bool(task[0].cost),
                    baseline=round(baseline, 6), offers=options)
        signature = json.dumps(item, sort_keys=True)
        target = {"free": 2, "beneficial": 3, "unused": 3}
        if groups[position] < target[position] and signature not in seen:
            selected.append(dict(position=position, menu=item, answer=answer))
            groups[position] += 1
            seen.add(signature)
        return result

    with patch.object(study.run, "claim_choice", collect):
        for panel in data.prior.methods.prior.prior.panel_data(cfg, assets):
            study.panel_replay(panel, cfg)
            if len(selected) == 8:
                break
    if len(selected) != 8:
        raise ValueError(f"Expected eight distinct financial claim menus, found {groups}")
    return selected


def prompt(menus):
    return ("Return only a JSON array, giving the selected integer i for each independent menu, 0 for skip. "
            "All costs are in ticks. Skip on a free task; the system can reconsider after it runs. "
            "For a paid task, require new_proof, non-null continuation, and price plus worst_after within remaining. "
            "Among those, choose the smallest sum of price and estimated_cost_after if it is strictly "
            "below baseline; choose the largest i if eligible options tie. Skip otherwise. Menus: "
            + json.dumps(menus, separators=(",", ":")))


def prepare():
    captured = capture()
    items = {}
    for name, group in (("one", captured[:4]), ("two", captured[4:])):
        items[name] = dict(prompt=prompt([row["menu"] for row in group]), cases=group)
    study.record(REQUESTS, items)


def live():
    replies = study.files.load(RESPONSES) if RESPONSES.exists() else {}
    client = Campus(FLASH, flash_output_cap=1024)
    for name, question in study.files.load(REQUESTS).items():
        if name not in replies:
            active = question["prompt"]
            result = client.complete(active, "vintage-queue-byproduct-selection", limit=1024)
            replies[name] = dict(prompt=active, response=result)
            study.files.save(RESPONSES, replies)
            print(f"Archived byproduct selection menus {len(replies)}/2", flush=True)


def selection(text):
    for line in reversed((text or "").strip().splitlines()):
        try:
            proposal = json.loads(line)
        except ValueError:
            continue
        if type(proposal) is list and len(proposal) == 4 and all(type(value) is int for value in proposal):
            return proposal
    return []


def score():
    requests, responses = study.files.load(REQUESTS), study.files.load(RESPONSES)
    result = {}
    for key, group in requests.items():
        reply = responses[key]
        if reply["prompt"] != group["prompt"]:
            raise ValueError("Acquisition menus changed")
        provider = reply["response"]
        proposed = selection(provider["text"])
        expected = [row["answer"] for row in group["cases"]]
        result[key] = dict(expected=expected, proposed=proposed,
                           correct=sum(actual == guess for actual, guess in zip(expected, proposed)),
                           cost=cost(provider["usage"]["prompt_tokens"], provider["usage"]["completion_tokens"], FLASH),
                           finish=provider["finish_reason"])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--prepare", action="store_true")
    modes.add_argument("--live", action="store_true")
    modes.add_argument("--record", action="store_true")
    args = parser.parse_args()
    if args.prepare:
        prepare()
    elif args.live:
        live()
    else:
        result = score()
        if args.record:
            study.record(REPORT, result)
        elif result != study.files.load(REPORT):
            raise ValueError("Captured policy menu outcome changed")
        print(json.dumps(result, indent=2))
