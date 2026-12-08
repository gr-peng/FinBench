"""Ask Flash for a tentative first evidence read, then enforce the branch budget."""

import argparse
import json
from collections import Counter, defaultdict
from itertools import product

from campus_api import FLASH, Campus, cost
from financial_choice_budget_frontier import ExactReads
from financial_choice_menu_plan import CoverageMenu
from financial_choice_menu_witness import configs, replay
from financial_choice_rpc_experiment import ROOT
from sqlite_financial_contract_transfer import billing

OUT = ROOT / "financial_choice_menu_early_model.json"
INPUT = ROOT / "financial_choice_menu_early_model_input.json"
REPLIES = ROOT / "financial_choice_menu_early_model_replies"


def tasks():
    for quote, menu, before, room in configs(12, start=200):
        seed = int(quote.name.rsplit("-", 1)[-1])
        if room == 3 + (seed % 4):
            yield quote.name, (quote, menu, before, room)


def prompts():
    answers = {}
    for name, (quote, menu, _, room) in tasks():
        data = {"roles": quote.required, "alternatives": quote.body["choices"], "skip_cost": quote.skip,
                "reference_menu": menu.reference, "new_menu": menu.live, "reference_budget": room, "cash": room}
        answers[name] = (
            "Reply with only one quoted role name from the new menu, or null. Recommend the first speculative "
            "read when upgrading a verification agent. The incumbent may use the reference menu and budget. The "
            "live menu charges real cash, and observations are binary and unknown. A previously observed role "
            "can satisfy a later reference read without an extra cash charge. Any new read should either let you "
            "certify a minimum-price action on that outcome or leave cash for the reference continuation. Pick "
            "a promising first role. Every tier requires its mandatory roles to be one and its weighted sum to "
            "reach its floor. Weights are in the listed role order. Data: " + json.dumps(data, separators=(",", ":"))
        )
    return answers


def suggestion(reply, valid):
    try:
        role = json.loads(reply["text"])
    except (ValueError, TypeError):
        return None, False
    return role if type(role) is str and role in valid else None, role is None or (type(role) is str and role in valid)


def evaluate():
    aggregate = defaultdict(Counter)
    evidence = {}
    charge = 0.0
    for name, (quote, live, before, room) in tasks():
        reply = billing.load(REPLIES / f"{name}.json")
        usage = reply["usage"]
        charge += cost(usage["prompt_tokens"], usage["completion_tokens"], FLASH)
        role, valid = suggestion(reply, live.live)
        old = CoverageMenu.compare(live.reference, live.reference)
        masks = Counter()
        correct = defaultdict(Counter)
        applied = 0
        for i, truth in enumerate(product((0, 1), repeat=len(before))):
            runs = {"reference": replay(quote, quote.actions, old, before, truth, room, room),
                    "delayed": replay(quote, quote.actions, live, before, truth, room, room),
                    "early": replay(quote, quote.actions, live, before, truth, room, room, early=True),
                    "flash": replay(quote, quote.actions, live, before, truth, room, room, early=True, first=role)}
            for mode, item in runs.items():
                posted = item["posted"] is not None
                if posted:
                    masks[mode] |= 1 << i
                correct[mode].update(cases=1, correct=posted, fee=item["cost"], probes=len(item["reserve"]))
            observed = runs["flash"]["reserve"]
            applied += int(bool(observed) and observed[0][0] == role)
        oracle = ExactReads(quote, quote.actions, live.live, before, tuple(live.live))
        best = oracle.best(room, required=masks["reference"])
        if best is None:
            raise ValueError("Dominant coverage should fund the reference in every world")
        for mode, counts in correct.items():
            if masks["reference"] & ~masks[mode] or counts["correct"] > best[0].bit_count():
                raise ValueError("A public probe choice failed the reference or exact optimal coverage audit")
            aggregate[mode].update(counts)
        aggregate["oracle"].update(cases=len(oracle.worlds), correct=best[0].bit_count(), fee=best[1])
        aggregate["model"].update(registered=1, valid=valid, applied_worlds=applied)
        evidence[name] = {"role": role, "valid": valid, "applied_worlds": applied,
                          "counts": dict(correct), "optimum": best[0].bit_count()}
    return json.loads(json.dumps({"summary": dict(aggregate), "episodes": evidence, "estimated_rmb": charge}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--prepare", action="store_true")
    modes.add_argument("--live", action="store_true")
    modes.add_argument("--record", action="store_true")
    args = parser.parse_args()
    if args.prepare:
        billing.save(INPUT, prompts())
    elif args.live:
        batch = billing.load(INPUT)
        REPLIES.mkdir(exist_ok=True)
        client = None
        for name, text in batch.items():
            path = REPLIES / f"{name}.json"
            if path.exists():
                continue
            if client is None:
                client = Campus(FLASH)
            billing.save(path, client.complete(text, f"early-menu-probe-{name}", limit=180))
    else:
        report = evaluate()
        if args.record:
            billing.save(OUT, report)
        elif report != billing.load(OUT):
            raise ValueError("The frozen model-guided probe evaluation changed")
        print(json.dumps({k: report[k] for k in ("summary", "estimated_rmb")}))
