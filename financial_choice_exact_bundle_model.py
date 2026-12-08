"""Measure the cost of forcing a model's first acquisition under joint retention."""

import argparse
import json
from collections import Counter, defaultdict

from campus_api import FLASH, Campus, cost
from financial_choice_aggregate_exact_native import TRACES as LIVE
from financial_choice_aggregate_frontier_native import TRACES as OLD
from financial_choice_aggregate_frontier_native import panel
from financial_choice_exact_bundles import ExactBundles
from financial_choice_proof import UNKNOWN
from financial_choice_retry import RETRY_MENU_BUNDLE_TAIL, RETRY_TERMINAL_PLAN
from financial_choice_rpc_experiment import ROOT
from sqlite_financial_contract_transfer import billing

OUT = ROOT / "financial_choice_exact_bundle_model.json"
INPUT = OUT.with_name("financial_choice_exact_bundle_model_input.json")
REPLIES = ROOT / "financial_choice_exact_bundle_model_replies"


def layouts():
    result = {}
    for case in panel():
        if case.name.endswith("--live"):
            result.setdefault(case.bundle.quote.name, case)
    return result


def inputs():
    prompts = {}
    for layout, case in layouts().items():
        phase = case.phases[0]
        public = dict(quote=case.bundle.quote.body, actions=case.choices, live_rates=phase.coverage,
                      prior_rates=case.rates, offers=phase.catalog,
                      caps={"cash": case.ceiling, "ordinary": phase.ordinary, "premium": case.premium})
        prompts[layout] = (
            'Recommend the first paid evidence observation. Output one JSON string, either "read:ROLE" '
            'using live_rates or "aggregate:NAME" using offers, with no explanation. Observations are unknown. '
            "A tier qualifies if every mandatory role is 1 and the weighted sum of binary roles reaches the floor. "
            "The cost of an action is its cheapest qualifying tier, or skip plus its failure fee if none qualify. "
            "The cheapest action must be certified from the paid observations before settlement. "
            "A bundle discloses all of its roles and reduces cash, ordinary and premium balances by its price. "
            "An individual licensed observation uses cash only. Later observations may share facts already purchased. "
            "Prefer a first move that keeps effective options in every branch and resolves many possible worlds "
            "under all caps. These are the public terms: " + json.dumps(public, separators=(",", ":"))
        )
    return prompts


def protection():
    masks = defaultdict(int)
    old = {row["episode"]: row["modes"][RETRY_TERMINAL_PLAN] for row in billing.load(OLD)
           if row["episode"].endswith("--current")}
    for row in billing.load(LIVE):
        stem, _ = row["episode"].rsplit("--", 1)
        _, i = stem.rsplit("-", 1)
        if old[stem + "--current"]["correct"] or row["modes"][RETRY_MENU_BUNDLE_TAIL]["correct"]:
            masks[row["quote"]] |= 1 << int(i)
    return masks


def parse(reply, *, normalise=False):
    try:
        candidate = json.loads(reply)
    except (TypeError, ValueError):
        candidate = reply.strip() if normalise and isinstance(reply, str) else None
    if type(candidate) is str and ":" in candidate:
        return tuple(candidate.split(":", 1))
    if normalise and type(candidate) is dict and len(candidate) == 1:
        kind, name = next(iter(candidate.items()))
        if kind in ("read", "aggregate") and type(name) is str:
            return kind, name
    return "", ""


def evaluate(*, normalise=False):
    required = protection()
    results = {}
    totals = Counter()
    estimate = 0
    for layout, case in layouts().items():
        raw = billing.load(REPLIES / f"{layout}.json")
        kind, name = parse(raw["text"], normalise=normalise)
        phase = case.phases[0]
        planner = ExactBundles(case.bundle.quote, case.choices, (UNKNOWN,) * len(phase.after),
                               phase.coverage, phase.catalog)
        caps = (case.ceiling, phase.ordinary, case.premium)
        optimum = planner.best(caps, required[layout])
        candidate = planner.fixed_first(caps, kind, name)
        retained = planner.fixed_first(caps, kind, name, required=required[layout])
        guarded = retained if retained is not None else optimum
        unguarded = candidate if candidate is not None else optimum
        if guarded is None or required[layout] & ~guarded[0]:
            raise ValueError("The guarded model candidate regressed a protected settlement")
        lost = (required[layout] & ~unguarded[0]).bit_count()
        tally = {"worlds": len(planner.worlds), "protected": required[layout].bit_count(), "valid": candidate is not None,
                 "accepted": retained is not None, "unguarded_lost": lost,
                 "unguarded": unguarded[0].bit_count(), "guarded": guarded[0].bit_count(),
                 "optimum": optimum[0].bit_count(), "unguarded_fee": unguarded[1],
                 "guarded_fee": guarded[1], "optimum_fee": optimum[1]}
        totals.update(tally)
        results[layout] = {"proposal": [kind, name], **tally}
        use = raw["usage"]
        estimate += cost(use["prompt_tokens"], use["completion_tokens"], FLASH)
    return {"summary": dict(totals), "proposals": results, "estimated_rmb": estimate}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--prepare", action="store_true")
    modes.add_argument("--live", action="store_true")
    modes.add_argument("--record", action="store_true")
    parser.add_argument("--normalise", action="store_true")
    args = parser.parse_args()
    if args.prepare:
        billing.save(INPUT, inputs())
    elif args.live:
        REPLIES.mkdir(exist_ok=True)
        client = None
        for name, text in billing.load(INPUT).items():
            path = REPLIES / f"{name}.json"
            if path.exists():
                continue
            if client is None:
                client = Campus(FLASH)
            billing.save(path, client.complete(text, f"exact-bundle-first-{name}", limit=220))
    else:
        report = evaluate(normalise=args.normalise)
        output = OUT.with_name("financial_choice_exact_bundle_model_normalised.json") if args.normalise else OUT
        if args.record:
            billing.save(output, report)
        elif report != billing.load(output):
            raise ValueError("Frozen model first-move evaluation changed")
        print(json.dumps(report["summary"]))
