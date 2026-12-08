"""Test model proposals in public decision states with invoice amounts from the replay."""

import argparse
import json

from campus_api import Campus, FLASH, cost
import finch_financial_loss_experiment as study


engine = study.engine
INPUT = study.REPORT.with_name("finch_financial_loss_model_cases.json")
REPLY = study.REPORT.with_name("finch_financial_loss_model_reply.json")
REPORT = study.REPORT.with_name("finch_financial_loss_model_report.json")


def prepare():
    spec, signatures, archives, _ = study.inputs()
    rows = [pair for records in archives.values() for pair in records]
    x, n, h, ss, si = signatures
    sheet, metadata, mixed = (spec["layouts"][name][0] for name in ("sheet", "metadata", "mixed"))
    joint = spec["layouts"]["mixed"][3]
    designs = [
        (-3, sheet, 4, {}, (), 1),
        (-1, metadata, 0, {}, (), 1),
        (0, joint, 0, {}, (), 1),
        (2, sheet, 2, {}, (), 1),
        (2, sheet, 2, {n: 1}, (), 1),
        (2, sheet, 2, {n: 1, x: 2, ss: 2}, (), 1),
        (9, metadata, 4, {x: 2, n: 3}, (), 1),
        (9, metadata, 4, {x: 2, n: 3, h: 4, ss: 3, si: 4}, (), 5),
        (11, joint, 4, {n: 4, h: 4}, (), 1),
        (11, joint, 4, {n: 4, h: 4}, (), 5),
        (2, sheet, 2, {n: 1, h: 1}, (n, ("point", "sheet_here")), 1),
        (11, joint, 4, {n: 4, h: 4}, (h, ("point", "sheet_here")), 5),
        (2, metadata, 2, {x: 2, h: 2}, (h, ("point", "filename")), 1),
        (4, joint, 4, {x: 2, n: 2}, (), 2),
        (8, sheet, 4, {x: 4, ss: 4}, (), 5),
        (9, mixed, 4, {}, (x, ("point", "row_here")), 1),
    ]
    cases, targets = {}, {}
    for number, (saving, layout, limit, spent, observation, quote_price) in enumerate(designs, 1):
        example, = study.offers([next(p for p in rows if round(p[1]["saving"] * spec["invoice_ticks_per_unit"]) == saving)],
                                [layout], spec["invoice_ticks_per_unit"])
        prices = engine.Prices(2, 4, quote_price)
        actual = observation[0] if observation else n
        provider = engine.Provider(str(number), signatures, (example,), (actual,), prices)
        ledger = engine.Ledger(provider, provider.open(), engine.Policy("loss", limit, True))
        ledger.start(0)
        provider.start(0)
        ledger.exposure.update(spent)
        if observation:
            query = observation[1]
            ledger.read(provider.request(query), query)
        allowed = ledger.admissible(ledger.worlds)
        targets[str(number)] = list(allowed)
        cases[str(number)] = dict(required=example.required, cost_skip=example.skip, cost_claim_supported=example.supported,
                                  surcharge_unsupported=example.fee, compatible=ledger.worlds,
                                  ledger={w: ledger.exposure[w] for w in ledger.worlds if ledger.exposure[w]},
                                  limit=limit, decision_quote_price=prices.decision)
    prompt = (
        'An execution harness must certify two invoice actions. For every case list ALL safe actions, in the order '
        'skip then claim, and return [] when neither is safe without new evidence. Return just one JSON object, keyed '
        'by case number, without prose. Only the compatible backend profiles matter. Skip costs cost_skip. Claim costs '
        'cost_claim_supported if every required function is OK in that profile; otherwise it costs cost_skip plus '
        'surcharge_unsupported. The regret of an action is its cost minus the cheaper of the two actions in that SAME '
        'profile. An action is safe if ledger[profile] plus that regret is less than or equal to limit for EVERY '
        'compatible profile. Missing ledger entries are zero. Do not spend the decision quote price in this calculation. '
        'Profile signature table: ' + json.dumps(signatures, sort_keys=True) + '. Cases: ' +
        json.dumps(cases, sort_keys=True))
    return json.loads(json.dumps(dict(prompt=prompt, cases=cases, expected=targets)))


def measure(sample, raw):
    try:
        output = json.loads(raw["text"].strip().removeprefix("```json").removesuffix("```"))
    except (ValueError, KeyError, AttributeError):
        output = {}
    if not isinstance(output, dict):
        output = {}
    scores = {}
    for case, allowed in sample["expected"].items():
        value = output.get(case)
        valid = isinstance(value, list) and all(a in engine.ACTIONS for a in value)
        claimed = value if valid else []
        scores[case] = dict(exact=valid and claimed == allowed, unsafe=[a for a in claimed if a not in allowed],
                            omitted=[a for a in allowed if a not in claimed], parsed=valid)
    return dict(scores=scores, exact=sum(s["exact"] for s in scores.values()),
                unsafe_cases=sum(bool(s["unsafe"]) for s in scores.values()), cases=len(scores),
                model=raw["model"], cost_rmb=cost(raw["usage"]["prompt_tokens"], raw["usage"]["completion_tokens"], FLASH))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    options = cli.add_mutually_exclusive_group()
    options.add_argument("--prepare", action="store_true")
    options.add_argument("--live", action="store_true")
    args = cli.parse_args()
    if args.prepare:
        study.save(INPUT, prepare())
    elif args.live:
        sample = study.load(INPUT)
        if sample != prepare():
            raise ValueError("Model sample differs from the archived cases")
        if not REPLY.exists():
            answer = Campus(FLASH).complete(sample["prompt"], "finch-financial-decision-certification", limit=512)
            study.save(REPLY, answer)
        result = measure(sample, study.load(REPLY))
        study.save(REPORT, result)
        print(json.dumps(result))
    else:
        result = measure(study.load(INPUT), study.load(REPLY))
        if result != study.load(REPORT):
            raise ValueError("The model result did not reproduce")
        print(json.dumps(result))
