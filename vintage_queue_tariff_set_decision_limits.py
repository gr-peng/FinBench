"""Bound the current decision value of all available factual invoice copies."""

import argparse
from itertools import groupby
import json

import numpy as np

import vintage_queue_growth_window as growth
import vintage_queue_tariff_open_grammar as language
import vintage_queue_tariff_set_decision as sets
import vintage_queue_tariff_set_decision_experiment as study
import vintage_queue_tariff_synthesis as synth

OUT = study.SUMMARY.with_name("vintage_queue_tariff_set_decision_limits.json")


def complete_loss(regrets, all_responses):
    """Worst-case regret after free, exact access to every currently payable invoice."""
    _, labels = np.unique(all_responses, axis=0, return_inverse=True)
    return max(float(regrets[:, labels == i].max(axis=1).min()) for i in np.unique(labels))


def first_disagreement(market, trace, actual, cfg):
    grammar = synth.Grammar(synth.library())
    candidates = np.array([language.semantic_vector(x) for x in grammar.formulas], dtype=np.int16)
    visible, records = [], {}
    launched = False
    for day, today in groupby(zip(market, trace, strict=True), key=lambda p: p[0].day):
        staged = []
        for case, logged in today:
            if bool(logged["reach"]) != launched:
                raise ValueError("The stored rollout and ambiguity analysis disagree about the repair date")
            if launched and len(candidates):
                costs = sets.action_costs(case.public, candidates)
                regrets = costs - costs.min(axis=0)
                current = float(regrets.max(axis=1).min())
                if current > 1e-9:
                    positions = [sets.INDEX[x] for x in records]
                    after = complete_loss(regrets, candidates[:, positions])
                    truth = np.array(language.semantic_vector(actual))
                    present = bool(np.any(np.all(candidates == truth, axis=1)))
                    options = [candidates[:, i] for i in positions]
                    plans = {str(fee): [sets.assess(regrets, options, fee, d, "minimax").query is not None
                                        for d in (1, 2)] for fee in cfg["fees"]}
                    return dict(day=day, models=len(candidates), factual_coordinates=len(records),
                                prior_bound=current, free_history_bound=after,
                                history_value=current - after, truth_present=present, query=plans)
            a = logged["chose"]
            delay = case.delays[a]
            cost = actual.fee(delay)
            if abs(logged["operational"] - (case.base[a] + cost)) > 1e-7:
                raise ValueError("A factual billing receipt does not reproduce its archived cost")
            staged.append((study.audit.Invoice(delay, cost // cfg["width"]), cost))
        for bill, exact in staged:
            visible.append(bill)
            records[bill.delay] = exact
            candidates = sets.restrict(candidates, bill.delay, bill.bucket, cfg["width"])
        if not len(candidates) and not launched and len(records) >= cfg["minimum_inputs"]:
            candidates = sets.compiled(visible, cfg["width"])
            if len(candidates):
                launched = True
    return None


def evaluate():
    for path, digest in study.files.load(study.SEAL).items():
        if study.files.sha((study.ROOT / path).read_bytes()) != digest:
            raise ValueError(f"Identifiability diagnostic input changed: {path}")
    cfg = study.files.load(study.PROTOCOL)
    manifest = study.files.load(study.MANIFEST)
    base_study = study.prior.prior
    parent = base_study.prior.prior.prior.prior
    pconf, cconf, qconf, _, base = parent.configs()
    qconf |= {"seed": cfg["seed"]}
    releases = study.files.load(base_study.queue.prior.PARENT.parent.prior.prior.PROTOCOL)["receiver_vintages"]
    source = {c: tuple(growth.editions(study.archive.philly.archive, c, row, releases))
              for c, row in manifest["assets"].items()}
    service = base_study.queue
    data = {k: tuple(service.archived_batches(qconf, base, source, releases, k)) for k in qconf["macro_profiles"]}
    data["edgar"] = tuple(sorted(service.sec_batches(qconf, base), key=lambda b: b.authority.split("/")[1]))
    trace = study.files.load(study.TRACE)
    output = {}
    fee = cfg["fees"][0]
    for term, layout in (("early", pconf["early_layout"]), ("late", qconf["layouts"]["elastic"])):
        for name, cases in data.items():
            sec = name == "edgar"
            days = tuple(b.authority.split("/")[1] if sec else b.authority for b in cases)
            receiver = parent.Receiver(pconf, cconf, qconf, base, layout, cases, (name,) * len(cases))
            market = base_study.prior.collect(receiver, days, ((0, 1), tuple(layout["exports"])))
            for style, actual in study.TRUTH.items():
                tag = f"{name}/{term}/{style}/fee{fee}"
                output[tag] = first_disagreement(market, trace[tag]["set"], actual, cfg)
    return dict(source=study.files.sha(study.SEAL.read_bytes()), profiles=output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    result = json.loads(json.dumps(evaluate()))
    if args.record:
        study.record(OUT, result)
    elif result != study.files.load(OUT):
        raise ValueError("Available-invoice upper bound did not reproduce")
    print(f"Verified observation limits in {len(result['profiles'])} archive panels")
