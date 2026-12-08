"""Change only the quote on the same live prefix, then compare the paid plans."""

import argparse
from collections import Counter
from dataclasses import replace
import json

import vintage_queue_interactive_path_likelihood_experiment as study

REPORT = study.BASE.with_name("vintage_queue_interactive_fee_intervention.json")


def claim_costs(session, task, offer):
    cal = study.cal
    if offer["mean_after"] is None or not offer["new_proof"]:
        return None
    mask = session._mask | cal.bp.bits(session.compiler, offer["job"], offer["fields"])
    state = replace(session.state, paid=session.state.paid + offer["fee"] / session.clock)
    return cal.world_costs(session, task, state, mask)


def measure():
    bench, pair, cal = study.bench, study.pair, study.cal
    if bench.hashes() != bench.files.load(bench.SEAL):
        raise ValueError("The interactive environment registration changed")
    cfg = bench.files.load(bench.PROTOCOL)["conditions"]["train"]
    report = {str(fee): Counter() for fee in (3, 5, 9)}
    for fixture in bench.fixtures():
        for tariff in fixture.fees:
            session = fixture.session(cfg, tariff, (fixture.index, tariff, "intervention"))
            while not session.done:
                obs = session.observe()
                default, task = cal.first_paid(session, obs)
                if task is not None:
                    target = next(a for a in obs["actions"] if a["id"] == default)
                    for base in (a for a in obs["actions"] if a["kind"] == "claim"):
                        original = claim_costs(session, task, base)
                        if original is None:
                            continue
                        low = pair.run_paired(session, target, base)
                        if not low["matched"]:
                            raise ValueError("The reference low-price play must be comparable")
                        low_gross = low["saving"] * session.clock + base["fee"]
                        for fee, stats in report.items():
                            stats.update(offers=1)
                            alternate = pair.fork(session, fee)
                            alternate.claim_fee = int(fee)
                            offer = next((a for a in alternate.observe()["actions"] if a["kind"] == "claim"
                                          and a["turn_issued"] == base["turn_issued"]), None)
                            if offer is None:
                                stats.update(not_affordable=1)
                                continue
                            new = claim_costs(alternate, task, offer)
                            if new is None:
                                stats.update(no_reconstruction_plan=1)
                                continue
                            high = pair.run_paired(alternate, target, offer)
                            if not high["matched"]:
                                stats.update(no_matched_shadow=1)
                                continue
                            high_gross = high["saving"] * session.clock + offer["fee"]
                            stats.update(pairs=1, public_costs_changed=new != original,
                                         realized_gross_changed=high_gross != low_gross,
                                         only_fee_changed=high_gross == low_gross,
                                         buying_stops_paying=low["saving"] > 0. and high["saving"] <= 0.)
                            if new == original and high_gross != low_gross:
                                raise ValueError("Identical public cost tables disagree on realized gross")
                session.step(bench.env.scripted(obs, "adaptive"))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    result = measure()
    if args.record:
        study.bench.record(REPORT, result)
    elif result != study.bench.files.load(REPORT):
        raise ValueError("Same-prefix fee intervention did not reproduce")
    print(json.dumps(result, indent=2))
