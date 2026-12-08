"""Fit grouped gross-fee calibration and validate it in the interactive environment."""

import argparse
from calendar import monthrange
from collections import Counter
from dataclasses import asdict, replace
from datetime import date
import json

import vintage_queue_interactive_calibration as cal
import vintage_queue_interactive_claim_pairs as pair
import vintage_queue_interactive_experiment as bench

NAME = "vintage_queue_interactive_calibration"
CFG = bench.PROTOCOL.with_name(f"{NAME}_protocol.json")
FEATURED = bench.SUMMARY.with_name(f"{NAME}_pairs.json")
RESULT = bench.SUMMARY.with_name(f"{NAME}_summary.json")
TRACE = bench.SUMMARY.with_name(f"{NAME}_traces.json.gz")
SEAL = bench.SUMMARY.with_name(f"{NAME}_sha256.json")


def prepare():
    if bench.hashes() != bench.files.load(bench.SEAL):
        raise ValueError("The registered interactive benchmark changed")
    old = bench.files.load(pair.REPORT)
    if old["source"] != bench.files.sha(bench.SEAL.read_bytes()):
        raise ValueError("The original paid pairs refer to a different protocol")
    contracts = bench.files.load(bench.PROTOCOL)["conditions"]
    items = []
    for fixture in bench.fixtures():
        for name in ("train", "price", "joint"):
            for tariff in fixture.fees:
                session = fixture.session(contracts[name], tariff, (fixture.index, name, tariff))
                while not session.done:
                    public = session.observe()
                    default, task = cal.first_paid(session, public)
                    if task is not None:
                        current = next(a for a in public["actions"] if a["id"] == default)
                        before = cal.world_costs(session, task, session.state, session._mask)
                        for offer in (a for a in public["actions"] if a["kind"] == "claim"):
                            feature = cal.context(session, task, offer, before)
                            if feature is None:
                                continue
                            measured = pair.run_paired(session, current, offer)
                            if not measured["matched"]:
                                raise ValueError("Publicly compatible paths did not execute in the paired world")
                            fee = offer["fee"]
                            gross = measured["saving"] * session.clock + fee
                            if not feature["minimum"] <= gross <= feature["maximum"]:
                                raise ValueError("Paid marginal cost is outside the public support")
                            items.append(dict(group=cal.workflow(fixture.scope[2], fixture.scope[3]),
                                              release=fixture.scope[2], index=fixture.index, contract=name,
                                              tariff=tariff, revision=public["revision"], fee=fee, gross=gross,
                                              next_gain=measured["saving"], feature=feature))
                    session.step(bench.env.scripted(public, "adaptive"))
    old_values = [(r["job"], r["contract"], r["tariff"], r["revision"], r["saving"]) for r in old["rows"]]
    new_values = [(r["index"], r["contract"], r["tariff"], r["revision"], r["next_gain"]) for r in items]
    if old_values != new_values:
        raise ValueError("The richer public features must match the original 571 recorded decisions")
    return items


def period(release):
    if len(release) == 4 and release[2] == "Q":
        year, month = 2000 + int(release[:2]), 3 * int(release[3])
        return year, month, monthrange(year, month)[1]
    parsed = date.fromisoformat(release)
    return parsed.year, parsed.month, parsed.day


def models(releases, features, cfg):
    recorded = [r for r in features if r["contract"] == cfg["training_contract"]]
    holdout, rolling = {}, {}
    for group, release in releases.items():
        holdout[group] = cal.fit([r for r in recorded if r["group"] != group], cfg["ridge_strength"])
        rolling[group] = cal.fit([r for r in recorded if period(r["release"]) < period(release)], cfg["ridge_strength"])
    return holdout, rolling


def engines(primary, dated):
    return dict(prior=cal.Calibration((), (), (), "raw", 0, 0), gross=primary, rolling=dated,
                guaranteed=cal.Calibration((), (), (), "guaranteed", 0, 0),
                frozen=replace(primary, mode="frozen") if primary.mode != "raw" else primary)


def log_scores(features, primary, dated):
    result = {}
    for row in features:
        candidates = engines(primary[row["group"]], dated[row["group"]])
        target = row["gross"]
        board = result.setdefault(row["contract"], {})
        for method, model in candidates.items():
            gross = model.estimate(row["feature"], row["fee"])
            selected = gross > row["fee"] + cal.bp.joint.EPS
            value = board.setdefault(method, Counter())
            value.update(rows=1, error=abs(gross - target), decisions=int(selected),
                         harmful=int(selected and row["next_gain"] < 0.),
                         payoff=row["next_gain"] if selected else 0.)
    return result


def replay(cfg, features):
    releases = {row["group"]: row["release"] for row in features}
    learned, dated = models(releases, features, cfg)
    empty = cal.Calibration((), (), (), "raw", 0, 0)
    rollouts, traces = {}, {}
    logfile = log_scores(features, learned, dated)
    base = bench.files.load(bench.TRACE)
    for fixture in bench.fixtures():
        group = cal.workflow(fixture.scope[2], fixture.scope[3])
        # Unrepresented groups may still encounter model-selected offers during rollout.
        primary = learned.get(group)
        if primary is None:
            fresh, sampled = models({group: fixture.scope[2]}, features, cfg)
            primary, chronological = fresh[group], sampled[group]
        else:
            chronological = dated.get(group, empty)
        candidates = engines(primary, chronological)
        exposed = {}
        for condition, contract in cfg["contracts"].items():
            for tariff in fixture.fees:
                key = f"{fixture.index}/{condition}/{tariff}"
                rows = traces.setdefault(key, {})
                board = rollouts.setdefault(condition, {})
                for method in cfg["policies"]:
                    session = fixture.session(contract, tariff, (key, method))
                    if method == "adaptive":
                        trace = bench.play(session, lambda o: bench.env.scripted(o, "adaptive"))
                    else:
                        trace = bench.play(session, lambda o: cal.choose(session, o, candidates[method]))
                    result = fixture.grade(session, tariff, exposed)
                    if method == "adaptive" and key in base and result != base[key]["adaptive"]["metrics"]:
                        raise ValueError("Interactive control changed")
                    board.setdefault(method, Counter()).update(rows=1, **result)
                    rows[method] = dict(metrics=result, actions=[c["choice"]["kind"] for c in trace])
        if (fixture.index + 1) % 25 == 0:
            print(f"Calibrated rollout {fixture.index + 1} financial jobs", flush=True)
    summary = dict(rollouts=rollouts, observed=logfile,
                   training={group: dict(grouped=asdict(learned[group]), chronological=asdict(dated[group]))
                             for group in releases})
    return summary, traces


def hashes():
    paths = (CFG, bench.SEAL, pair.REPORT, FEATURED, bench.ROOT / f"{NAME}.py",
             bench.ROOT / f"{NAME}_experiment.py", RESULT, TRACE)
    return {str(path.relative_to(bench.ROOT)): bench.files.sha(path.read_bytes()) for path in paths}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--prepare", action="store_true")
    modes.add_argument("--record", action="store_true")
    args = parser.parse_args()
    if args.prepare:
        data = prepare()
        bench.record(FEATURED, data)
        print(f"Finite public cost deltas verified for {len(data)} matched decisions")
    else:
        if not args.record and hashes() != bench.files.load(SEAL):
            raise ValueError("Archived interactive calibration changed")
        results, trace = json.loads(json.dumps(replay(bench.files.load(CFG), bench.files.load(FEATURED))))
        if args.record:
            bench.record(RESULT, results)
            bench.record(TRACE, trace)
            bench.record(SEAL, hashes())
        elif (results, trace) != (bench.files.load(RESULT), bench.files.load(TRACE)):
            raise ValueError("Interactive calibration failed to reproduce")
        print(f"Verified {sum(row['gross']['rows'] for row in results['rollouts'].values())} matched tariff conditions")
