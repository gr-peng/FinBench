"""Learn a receipt-to-dispatch rule from normal and deliberately completed logs."""

import argparse
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from functools import partial
from itertools import groupby
import json
from math import isfinite
from random import Random

from campus_api import Campus, FLASH, cost
import vintage_queue_empirical_receipt_experiment as prior
from vintage_queue_empirical_receipt_diagnostic import visible_stamp
import vintage_queue_receipt_policy as learn

ROOT, files, record, archive = prior.ROOT, prior.files, prior.record, prior.archive
gate, queue = prior.gate, prior.queue_study
NAME = "vintage_queue_receipt_policy"
PROTOCOL = prior.PROTOCOL.with_name(f"{NAME}_protocol.json")
FIT = prior.FIT.with_name(f"{NAME}_fit.json")
RESPONSES = prior.RESPONSES.with_name(f"{NAME}_responses.json")
MANIFEST = prior.MANIFEST.with_name(f"{NAME}_sources.json")
SUMMARY = prior.SUMMARY.with_name(f"{NAME}_summary.json")
TRACE = prior.TRACE.with_name(f"{NAME}_traces.json.gz")
SEAL = prior.SEAL.with_name(f"{NAME}_sha256.json")


@dataclass(frozen=True)
class Policy:
    use: str
    reuse: bool = False
    complete: bool = False
    free_before: bool = False


def choices():
    return {
        "A": Policy("none"),
        "B": Policy("physical"),
        "C": Policy("midpoint", complete=True),
        "D": Policy("midpoint", reuse=True, complete=True),
        "E": Policy("robust", reuse=True, complete=True),
        "F": Policy("midpoint", reuse=True),
    }


def controls():
    menu = choices()
    return {
        "cutoff_no_read": Policy("fixed"),
        "cutoff_receipt": Policy("fixed_receipt"),
        "no_read": menu["A"],
        "physical": menu["B"],
        "physical_with_logs": Policy("physical", reuse=True, complete=True),
        "learn_paid_only": menu["C"],
        "learn_reuse": menu["D"],
        "learn_robust": menu["E"],
        "learn_passive_only": menu["F"],
        "learn_zero_price": replace(menu["D"], free_before=True),
    }


def registration():
    paths = (
        PROTOCOL, prior.SEAL, ROOT / f"{NAME}.py", ROOT / f"{NAME}_experiment.py",
        ROOT / "vintage_queue_empirical_receipt_diagnostic.py",
    )
    return {str(p.relative_to(ROOT)): files.sha(p.read_bytes()) for p in paths}


def stamp_bit(report):
    return int(report != gate.evidence.MATCH)


def laws(projections):
    output = {}
    for name, (site, results, fee) in zip(("side", "direct"), projections, strict=True):
        reports = {stamp_bit(y): (p, g) for y, p, g in results}
        output[name] = learn.Law(site, fee, reports[1][0], (reports[0][1], reports[1][1]))
    return output


def margin(score, history, gate_cfg, policy):
    if policy.use in ("fixed", "fixed_receipt") or len(history) < gate_cfg["min_history"]:
        return score - gate.fit(history, "decision", gate_cfg["min_history"])
    return score + sum(sum(row.limits) / 2 - row.score for row in history) / len(history)


def plan(mu, offers, memory, cfg, policy):
    values = {}
    for name, law in offers.items():
        if policy.free_before:
            law = replace(law, fee=0)
        slope, support = (law.slope, law.slope), 0
        if policy.use in ("midpoint", "robust"):
            history = memory[name]
            if not policy.complete:
                history = [row for row in history if row.report is not None]
            slope, support = learn.calibrate(law, history, cfg["prior_mass"], cfg["min_reports"])
        values[name] = learn.price(mu, law, slope, support, policy.use == "robust")
    pick = max(values, key=lambda arm: values[arm].net)
    return (pick if policy.use not in ("none", "fixed") and values[pick].net > 1e-9 else None), values


def charge_learning(receiver, i, factual, offers, known, bounds, cfg, policy, draws):
    observations, acquisitions = {}, {}
    for (name, law), draw in zip(offers.items(), draws, strict=True):
        reached = name in known
        reply, source = known.get(name), "before" if reached else None
        if not reached and policy.reuse and law.site is not None:
            ordinary = visible_stamp(factual, law.site)
            if ordinary is not None:
                reply, source = stamp_bit(ordinary), "ordinary"
        probability = cfg["completion_rate"] if policy.complete else 0.0
        reply, inclusion, bought = learn.completion(
            reply, probability, draw, lambda: stamp_bit(receiver.buy(i, law.site)),
        )
        observations[name] = learn.Row(law, bounds, reply, inclusion)
        acquisitions[name] = dict(
            report=reply, inclusion=inclusion, source="after" if bought else source,
            fee=law.fee if bought else 0,
        )
    return observations, acquisitions


def shadows(receiver, i, default, offers, values, mu, truth):
    """Paired scoring only, including a fixed-policy clairvoyant upper bound."""
    before = default == "reorder"
    payoffs = {}
    ceilings = {"original": 0, "learned": 0, "any_action": max(0, truth * (1 - 2 * before))}
    for name, law in offers.items():
        z = stamp_bit(receiver.buy(i, law.site))
        fixed = learn.price(mu, law, (law.slope, law.slope), 0)
        payoffs[name] = {
            "report": z, "original": truth * (fixed.actions[z] - before) - law.fee,
            "learned": truth * (values[name].actions[z] - before) - law.fee,
        }
        for style in ("original", "learned"):
            ceilings[style] = max(ceilings[style], payoffs[name][style])
    return payoffs, ceilings


def prequential(receiver, cfg, gate_cfg, policy, calendar):
    history = deque(maxlen=gate_cfg["window"])
    memory = {name: deque(maxlen=cfg["window"]) for name in ("side", "direct")}
    rng = Random(cfg["seed"])
    output = []
    for _, same_day in groupby(enumerate(calendar), key=lambda pair: pair[1]):
        pending = []
        for i, day in same_day:
            score, projections = receiver.hypothetical(i)
            offers = laws(projections)
            mu = margin(score, history, gate_cfg, policy)
            default = mode = gate.action(mu, 0)
            pick, values = plan(mu, offers, memory, cfg, policy)
            paid, observed = 0, {}
            if pick is not None:
                observed[pick] = stamp_bit(receiver.buy(i, offers[pick].site))
                mode = "reorder" if values[pick].actions[observed[pick]] else "fifo"
                paid = 0 if policy.free_before else offers[pick].fee
            factual = receiver.run(i, mode)
            limits = receiver.audit(i, mode, 0, "targeted")["bounds"]
            draws = tuple(rng.random() for _ in offers)
            observations, acquisitions = charge_learning(
                receiver, i, factual, offers, observed, limits, cfg, policy, draws,
            )
            pending.append((gate.Outcome(score, limits), observations))

            truth = receiver.run(i, "fifo")["objective"] - receiver.run(i, "reorder")["objective"]
            if not limits[0] <= truth <= limits[1]:
                raise ValueError("The settled bill interval must contain the paired cost contrast")
            effect = truth * (int(mode == "reorder") - int(default == "reorder"))
            shadow = shadows(receiver, i, default, offers, values, mu, truth) if cfg["shadows"] else None
            output.append(dict(
                authority=factual["authority"], day=day, default=default, mode=mode, bought=pick,
                before_fee=paid, learning=acquisitions, frozen_margin=mu if isfinite(mu) else None,
                payoff=effect - paid, execution=factual["objective"], label=limits, truth=truth,
                support={name: val.support for name, val in values.items()},
                intervals={name: val.slope for name, val in values.items()},
                maps={name: val.actions for name, val in values.items()}, shadow=shadow,
            ))
        for label, reports in pending:
            history.append(label)
            for name, row in reports.items():
                memory[name].append(row)
    return output


def summarize(rows):
    counts = Counter()
    for row in rows:
        learning = row["learning"]
        counts["batches"] += 1
        counts["before_reads"] += row["bought"] is not None
        counts["switched"] += row["default"] != row["mode"]
        counts["payoff"] += row["payoff"]
        counts["before_fee"] += row["before_fee"]
        for entry in learning.values():
            for name in ("after", "ordinary"):
                counts[f"{name}_reports"] += entry["source"] == name
            counts["after_fee"] += entry["fee"]
        counts["execution"] += row["execution"]
        if row["shadow"] is not None:
            _, ceilings = row["shadow"]
            for name, gain in ceilings.items():
                counts[f"ceiling_{name}"] += gain
            counts["new_profitable"] += ceilings["learned"] > 0 and ceilings["original"] == 0
            counts["model_profitable"] += ceilings["original"] > 0
    counts["cost"] = counts["execution"] + counts["before_fee"] + counts["after_fee"]
    return dict(counts)


def develop(cfg):
    pconf, cconf, qconf, gconf, base = prior.configs()
    count = cfg["synthetic_batches"]
    worlds = {name: tuple(queue.synthetic(qconf, base, name))[:count] for name in ("shared", "broken")}
    worlds["shift"] = worlds["shared"][:count // 2] + worlds["broken"][count // 2:]
    board = {}
    for name, cases in worlds.items():
        receiver = prior.Receiver(pconf, cconf, qconf, base, qconf["layouts"]["elastic"],
                                  cases, ("synthetic",) * len(cases))
        board[name] = {}
        for letter, policy in choices().items():
            totals = summarize(prequential(receiver, cfg, gconf, policy, range(len(cases))))
            board[name][letter] = [totals[k] for k in ("cost", "before_reads", "after_reports", "payoff")]
    return board


def freeze(cfg, client=None):
    history = files.load(RESPONSES) if RESPONSES.exists() else {}
    prompt = (
        "A scheduler chooses FIFO or reorder. It can read a paid binary receipt before execution. "
        "A follows a rolling bill-residual margin with no reads. B buys if the simulator's response-to-action "
        "map predicts net savings. C learns the response map using paid, 25%-randomized retrospective "
        "receipt completion on the settled vintage with inverse probabilities. D does C while reusing "
        "already exported ordinary receipts. E does D using the worst endpoint of feasible cost-gap "
        "intervals. F learns from ordinary receipts only, using the available cases. Every paid read "
        "counts, and current-batch late observations cannot change its actions. Select a single letter A–F."
    )
    first = ask(client, history, "initial", prompt)
    board = develop(cfg)
    repair = ask(client, history, "repair", prompt + " Synthetic cost table by scenario, cell = "
                 "[full cost, execution-time paid calls, retrospective paid calls, immediate net savings]. "
                 + json.dumps(board, separators=(",", ":"), sort_keys=True))
    selected = min(choices(), key=lambda k: (sum(panel[k][0] for panel in board.values()), k))
    result = dict(registration=registration(), development=board,
                  chosen=dict(initial=first or "A", repaired=repair or first or "A", selected=selected),
                  parsed=dict(initial=first is not None, repair=repair is not None),
                  transcript=files.sha(RESPONSES.read_bytes()))
    record(FIT, result)
    return result


def ask(client, history, stage, prompt):
    if stage not in history:
        if client is None:
            raise ValueError(f"No archived response at {stage}")
        response = client.complete(prompt, f"vintage-queue-receipt-policy/{stage}", limit=16)
        history[stage] = dict(prompt=prompt, response=response)
        files.save(RESPONSES, history)
    if history[stage]["prompt"] != prompt:
        raise ValueError("Archived receipt-policy prompt differs")
    parsed = (history[stage]["response"]["text"] or "").strip()
    return parsed if parsed in choices() else None


def download(cfg):
    if files.load(FIT)["registration"] != registration():
        raise ValueError("Freeze the receipt policies before acquiring held workbooks")
    with ThreadPoolExecutor(max_workers=2) as workers:
        assets = dict(workers.map(archive.philly.acquire, cfg["receivers"].items()))
    record(MANIFEST, dict(fit=files.sha(FIT.read_bytes()), assets=assets))
    print(f"Pinned {len(assets)} held receipt policy workbooks", flush=True)


def panel(cfg, fit, extra=None):
    manifest = files.load(MANIFEST)
    if manifest["fit"] != files.sha(FIT.read_bytes()) or set(manifest["assets"]) != set(cfg["receivers"]):
        raise ValueError("The held archives do not match the receipt policy freeze")
    pconf, cconf, qconf, gconf, base = prior.configs()
    qconf = qconf | {"seed": cfg["seed"]}
    releases = files.load(queue.prior.PARENT.parent.prior.prior.PROTOCOL)["receiver_vintages"]
    books = archive.editions(manifest["assets"], releases)
    data = {name: tuple(queue.archived_batches(qconf, base, books, releases, name))
            for name in qconf["macro_profiles"]}
    data["edgar"] = tuple(sorted(queue.sec_batches(qconf, base), key=lambda b: b.authority.split("/")[1]))
    history, profiles = {}, {}
    rules = controls() | {k: choices()[letter] for k, letter in fit["chosen"].items()}
    if extra:
        rules |= extra
    for contract, settings in (("late", qconf["layouts"]["elastic"]), ("early", pconf["early_layout"])):
        for name, cases in data.items():
            sec = name == "edgar"
            origins = tuple(b.authority.split("/")[0] if sec else "macro" for b in cases)
            dates = tuple(b.authority.split("/")[1] if sec else b.authority for b in cases)
            receiver = prior.Receiver(pconf, cconf, qconf, base, settings, cases, origins)
            tag = f"{name}/{contract}"
            execute = partial(prequential, receiver, cfg, gconf, calendar=dates)
            runs = {rule: execute(policy) for rule, policy in rules.items()}
            history[tag] = runs
            profiles[tag] = {rule: summarize(rows) for rule, rows in runs.items()}
    spending = {k: cost(r["response"]["usage"]["prompt_tokens"], r["response"]["usage"]["completion_tokens"], FLASH)
                for k, r in files.load(RESPONSES).items()}
    return dict(profiles=profiles, fit=fit, api_rmb=spending), history


def run(args):
    cfg = files.load(PROTOCOL)
    if args.live or args.fit:
        freeze(cfg, Campus(FLASH) if args.live else None)
        return
    if args.download:
        download(cfg)
        return
    result, history = panel(cfg, freeze(cfg))
    record(SUMMARY, json.loads(json.dumps(result)))
    record(TRACE, json.loads(json.dumps(history)))
    workbooks = tuple(archive.philly.archive.RAW / row["file"] for row in files.load(MANIFEST)["assets"].values())
    paths = (FIT, RESPONSES, MANIFEST, SUMMARY, TRACE, *workbooks, *(ROOT / p for p in registration()))
    sealed = {str(p.relative_to(ROOT)): files.sha(p.read_bytes()) for p in paths}
    if args.record:
        record(SEAL, sealed)
    elif sealed != files.load(SEAL):
        raise ValueError("The receipt policy benchmark does not reproduce")
    print(f"Verified {sum(p['no_read']['batches'] for p in result['profiles'].values())} receipt policy batches")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    flags = parser.add_mutually_exclusive_group()
    for name in ("live", "fit", "download", "record"):
        flags.add_argument(f"--{name}", action="store_true")
    run(parser.parse_args())
