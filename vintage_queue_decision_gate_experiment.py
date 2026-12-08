"""Train and test action-cost calibration and a purchased deployment signal."""

import argparse
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import groupby
import json
from math import isfinite

from campus_api import Campus, FLASH, cost
import vintage_queue_decision_gate as gate
import vintage_queue_transport_experiment as parent

ROOT, files, record, archive = parent.ROOT, parent.files, parent.record, parent.archive
NAME = "vintage_queue_decision_gate"
PROTOCOL = parent.PROTOCOL.with_name(f"{NAME}_protocol.json")
FIT = parent.FIT.with_name(f"{NAME}_fit.json")
RESPONSES = parent.RESPONSES.with_name(f"{NAME}_responses.json")
MANIFEST = parent.MANIFEST.with_name(f"{NAME}_sources.json")
SUMMARY = parent.SUMMARY.with_name(f"{NAME}_summary.json")
TRACE = parent.TRACE.with_name(f"{NAME}_traces.json.gz")
SEAL = parent.SEAL.with_name(f"{NAME}_sha256.json")


@dataclass(frozen=True)
class Rule:
    learning: str
    purchase: str = "none"
    downside: int = 1
    audit: int = 0
    oracle: bool = False


def registration():
    paths = (PROTOCOL, parent.SEAL, ROOT / f"{NAME}.py", ROOT / f"{NAME}_experiment.py")
    return {str(p.relative_to(ROOT)): files.sha(p.read_bytes()) for p in paths}


def choices(cfg):
    return {
        "A": Rule("absolute"),
        "B": Rule("decision"),
        "C": Rule("decision", "value"),
        "D": Rule("decision", "value", 2),
        "E": Rule("decision", "value", audit=cfg["after_audit_cap"]),
        "F": Rule("absolute", "value"),
    }


def controls(cfg):
    return {
        "fifo": Rule("fifo"),
        "reorder": Rule("reorder"),
        "untrained": Rule("raw"),
        "untrained_value": Rule("raw", "value"),
        "absolute": Rule("absolute"),
        "absolute_value": Rule("absolute", "value"),
        "decision": Rule("decision"),
        "decision_value": Rule("decision", "value"),
        "decision_entropy": Rule("decision", "entropy"),
        "decision_forced_stamp": Rule("decision", "stamp"),
        "decision_double_downside": Rule("decision", "value", 2),
        "decision_after_audit": Rule("decision", "value", audit=cfg["after_audit_cap"]),
        "oracle_history": Rule("decision", "value", oracle=True),
    }


def learn(rule, history, cfg):
    if rule.learning in ("fifo", "reorder", "raw"):
        return {"fifo": float("inf"), "reorder": -float("inf"), "raw": 0.0}[rule.learning]
    return gate.fit(history, rule.learning, cfg["min_history"], rule.downside)


def estimated_receipt_options(events, cached, age, fees, conditional, threshold, prior):
    offers = {}
    for tool in ("stamp", "quote"):
        law = gate.report_law(events, cached, age, tool)
        value, information = gate.probe_value(conditional, threshold, prior, law)
        offers[tool] = dict(fee=fees[tool], value=value, entropy=information,
                            net=value - fees[tool], law=law)
    return offers


def choose_receipt(policy, offers, cfg):
    if policy == "value":
        tool = max(offers, key=lambda k: offers[k]["net"])
        return tool if offers[tool]["net"] > 1e-9 else None
    if policy == "entropy":
        tool = max(offers, key=lambda k: offers[k]["entropy"] / offers[k]["fee"])
        return tool if offers[tool]["entropy"] / offers[tool]["fee"] >= cfg["entropy_floor"] else None
    return "stamp" if policy == "stamp" else None


def prequential(receiver, config, rule, dates):
    memory = deque(maxlen=config["window"])
    records = []
    engine = receiver.engine
    prior = engine.stationary
    for _, same_day in groupby(enumerate(dates), key=lambda row: row[1]):
        pending = []
        for i, date in same_day:
            threshold = learn(rule, memory, config)
            conditional = receiver.fingerprint(i).response[:2]
            original = gate.gain(conditional, prior)
            decision = gate.action(original, threshold)
            without_probe = decision
            probe, pre_fee, result = None, 0, None
            estimated = {}
            if rule.purchase != "none" and isfinite(threshold):
                cached, age = receiver.batches[i].probe[:2]
                estimated = estimated_receipt_options(engine.events, cached, age, engine.fees, conditional, threshold, prior)
                tool = choose_receipt(rule.purchase, estimated, config)
                if tool is not None:
                    offer = estimated[tool]
                    revealed = parent.contrast.sim.observation(receiver.batches[i].probe[2], tool)
                    _, normal, stale = next(row for row in offer["law"] if row[0] == revealed)
                    post = gate.base.posterior(prior, normal, stale)
                    decision = gate.action(gate.gain(conditional, post), threshold)
                    pre_fee = offer["fee"]
                    probe = dict(tool=tool, receipt=revealed, fee=pre_fee, posterior=post,
                                 estimated_net=offer["net"])
            factual = receiver.run(i, decision)
            if rule.learning in ("absolute", "decision") and not rule.oracle:
                result = receiver.audit(i, decision, rule.audit, "targeted")
            first = receiver.run(i, "fifo")["objective"]
            second = receiver.run(i, "reorder")["objective"]
            delta = first - second
            if result is not None:
                lo, hi = result["bounds"]
                if not lo <= delta <= hi:
                    raise ValueError("Paired cost falls outside the gate's visible evidence")
                pending.append(gate.Outcome(original, (lo, hi)))
            elif rule.oracle:
                pending.append(gate.Outcome(original, (delta, delta)))
            attained = factual["objective"]
            cost_without = first if without_probe == "fifo" else second
            records.append(dict(authority=factual["authority"], date=date, action=decision,
                                conditional=conditional, score=original,
                                cutoff=threshold if isfinite(threshold) else ("always" if threshold < 0 else "never"),
                                audit=result, probe=probe, no_probe_action=without_probe, visible_history=len(memory),
                                factual_cost=attained, true_gain=delta,
                                probe_standalone_value=cost_without - attained - pre_fee if probe else 0,
                                verified=sum(t["result"]["verified"] for t in factual["tasks"]),
                                offers={k: {name: v for name, v in value.items() if name != "law"}
                                        for k, value in estimated.items()}))
        memory.extend(pending)
    return records


def summarize(records):
    total = Counter()
    for r in records:
        audit, probe = r["audit"], r["probe"]
        past_receipts = audit["fee"] if audit else 0
        current_receipt = probe["fee"] if probe else 0
        total["batches"] += 1
        total["execution_cost"] += r["factual_cost"]
        total["net_cost"] += r["factual_cost"] + past_receipts + current_receipt
        total["verified"] += r["verified"]
        total["probes"] += probe is not None
        total["changed_by_probe"] += r["action"] != r["no_probe_action"]
        total["probe_before_cost"] += current_receipt
        total["audit_after_cost"] += past_receipts
        total["probe_net_value"] += r["probe_standalone_value"]
        selected = r["action"] == "reorder"
        total["reorders"] += selected
        total["harmful_reorders"] += selected and r["true_gain"] < 0
        total["wrong_enable_cost"] += max(-r["true_gain"], 0) if selected else 0
        total["missed_gain"] += max(r["true_gain"], 0) if not selected else 0
        total["interval_width"] += audit["bounds"][1] - audit["bounds"][0] if audit else 0
    return dict(total)


def develop(cfg, pconf, cconf, qconf, base):
    n = cfg["synthetic_batches"]
    bank = {key: tuple(parent.queue_study.synthetic(qconf, base, key))[:n] for key in ("shared", "broken")}
    output = {}
    for label, cases in (("shared", bank["shared"]), ("broken", bank["broken"]),
                         ("switch", bank["shared"][:n//2] + bank["broken"][n//2:])):
        receiver = parent.Receiver(pconf | {"seed": cfg["seed"]}, cconf, qconf, base,
                                   qconf["layouts"]["elastic"], cases, ("synthetic",) * len(cases))
        result = output[label] = {}
        for letter, rule in choices(cfg).items():
            total = summarize(prequential(receiver, cfg, rule, tuple(range(len(cases)))))
            result[letter] = [total[k] for k in ("net_cost", "probe_before_cost", "audit_after_cost",
                                                "wrong_enable_cost", "missed_gain")]
    return output


def ask(client, saved, stage, prompt):
    if stage not in saved:
        if client is None:
            raise ValueError(f"Missing the stored response for {stage}")
        answer = client.complete(prompt, f"vintage-queue-decision-gate/{stage}", limit=20)
        saved[stage] = dict(prompt=prompt, response=answer)
        files.save(RESPONSES, saved)
        print(f"Archived action calibration response {stage}", flush=True)
    if saved[stage]["prompt"] != prompt:
        raise ValueError("Response does not match the registered calibration experiment")
    text = (saved[stage]["response"]["text"] or "").strip()
    return text if text in ("A", "B", "C", "D", "E", "F") else None


def freeze(cfg, client=None):
    pconf, cconf, qconf = files.load(parent.PROTOCOL), files.load(parent.contrast.PROTOCOL), files.load(parent.queue_study.PROTOCOL)
    base = files.load(parent.queue_study.prior.PARENT.PROTOCOL)
    saved = files.load(RESPONSES) if RESPONSES.exists() else {}
    prompt = (
        "Choose how to gate a financial task reordering policy. The outcome is FIFO cost minus reorder cost. "
        "The public forecast comes from two simulated modes. A fits the threshold by absolute forecast "
        "residual. B minimizes observed interval-valued wrong-action cost. C is B plus a receipt bought "
        "before deployment if its estimated decision value exceeds price. D is C with double weight on "
        "losses from wrongful reordering. E is C plus a paid receipt audit after deployment to tighten "
        "future labels. F is A with the same opportunity to buy before deployment as C. "
        "Every actual fee is charged. Reply with one letter A through F."
    )
    initial = ask(client, saved, "initial", prompt)
    board = develop(cfg, pconf, cconf, qconf, base)
    repair = ask(client, saved, "repair", prompt + " Synthetic development only. Each row is [net cost, before fees,"
                 " after fees, wrongful reorder cost, missed gain]. Select lowest total net cost. "
                 + json.dumps(board, separators=(",", ":"), sort_keys=True))
    best = min(choices(cfg), key=lambda k: (sum(row[k][0] for row in board.values()),
                                           sum(row[k][3] for row in board.values()), k))
    result = dict(registration=registration(), development=board,
                  chosen=dict(initial=initial or "B", repaired=repair or initial or "B", selected=best),
                  parsed=dict(initial=initial is not None, repair=repair is not None),
                  transcript=files.sha(RESPONSES.read_bytes()))
    record(FIT, result)
    return result


def download(cfg):
    if files.load(FIT)["registration"] != registration():
        raise ValueError("Freeze the deployment gate before obtaining archive evidence")
    with ThreadPoolExecutor(max_workers=2) as workers:
        assets = dict(workers.map(archive.philly.acquire, cfg["receivers"].items()))
    record(MANIFEST, dict(fit=files.sha(FIT.read_bytes()), assets=assets))
    print(f"Pinned {len(assets)} held decision gate workbooks", flush=True)


def panel(cfg, fit):
    manifest = files.load(MANIFEST)
    if manifest["fit"] != files.sha(FIT.read_bytes()) or set(manifest["assets"]) != set(cfg["receivers"]):
        raise ValueError("The frozen gate and held archives do not agree")
    pconf = files.load(parent.PROTOCOL) | {"seed": cfg["seed"]}
    cconf, qconf = files.load(parent.contrast.PROTOCOL), files.load(parent.queue_study.PROTOCOL) | {"seed": cfg["seed"]}
    base = files.load(parent.queue_study.prior.PARENT.PROTOCOL)
    versions = files.load(parent.queue_study.prior.PARENT.parent.prior.prior.PROTOCOL)["receiver_vintages"]
    books = archive.editions(manifest["assets"], versions)
    proposals = controls(cfg) | {k: choices(cfg)[v] for k, v in fit["chosen"].items()}
    data = {p: tuple(parent.queue_study.archived_batches(qconf, base, books, versions, p))
            for p in qconf["macro_profiles"]}
    data["edgar"] = tuple(sorted(parent.queue_study.sec_batches(qconf, base), key=lambda c: c.authority.split("/")[1]))
    layouts = {"late": qconf["layouts"]["elastic"], "early": pconf["early_layout"]}
    profiles, traces = {}, {}
    for layout, settings in layouts.items():
        for dataset, cases in data.items():
            sec = dataset == "edgar"
            dates = tuple(b.authority.split("/")[1] if sec else b.authority for b in cases)
            origins = tuple(b.authority.split("/")[0] if sec else "macro" for b in cases)
            receiver = parent.Receiver(pconf, cconf, qconf, base, settings, cases, origins)
            tag = f"{dataset}/{layout}"
            traces[tag], profiles[tag] = {}, {}
            for name, rule in proposals.items():
                rows = prequential(receiver, cfg, rule, dates)
                traces[tag][name], profiles[tag][name] = rows, summarize(rows)
    spent = {k: cost(row["response"]["usage"]["prompt_tokens"], row["response"]["usage"]["completion_tokens"], FLASH)
             for k, row in files.load(RESPONSES).items()}
    return dict(profiles=profiles, fit=fit, api_rmb=spent), traces


def run(args):
    cfg = files.load(PROTOCOL)
    if args.live or args.fit:
        freeze(cfg, Campus(FLASH) if args.live else None)
    elif args.download:
        download(cfg)
    else:
        result, paths = panel(cfg, freeze(cfg))
        record(SUMMARY, json.loads(json.dumps(result)))
        record(TRACE, json.loads(json.dumps(paths)))
        assets = tuple(archive.philly.archive.RAW / row["file"] for row in files.load(MANIFEST)["assets"].values())
        pins = (FIT, RESPONSES, MANIFEST, SUMMARY, TRACE, *assets, *(ROOT / p for p in registration()))
        seals = {str(p.relative_to(ROOT)): files.sha(p.read_bytes()) for p in pins}
        if args.record:
            record(SEAL, seals)
        elif seals != files.load(SEAL):
            raise ValueError("The action calibration replay differs from its frozen results")
        print(f"Verified {sum(p['fifo']['batches'] for p in result['profiles'].values())} decision calibration batches",
              flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group()
    for flag in ("live", "fit", "download", "record"):
        options.add_argument(f"--{flag}", action="store_true")
    run(parser.parse_args())
