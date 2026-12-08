"""Replay history selection for gate deployment under changing queue evidence."""

import argparse
from calendar import monthrange
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import groupby
import json

from campus_api import Campus, FLASH, cost
import vintage_queue_contrast_experiment as contrast
import vintage_queue_transport as sim

ROOT, files, record, archive = contrast.ROOT, contrast.files, contrast.record, contrast.archive
NAME = "vintage_queue_transport"
PROTOCOL = contrast.PROTOCOL.with_name(f"{NAME}_protocol.json")
FIT = contrast.FIT.with_name(f"{NAME}_fit.json")
RESPONSES = contrast.RESPONSES.with_name(f"{NAME}_responses.json")
MANIFEST = contrast.MANIFEST.with_name(f"{NAME}_sources.json")
SUMMARY = contrast.SUMMARY.with_name(f"{NAME}_summary.json")
TRACE = contrast.TRACE.with_name(f"{NAME}_traces.json.gz")
SEAL = contrast.SEAL.with_name(f"{NAME}_sha256.json")
queue_study = contrast.parent


@dataclass(frozen=True)
class Rule:
    metric: str
    statistic: str = "midpoint"
    radius: float | None = None
    audit: int = 0
    oracle: bool = False


def registration():
    paths = (PROTOCOL, contrast.SEAL, ROOT / f"{NAME}.py", ROOT / f"{NAME}_experiment.py")
    return {str(p.relative_to(ROOT)): files.sha(p.read_bytes()) for p in paths}


def choices(cfg):
    radius = cfg["support_radius"]
    return {
        "A": Rule("recent"),
        "B": Rule("geometry"),
        "C": Rule("gain"),
        "D": Rule("response"),
        "E": Rule("response", "lower", radius),
        "F": Rule("response", "lower", radius, cfg["audit_cap"]),
    }


def controls(cfg):
    return {
        "fifo": Rule("fifo"),
        "reorder": Rule("reorder"),
        "recent": Rule("recent"),
        "source": Rule("origin"),
        "geometry": Rule("geometry"),
        "gain_only": Rule("gain"),
        "forward_profiles": Rule("ordinary_response"),
        "all_profiles": Rule("response"),
        "response_radius": Rule("response", radius=cfg["support_radius"]),
        "response_lower": Rule("response", "lower", cfg["support_radius"]),
        "response_audit": Rule("response", "lower", cfg["support_radius"], cfg["audit_cap"]),
        "oracle_recent": Rule("recent", oracle=True),
        "oracle_geometry": Rule("geometry", oracle=True),
        "oracle_response": Rule("response", oracle=True),
    }


class Receiver(contrast.Receiver):
    def __init__(self, cfg, contrast_cfg, queue_cfg, base, layout, batches, origins):
        super().__init__(contrast_cfg | {"seed": cfg["seed"]}, queue_cfg, base, layout, batches)
        self.transport_cfg, self.origins = cfg, origins
        self.public_responses = sim.PublicResponses(self.compiled)
        self.fingerprints = {}

    def fingerprint(self, i):
        if i not in self.fingerprints:
            slots = queue_study.slots(self.batches[i], self.layout)
            response = self.public_responses.projected(slots, self.policies["fifo"], self.policies["reorder"])
            self.fingerprints[i] = sim.Fingerprint(self.origins[i], sim.geometry(slots), response, self.gain(i))
        return self.fingerprints[i]


def prequential(receiver, rule, days, *, initial=()):
    cfg = receiver.transport_cfg
    memory = deque(initial, maxlen=cfg["window"])
    rows = []
    for _, same_day in groupby(enumerate(days), key=lambda pair: pair[1]):
        pending = []
        for i, day in same_day:
            feature = receiver.fingerprint(i)
            if rule.metric in ("fifo", "reorder"):
                mode, sign, donors = rule.metric, None, ()
                audit = None
            else:
                sign, donors = sim.estimate(feature, [r[0] for r in memory], rule.metric, cfg["neighbors"],
                                            cfg["min_history"], rule.statistic, rule.radius)
                mode = "reorder" if sign is not None and sign > 1e-9 else "fifo"
                audit = None if rule.oracle else receiver.audit(i, mode, rule.audit, "targeted")
            factual = receiver.run(i, mode)
            actual = receiver.run(i, "fifo")["objective"] - receiver.run(i, "reorder")["objective"]
            if audit is not None:
                if not audit["bounds"][0] <= actual <= audit["bounds"][1]:
                    raise ValueError("An archived alternative violated its feasible-cost interval")
                pending.append((sim.History(feature, audit["bounds"]), factual["authority"], day))
            elif rule.oracle:
                pending.append((sim.History(feature, (actual, actual)), factual["authority"], day))
            stored = list(reversed(memory))
            neighbors = [dict(authority=stored[k][1], day=stored[k][2], distance=d) for k, d in donors]
            rows.append(dict(authority=factual["authority"], day=day, mode=mode, score=sign, neighbors=neighbors,
                             prior_donors=len(memory), audit=audit, cost=factual["objective"],
                             verified=sum(t["result"]["verified"] for t in factual["tasks"]),
                             realized_savings=actual, response=feature.response, model_gain=feature.gain))
        memory.extend(pending)
    return rows


def summarize(rows):
    sums = Counter()
    for row in rows:
        sums["batches"] += 1
        audit = row["audit"]
        fee = 0 if audit is None else audit["fee"]
        sums["net_cost"] += row["cost"] + fee
        sums["audit_fees"] += fee
        sums["verified"] += row["verified"]
        sums["reorders"] += row["mode"] == "reorder"
        sums["harmful_reorders"] += row["mode"] == "reorder" and row["realized_savings"] < 0
        sums["supported"] += row["score"] is not None
        sums["good_cases"] += row["realized_savings"] > 0
        sums["missed_gains"] += row["mode"] == "fifo" and row["realized_savings"] > 0
        sums["queries"] += 0 if audit is None else len(audit["reads"])
    return dict(sums)


def develop(cfg, contrast_cfg, queue_cfg, base):
    qsize = cfg["synthetic_batches"]
    cases = {p: tuple(queue_study.synthetic(queue_cfg, base, p))[:qsize] for p in ("shared", "broken")}
    results = {}
    for scenario, batches in (
        ("shared", cases["shared"]),
        ("broken", cases["broken"]),
        ("drift", cases["shared"][:qsize // 2] + cases["broken"][qsize // 2:]),
    ):
        receiver = Receiver(cfg, contrast_cfg, queue_cfg, base, queue_cfg["layouts"]["elastic"], batches,
                            ("synthetic",) * len(batches))
        candidates = results[scenario] = {}
        for letter, rule in choices(cfg).items():
            values = summarize(prequential(receiver, rule, tuple(range(len(batches)))))
            candidates[letter] = [values[k] for k in ("net_cost", "audit_fees", "reorders", "harmful_reorders")]
    return results


def ask(client, saved, label, prompt):
    if label not in saved:
        if client is None:
            raise ValueError(f"Missing stored history-selector response {label}")
        reply = client.complete(prompt, f"vintage-queue-transport/{label}", limit=20)
        saved[label] = dict(prompt=prompt, response=reply)
        files.save(RESPONSES, saved)
        print(f"Archived history-selector response {label}", flush=True)
    if saved[label]["prompt"] != prompt:
        raise ValueError("The response belongs to a different selector menu")
    answer = (saved[label]["response"]["text"] or "").strip()
    return answer if answer in ("A", "B", "C", "D", "E", "F") else None


def freeze(cfg, client=None):
    contrast_cfg, queue_cfg = files.load(contrast.PROTOCOL), files.load(queue_study.PROTOCOL)
    qbase = files.load(queue_study.prior.PARENT.PROTOCOL)
    saved = files.load(RESPONSES) if RESPONSES.exists() else {}
    prompt = (
        "Choose a gate that uses only past audited savings intervals to deploy a queue reordering policy. "
        "The evaluation charges unnecessary reordering and every extra receipt. A matches recent history. "
        "B matches by visible queue geometry. C matches one model forecast. D matches the vector of "
        "comparative expected costs under calm, common, independent, exporter-only and hidden-only stresses. "
        "E matches the same stress-response vector, but uses a lower bound and abstains unless at least "
        "three cases are nearby. F is E with a paid post-batch receipt audit up to 4. "
        "Return exactly one letter A through F and no explanation."
    )
    initial = ask(client, saved, "initial", prompt)
    evidence = develop(cfg, contrast_cfg, queue_cfg, qbase)
    repair = ask(
        client, saved, "repair", prompt + " Synthetic outcome table only, each cell is "
        "[net cost, audit fees, reorder count, harmful reorder count]. Minimize total net cost and use "
        "harmful reorder count to break ties. " + json.dumps(evidence, separators=(",", ":"), sort_keys=True)
    )
    selected = min(choices(cfg), key=lambda k: (sum(rows[k][0] for rows in evidence.values()),
                                               sum(rows[k][3] for rows in evidence.values()), k))
    result = dict(registration=registration(), development=evidence,
                  chosen=dict(initial=initial or "A", repaired=repair or initial or "A", selected=selected),
                  parsed=dict(initial=initial is not None, repair=repair is not None),
                  transcript=files.sha(RESPONSES.read_bytes()))
    record(FIT, result)
    return result


def download(cfg):
    if files.load(FIT)["registration"] != registration():
        raise ValueError("Freeze the matching gates before downloading the held archives")
    with ThreadPoolExecutor(max_workers=2) as workers:
        assets = dict(workers.map(archive.philly.acquire, cfg["receivers"].items()))
    record(MANIFEST, dict(fit=files.sha(FIT.read_bytes()), assets=assets))
    print(f"Pinned {len(assets)} held mechanism-transport workbooks", flush=True)


def collision_report(rows):
    grouped = {}
    for row in rows:
        grouped.setdefault((row["authority"], tuple(row["response"])), []).append(row["realized_savings"])
    return dict(matched=sum(len(v) > 1 for v in grouped.values()),
                varying_outcome=sum(min(v) != max(v) for v in grouped.values()),
                opposite_sign=sum(min(v) < 0 < max(v) for v in grouped.values()))


def quarter_end(vintage):
    year = int(vintage[:2]) + 2000
    month = int(vintage[-1]) * 3
    return f"{year:04d}-{month:02d}-{monthrange(year, month)[1]:02d}"


def panel(cfg, fit):
    manifest = files.load(MANIFEST)
    if manifest["fit"] != files.sha(FIT.read_bytes()) or set(manifest["assets"]) != set(cfg["receivers"]):
        raise ValueError("The new archives are not paired to the frozen matching gates")
    contrast_cfg = files.load(contrast.PROTOCOL)
    queue_cfg = files.load(queue_study.PROTOCOL) | {"seed": cfg["seed"]}
    base = files.load(queue_study.prior.PARENT.PROTOCOL)
    vintages = files.load(queue_study.prior.PARENT.parent.prior.prior.PROTOCOL)["receiver_vintages"]
    books = archive.editions(manifest["assets"], vintages)
    histories = {p: tuple(queue_study.archived_batches(queue_cfg, base, books, vintages, p))
                 for p in queue_cfg["macro_profiles"]}
    histories["edgar"] = tuple(sorted(queue_study.sec_batches(queue_cfg, base), key=lambda c: c.authority.split("/")[1]))
    layouts = {"late": queue_cfg["layouts"]["elastic"], "early": cfg["early_layout"]}
    rules = controls(cfg) | {k: choices(cfg)[v] for k, v in fit["chosen"].items()}
    traces, outcomes, forecasts = {}, {}, {}
    for layout, settings in layouts.items():
        old = []
        for name, batches in histories.items():
            is_sec = name == "edgar"
            days = tuple(b.authority.split("/")[1] if is_sec else b.authority for b in batches)
            origins = tuple(b.authority.split("/")[0] if is_sec else "macro" for b in batches)
            receiver = Receiver(cfg, contrast_cfg, queue_cfg, base, settings, batches, origins)
            tag = f"{name}/{layout}"
            traces[tag], outcomes[tag] = {}, {}
            results, totals = traces[tag], outcomes[tag]
            for arm, rule in rules.items():
                results[arm] = prequential(receiver, rule, days)
                totals[arm] = summarize(results[arm])
            forecasts[tag] = [receiver.fingerprint(i).response for i in range(len(days))]
            if name == "historical":
                for i, case in enumerate(batches):
                    if case.authority >= cfg["warm_macro_limit"]:
                        continue
                    audit = receiver.audit(i, "fifo", 0, "targeted")
                    old.append((sim.History(receiver.fingerprint(i), audit["bounds"]),
                                case.authority, quarter_end(case.authority)))
            if is_sec:
                if old and old[-1][2] >= days[0]:
                    raise ValueError("A transfer example does not precede the first EDGAR release")
                for metric in ("recent", "geometry", "response"):
                    arm = f"earlier_macro/{metric}"
                    results[arm] = prequential(receiver, Rule(metric), days, initial=old)
                    totals[arm] = summarize(results[arm])
    collisions = {layout: collision_report(
        [row for p in queue_cfg["macro_profiles"] for row in traces[f"{p}/{layout}"]["fifo"]]
    ) for layout in layouts}
    billing = {k: cost(row["response"]["usage"]["prompt_tokens"], row["response"]["usage"]["completion_tokens"], FLASH)
               for k, row in files.load(RESPONSES).items()}
    return dict(profiles=outcomes, responses=forecasts, collisions=collisions, fit=fit, api_rmb=billing), traces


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
            raise ValueError("The transport replay differs from its frozen results")
        print(f"Verified {sum(p['fifo']['batches'] for p in result['profiles'].values())} transport-gate batches",
              flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group()
    for flag in ("live", "fit", "download", "record"):
        options.add_argument(f"--{flag}", action="store_true")
    run(parser.parse_args())
