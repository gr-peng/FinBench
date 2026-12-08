"""Compare history representations with the exact same source of audited labels."""

import argparse
from collections import Counter, deque
from dataclasses import replace
from itertools import groupby
from random import Random

import vintage_queue_transport_experiment as study

OUT = study.SUMMARY.with_name("vintage_queue_transport_matched_history.json")
METRICS = ("recent", "origin", "geometry", "gain", "ordinary_response", "response", "scrambled")


def scrambled(feature, name):
    values = list(feature.response)
    Random(name).shuffle(values)
    return replace(feature, response=tuple(values))


def run():
    for path, checksum in study.files.load(study.SEAL).items():
        if study.files.sha((study.ROOT / path).read_bytes()) != checksum:
            raise ValueError(f"Frozen artifact changed before matched diagnostics: {path}")
    cfg = study.files.load(study.PROTOCOL)
    protocol, qcfg = study.files.load(study.contrast.PROTOCOL), study.files.load(study.queue_study.PROTOCOL)
    qcfg |= {"seed": cfg["seed"]}
    base = study.files.load(study.queue_study.prior.PARENT.PROTOCOL)
    manifest = study.files.load(study.MANIFEST)["assets"]
    vintages = study.files.load(study.queue_study.prior.PARENT.parent.prior.prior.PROTOCOL)["receiver_vintages"]
    books = study.archive.editions(manifest, vintages)
    batches = {p: tuple(study.queue_study.archived_batches(qcfg, base, books, vintages, p))
               for p in qcfg["macro_profiles"]}
    batches["edgar"] = tuple(sorted(study.queue_study.sec_batches(qcfg, base), key=lambda c: c.authority.split("/")[1]))
    result, switch_receivers = {}, {}
    for layout, settings in (("late", qcfg["layouts"]["elastic"]), ("early", cfg["early_layout"])):
        for name, instances in batches.items():
            sec = name == "edgar"
            calendar = [c.authority.split("/")[1] if sec else c.authority for c in instances]
            origins = [c.authority.split("/")[0] if sec else "macro" for c in instances]
            evaluator = study.Receiver(cfg, protocol, qcfg, base, settings, instances, origins)
            switch_receivers.setdefault(name, {})[layout] = evaluator, calendar
            factual, shadows = deque(maxlen=cfg["window"]), deque(maxlen=cfg["window"])
            detail, counts = [], {m: Counter() for m in METRICS}
            for _, day in groupby(enumerate(calendar), key=lambda pair: pair[1]):
                pending = []
                for i, timestamp in day:
                    feature, authority = evaluator.fingerprint(i), instances[i].authority
                    shuffled = scrambled(feature, authority)
                    effects = [evaluator.run(i, arm)["objective"] for arm in ("fifo", "reorder")]
                    target = effects[0] - effects[1]
                    audited = evaluator.audit(i, "fifo", 0, "targeted")["bounds"]
                    row = dict(day=timestamp, authority=authority, actual=target, predictions={})
                    for method in METRICS:
                        if method == "scrambled":
                            x, pool, metric = shuffled, shadows, "response"
                        else:
                            x, pool, metric = feature, factual, method
                        forecast, _ = study.sim.estimate(x, pool, metric, cfg["neighbors"], cfg["min_history"], "midpoint")
                        counts[method]["cases"] += 1
                        row["predictions"][method] = forecast
                        if forecast is not None:
                            counts[method]["predicted"] += 1
                            counts[method]["absolute_error"] += abs(forecast - target)
                            if forecast > 0:
                                counts[method]["promotions"] += 1
                                counts[method]["regretful"] += target < 0
                                counts[method]["shadow_savings"] += target
                    pending.append((study.sim.History(feature, audited), study.sim.History(shuffled, audited)))
                    detail.append(row)
                for normal, reordered in pending:
                    factual.append(normal)
                    shadows.append(reordered)
            result[f"{name}/{layout}"] = dict(totals={m: dict(t) for m, t in counts.items()}, rows=detail)
    digest = str(study.SEAL.relative_to(study.ROOT))
    shifts = {name: switch_logs(pair) for name, pair in switch_receivers.items()}
    return dict(input={digest: study.files.sha(study.SEAL.read_bytes())}, profiles=result, contract_switch=shifts)


class ChangedContract:
    def __init__(self, late, early, days):
        self.late, self.early, self.days = late, early, days
        self.cutoff = days[len(days) // 2]
        self.transport_cfg = late.transport_cfg

    def at(self, i):
        return self.late if self.days[i] < self.cutoff else self.early

    def fingerprint(self, i):
        return self.at(i).fingerprint(i)

    def audit(self, i, *arguments):
        return self.at(i).audit(i, *arguments)

    def run(self, i, mode):
        return self.at(i).run(i, mode)


def switch_logs(pair):
    late, dates = pair["late"]
    early, dates_early = pair["early"]
    if dates != dates_early:
        raise ValueError("Contract switch would change the incoming cases")
    receiver = ChangedContract(late, early, dates)
    results = {}
    for method in ("fifo", "recent", "geometry", "gain", "response"):
        rows = study.prequential(receiver, study.Rule(method), dates)
        retained = [r for r in rows if r["day"] >= receiver.cutoff]
        results[method] = study.summarize(retained)
    return dict(first_early=receiver.cutoff, late_count=sum(d < receiver.cutoff for d in dates), early_scores=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    result = run()
    if args.record:
        study.record(OUT, result)
    elif result != study.files.load(OUT):
        raise ValueError("The matched history diagnostic did not reproduce")
    print(f"Verified {sum(len(r['rows']) for r in result['profiles'].values())} matched-history decisions")
