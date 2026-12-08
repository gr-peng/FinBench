"""Evaluate the cost of certifying a harness edit through paired partial execution."""

import argparse
from collections import Counter
from itertools import groupby, product
import json

import numpy as np

from campus_api import Campus, FLASH, cost
import vintage_queue_paired_stop as stop
import vintage_queue_tariff_microflow_experiment as prior

NAME = "vintage_queue_paired_stop"
ROOT, files, record, archive = prior.ROOT, prior.files, prior.record, prior.archive
PROTOCOL = prior.PROTOCOL.with_name(f"{NAME}_protocol.json")
MANIFEST = prior.MANIFEST.with_name(f"{NAME}_sources.json")
REQUESTS = prior.REQUESTS.with_name(f"{NAME}_requests.json")
RESPONSES = prior.RESPONSES.with_name(f"{NAME}_responses.json")
SUMMARY = prior.SUMMARY.with_name(f"{NAME}_summary.json")
TRACE = prior.TRACE.with_name(f"{NAME}_traces.json.gz")
SEAL = prior.SEAL.with_name(f"{NAME}_sha256.json")
POLICIES = ("incumbent", "forecast", "prefix1", "fixed2", "fixed4", "full", "balanced", "separate", "active")


def registration():
    inputs = (PROTOCOL, prior.SEAL, ROOT / f"{NAME}.py", ROOT / f"{NAME}_experiment.py",
              ROOT / "vintage_queue_contrast.py", ROOT / "vintage_feedback_queue.py")
    return {str(path.relative_to(ROOT)): files.sha(path.read_bytes()) for path in inputs}


def acquire(cfg):
    assets = dict(archive.philly.acquire(entry) for entry in cfg["receivers"].items())
    record(MANIFEST, dict(registration=registration(), assets=assets))
    print(f"Pinned {len(assets)} paired-execution workbooks", flush=True)


def forecast(case, tariffs):
    tables = np.array([prior.previous.language.semantic_vector(f) for f in tariffs])
    costs = prior.previous.sets.action_costs(case.public, tables)
    gains = costs[0] - costs[1]
    return bool(gains.max() > 1e-9), prior.micro.choose(costs)[0] == 1


def make_reader(batch):
    def read(job, planner, cap):
        return stop.queue.evidence.execute(planner, batch.worlds[job], cap, planner.exact)
    return read


def model_prompt(bounds, menu):
    return ("Return only a JSON object with key invoice and a single integer. Choose which dispatch policy "
            "to advance by one sandboxed task: 0 is incumbent, 1 is candidate. The objective is to settle "
            "whether the candidate saves more than the evidence costs. Prefer lower worst remaining decision "
            "regret, then lower average remaining ambiguity width, then lower charge. Current savings range: "
            + str(bounds) + ". Choices [worst regret, mean width, price]: "
            + json.dumps({arm: [round(x, 6) for x in values] for arm, values in menu.items()}))


def evaluate(pair, case, candidates, actual, cfg, price, method, read, propose, use_forecast, model=None):
    if method in ("incumbent", "forecast") or not propose:
        result = dict(accept=method == "forecast" and use_forecast, paid=0, steps=[], executed=0,
                      stop="no trial", initial=None, final=None)
    else:
        full = method == "full"
        budget = len(pair.slots) * 2 * price if full else cfg["trial_cap"]
        algorithm = {"separate": "balanced", "prefix1": "fixed1"}.get(method, method)
        result = stop.follow(pair, candidates, read, price, budget, algorithm,
                             coupled=method != "separate", max_depth=cfg["reachable_depth"], model=model)
        if method == "prefix1":
            reported = sum((-1 if step["arm"] else 1) * step["task_cost"] for step in result["steps"])
            result["accept"] = reported > result["paid"] + 1e-9
    totals = [base + actual.fee(delay) for base, delay in zip(case.base, case.delays, strict=True)]
    gain = float(totals[0] - totals[1])
    interval = result["final"]
    if interval is not None and not interval[0] - 1e-9 <= gain <= interval[1] + 1e-9:
        raise ValueError(f"Published paired-savings envelope excluded the matched production result at {case.authority}")
    if method == "full" and propose and len(candidates) == 1 and interval != (gain, gain):
        raise ValueError("Finishing both shadows should recover the actual production cost difference")
    selected = int(result["accept"])
    regret = max(0, gain) - selected * gain
    if method == "full" and propose:
        spent = 0
        paid_depth = 0 if result["initial"][0] > 0 else None
        for i, step in enumerate(result["steps"], 1):
            spent += step["charge"]
            if step["interval"][0] > spent + 1e-9 and paid_depth is None:
                paid_depth = i
        result["first_paid_certificate"] = paid_depth
    return dict(result, gain=gain, gross=selected * gain, net=selected * gain - result["paid"], regret=regret)


def summarize(rows):
    result = Counter(batches=len(rows))
    for row in rows:
        result.update({field: row[field] for field in ("paid", "executed", "gross", "net", "regret")})
        result["offered"] += row["offered"]
        result["started"] += bool(row["steps"])
        result["accepted"] += row["accept"]
        result["harmful_accept"] += row["accept"] and row["gain"] < 0
        result["positive_accepted"] += row["accept"] and row["gain"] > 0
        result["opportunities"] += row["offered"] and row["gain"] > 0
        result["deduced"] += sum(s["source"] == "deduced" for s in row["steps"])
        result["reused"] += sum(s["source"] == "reuse" for s in row["steps"])
        result["stopped_by_certificate"] += row["stop"] == "certificate"
    return dict(result)


def panel_replay(panel, cfg, mode, ask):
    name, term, receiver, market, slots, cohorts, _ = panel
    tariffs = {k: prior.previous.TRUTH[k] for k in cfg["tariffs"]}
    choices = {style: tuple(tariffs.values()) for style in tariffs}
    traces, asked = {}, False
    for _, same_day in groupby(enumerate(market), key=lambda item: item[1].day):
        ledger = {style: [] for style in tariffs}
        for i, case in same_day:
            offers = {style: forecast(case, candidates) for style, candidates in choices.items()}
            for style, truth in tariffs.items():
                delay = case.delays[0]
                ledger[style].append((delay, truth.fee(delay) // cfg["bill_width"]))
            if mode == "prepare" and (asked or not offers[cfg["tariffs"][0]][1]):
                continue
            pair = stop.Pair(receiver.compiled, slots[i], tuple(receiver.policies[x] for x in ("fifo", "reorder")), cohorts)
            read = make_reader(receiver.batches[i])
            try:
                for style, scope, price in product(tariffs, ("registry", "exact"), cfg["shadow_prices"]):
                    offered, use_forecast = offers[style]
                    candidates = choices[style] if scope == "registry" else (tariffs[style],)
                    model_eligible = (not asked and offered and use_forecast and scope == "registry"
                                      and style == cfg["tariffs"][0] and price == cfg["shadow_prices"][0])
                    if mode == "prepare" and not model_eligible:
                        continue
                    key = f"{name}/{term}/{style}/{scope}/price{price}"
                    methods = POLICIES if mode == "replay" else ()
                    if mode == "replay" and scope == "registry" and style == cfg["tariffs"][0] and price == cfg["shadow_prices"][0]:
                        methods += ("model",)
                    if mode == "prepare" and model_eligible:
                        methods = ("model",)
                    for method in methods:
                        queries = []
                        def model(bounds, values):
                            nonlocal asked
                            asked = True
                            verdict, key = ask(model_prompt(bounds, values))
                            queries.append(key)
                            return verdict
                        algorithm = method if method != "model" or model_eligible else "active"
                        row = evaluate(pair, case, candidates, tariffs[style], cfg, price, algorithm, read,
                                       offered, use_forecast, model)
                        row.update(authority=case.authority, day=case.day, offered=offered,
                                   program_count=len(candidates), model_request=next(iter(queries), None))
                        traces.setdefault(key, {}).setdefault(method, []).append(row)
            finally:
                pair.close()
        for style, previous in choices.items():
            choices[style] = tuple(f for f in previous if all(
                f.fee(delay) // cfg["bill_width"] == label for delay, label in ledger[style]
            ))
            if not choices[style]:
                raise ValueError("Production invoice excluded both published registry programs")
    return traces


def collect(cfg, mode):
    manifest = files.load(MANIFEST)
    if manifest["registration"] != registration():
        raise ValueError("Acquired sources do not match the frozen pair policies")
    responses = files.load(RESPONSES) if mode == "replay" else {}
    pending, traces = {}, {}

    def ask(prompt):
        return prior.previous.request(prompt, mode, pending, responses)

    for panel in prior.panel_data(cfg, manifest):
        rows = panel_replay(panel, cfg, mode, ask)
        traces.update(rows)
        print(f"{mode} {panel[0]}/{panel[1]}", flush=True)
    if mode == "prepare":
        record(REQUESTS, pending)
        print(f"Prepared {len(pending)} model decisions")
        return None, None
    if pending != files.load(REQUESTS):
        raise ValueError("Model decisions did not replay at the same paired states")
    costs = {k: cost(x["response"]["usage"]["prompt_tokens"], x["response"]["usage"]["completion_tokens"], FLASH)
             for k, x in responses.items()}
    totals = {k: {policy: summarize(rows) for policy, rows in values.items()} for k, values in traces.items()}
    return dict(profiles=totals, api_rmb=costs), traces


def live():
    pending = files.load(REQUESTS)
    answers = files.load(RESPONSES) if RESPONSES.exists() else {}
    if not pending:
        record(RESPONSES, {})
        return
    client = Campus(FLASH)
    for key, prompt in pending.items():
        if key not in answers:
            answer = client.complete(prompt, "vintage-queue-paired-stop", limit=512)
            answers[key] = dict(prompt=prompt, response=answer)
            files.save(RESPONSES, answers)
            print(f"Archived paired decisions {len(answers)}/{len(pending)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    for mode in ("download", "prepare", "live", "record"):
        modes.add_argument(f"--{mode}", action="store_true")
    args = parser.parse_args()
    cfg = files.load(PROTOCOL)
    if args.download:
        acquire(cfg)
    elif args.prepare:
        collect(cfg, "prepare")
    elif args.live:
        live()
    else:
        summary, trace = collect(cfg, "replay")
        record(SUMMARY, json.loads(json.dumps(summary)))
        record(TRACE, json.loads(json.dumps(trace)))
        paths = (MANIFEST, REQUESTS, RESPONSES, SUMMARY, TRACE, *(ROOT / k for k in registration()),
                 *(archive.philly.archive.RAW / row["file"] for row in files.load(MANIFEST)["assets"].values()))
        hashes = {str(p.relative_to(ROOT)): files.sha(p.read_bytes()) for p in paths}
        if args.record:
            record(SEAL, hashes)
        elif hashes != files.load(SEAL):
            raise ValueError("Paired execution did not replay")
        print(f"Verified {sum(x['active']['batches'] for x in summary['profiles'].values())} paired conditions")


if __name__ == "__main__":
    main()
