"""Evaluate a joint evidence policy and calibrate entry on a previous archive."""

import argparse
from collections import Counter
from itertools import groupby, product
import json

import numpy as np

from campus_api import Campus, FLASH, cost
import vintage_queue_joint_evidence as joint
import vintage_queue_paired_stop_experiment as prior

NAME = "vintage_queue_joint_evidence"
ROOT, files, archive, record = prior.ROOT, prior.files, prior.archive, prior.record
PROTOCOL = prior.PROTOCOL.with_name(f"{NAME}_protocol.json")
MANIFEST = prior.MANIFEST.with_name(f"{NAME}_sources.json")
FIT = prior.SUMMARY.with_name(f"{NAME}_fit.json")
REQUESTS = prior.REQUESTS.with_name(f"{NAME}_requests.json")
RESPONSES = prior.RESPONSES.with_name(f"{NAME}_responses.json")
SUMMARY = prior.SUMMARY.with_name(f"{NAME}_summary.json")
TRACE = prior.TRACE.with_name(f"{NAME}_traces.json.gz")
SEAL = prior.SEAL.with_name(f"{NAME}_sha256.json")
METHODS = ("incumbent", "forecast", "quote_forecast", "execute", "late", "quote_first", "joint_execute",
           "joint_completed", "joint_menu", "gated_menu")


def registration():
    paths = (PROTOCOL, FIT, prior.SEAL, ROOT / f"{NAME}.py", ROOT / f"{NAME}_experiment.py",
             ROOT / "vintage_queue_paired_stop.py")
    return {str(p.relative_to(ROOT)): files.sha(p.read_bytes()) for p in paths}


def acquire(cfg):
    assets = dict(archive.philly.acquire(item) for item in cfg["receivers"].items())
    record(MANIFEST, dict(registration=registration(), assets=assets))
    print(f"Pinned {len(assets)} held joint-evidence workbooks", flush=True)


def tariffs_for(cfg):
    return {name: prior.prior.previous.TRUTH[name] for name in cfg["tariffs"]}


def calculate(case, tariff, row):
    costs = [base + tariff.fee(delay) for base, delay in zip(case.base, case.delays, strict=True)]
    gain = float(costs[0] - costs[1])
    lo, hi = row["bound"] if row["bound"] is not None else (-float("inf"), float("inf"))
    if not lo - 1e-9 <= gain <= hi + 1e-9:
        raise ValueError(f"Certificate excluded the actual workflow outcome at {case.authority}")
    return dict(row, gross=gain if row["accept"] else 0.0, gain=gain,
                net=(gain if row["accept"] else 0.0) - row["paid"], authority=case.authority, day=case.day)


def default(accept=False, score=None):
    return dict(accept=accept, paid=0.0, initial_score=score, bound=None, actions=[])


def summarized(rows, size=6):
    board = Counter(batches=len(rows))
    for row in rows:
        board.update({s: row[s] for s in ("net", "gross", "paid")})
        board["positive"] += row["accept"] and row["gain"] > 0
        board["harmful"] += row["accept"] and row["gain"] < 0
        board["opened"] += bool(row["actions"])
        board["offered"] += row["offered"]
        shadows = [0, 0]
        for a in row["actions"]:
            board[a["kind"] + "_paid"] += bool(a["cost"])
            if a["kind"] == "quote":
                board["early_quotes"] += max(shadows) < size
                board["quotes_first"] += sum(shadows) == 0
                board["quote_cost"] += a["cost"]
            else:
                shadows[a["arm"]] += 1
    return dict(board)


def fit_margin(rows, margins):
    scores = []
    for margin in margins:
        filtered = [row for row in rows if row["initial_score"] is not None and row["initial_score"] > margin + 1e-9]
        scores.append(dict(margin=margin, net=sum(r["net"] for r in filtered), enter=len(filtered)))
    best = max(scores, key=lambda row: (row["net"], -row["enter"], -row["margin"]))
    return dict(selected=best, candidates=scores)


def ask_prompt(scores, bounds):
    return ("Select one evidence action or stop. Return only JSON with integer key invoice. Use -1 to stop. "
            "Each listed number is the predicted deployment gain after future spend and the current action fee, "
            "with the same budget. Choose the highest strictly positive number, or stop if none is positive. "
            "Current certifiable savings interval: " + str(bounds) + ". Evidence menu: "
            + json.dumps([dict(i=i, action="quote" if move.quote else f"shadow policy {move.arm}",
                               net=round(value, 6)) for i, (move, value) in enumerate(scores.items())]))


def replay_panel(panel, cfg, mode, fit, ask):
    name, layout, receiver, market, slots, groups, _ = panel
    history = {}
    truth = tariffs_for(cfg)
    registry = {style: tuple(truth.values()) for style in truth}
    asks = False
    model_panel = f"{name}/{layout}" in cfg["model_panels"]
    if mode == "prepare" and not model_panel:
        return history
    for _, same_day in groupby(enumerate(market), key=lambda r: r[1].day):
        billed = {style: [] for style in truth}
        for i, case in same_day:
            for style, actual in truth.items():
                delay = case.delays[0]
                billed[style].append((delay, actual.fee(delay) // cfg["bill_width"]))
            menu = {style: prior.forecast(case, candidates) for style, candidates in registry.items()}
            if mode == "prepare" and (asks or not menu[cfg["tariffs"][0]][0]):
                continue
            pair = joint.paired.Pair(receiver.compiled, slots[i], tuple(receiver.policies[s] for s in ("fifo", "reorder")),
                                     groups)
            read = prior.make_reader(receiver.batches[i])
            try:
                for price in cfg["shadow_prices"]:
                    # Share public counterfactual computations while giving each policy the same seeded first draws.
                    planners = {}
                    for style, actual in truth.items():
                        offered, forecast_choice = menu[style]
                        key = f"{name}/{layout}/{style}/price{price}"
                        model_here = (model_panel and style == cfg["tariffs"][0] and price == cfg["shadow_prices"][0])
                        if mode == "prepare" and not (model_here and offered and not asks):
                            continue
                        methods = METHODS if mode == "held" else ("joint_menu",) if mode == "fit" else ()
                        if model_here and mode != "fit":
                            methods += ("model",)
                        current = {}
                        for method in methods:
                            request = None
                            if method in ("incumbent", "forecast") or not offered:
                                result = default(method == "forecast" and forecast_choice)
                            elif method == "gated_menu" or (method == "model" and asks):
                                base = current["joint_menu"]
                                boundary = fit[str(price)]["selected"]["margin"] if method == "gated_menu" else 0
                                score = base["initial_score"]
                                result = default(score=score) if score is not None and score <= boundary + 1e-9 else base
                            else:
                                access = dict(execute="none", late="completed", quote_first="menu", quote_forecast="menu", joint_execute="none",
                                              joint_completed="completed", joint_menu="menu", model="menu")[method]
                                if access not in planners:
                                    planners[access] = joint.Planner(pair, price, cfg["quote_price"], cfg["episode_cap"],
                                                                     access, cfg["virtual_samples"], cfg["seed"] + i)
                                planner = planners[access]
                                planner.random = np.random.default_rng(cfg["seed"] + i)

                                def model(scores, bounds):
                                    nonlocal asks, request
                                    # Selection requires a genuine first-choice menu.
                                    if len(scores) < 2:
                                        return None
                                    asks = True
                                    verdict, request = ask(ask_prompt(scores, bounds))
                                    return verdict

                                def buy(quote):
                                    return actual.fee(quote.delay)

                                if method == "quote_forecast":
                                    state = planner.new(registry[style])
                                    option = next(iter(planner.quotes(state)), None)
                                    if option is not None:
                                        reply = buy(option.quote)
                                        state = planner.priced(state, option, reply)
                                    result = default(prior.forecast(case, state.tariffs)[1])
                                    if option is not None:
                                        result.update(paid=state.paid, actions=[dict(kind="quote", cost=option.cost,
                                                      order=option.quote.order, delay=option.quote.delay, reply=reply)])
                                else:
                                    algorithm = method if method in ("execute", "late", "quote_first") else "joint"
                                    result = joint.follow(planner, registry[style], read, buy, algorithm,
                                                          model=model if method == "model" else None)
                            current[method] = result
                            if mode != "prepare":
                                graded = calculate(case, actual, result)
                                graded.update(offered=offered, request=request)
                                history.setdefault(key, {}).setdefault(method, []).append(graded)
            finally:
                pair.close()
        for style, candidates in registry.items():
            registry[style] = tuple(f for f in candidates if all(f.fee(d) // cfg["bill_width"] == label
                                                                for d, label in billed[style]))
            if not registry[style]:
                raise ValueError("Ordinary evidence falsified the declared trial registry")
    return history


def fit(cfg):
    data = files.load(prior.MANIFEST)
    panel_cfg = cfg | {"seed": files.load(prior.PROTOCOL)["seed"]}
    rows = {str(p): [] for p in cfg["shadow_prices"]}
    for panel in prior.prior.panel_data(panel_cfg, data):
        if panel[0] == "edgar":
            continue
        result = replay_panel(panel, panel_cfg, "fit", {}, None)
        for key, metrics in result.items():
            price = key.rsplit("price", 1)[1]
            rows[price].extend(metrics["joint_menu"])
        print(f"fit {panel[0]}/{panel[1]}", flush=True)
    params = {p: fit_margin(r, cfg["margins"]) for p, r in rows.items()}
    record(FIT, dict(prior=files.sha(prior.SEAL.read_bytes()), parameters=params))
    print({p: v["selected"] for p, v in params.items()}, flush=True)


def collect(cfg, mode):
    manifest = files.load(MANIFEST)
    if manifest["registration"] != registration():
        raise ValueError("Acquired archives do not match the registered evidence planner")
    fit_data = files.load(FIT)["parameters"]
    responses = files.load(RESPONSES) if mode == "held" else {}
    pending, paths = {}, {}

    def ask(prompt):
        return prior.prior.previous.request(prompt, "replay" if mode == "held" else mode, pending, responses)

    for panel in prior.prior.panel_data(cfg, manifest):
        paths.update(replay_panel(panel, cfg, mode, fit_data, ask))
        print(f"{mode} {panel[0]}/{panel[1]}", flush=True)
    calibration = {joint.Move(None, .25, joint.Quote((0, 1), (1, 0))): 1.0, joint.Move(0, .5): .875}
    analytic_reply, analytic_request = ask(ask_prompt(calibration, (-6, 6)))
    if mode == "prepare":
        record(REQUESTS, pending)
        print(f"Prepared {len(pending)} distinct model menus", flush=True)
        return None, None
    if pending != files.load(REQUESTS):
        raise ValueError("Held model choices do not match registered public requests")
    prices = {key: cost(row["response"]["usage"]["prompt_tokens"], row["response"]["usage"]["completion_tokens"], FLASH)
              for key, row in responses.items()}
    totals = {panel: {method: summarized(rows) for method, rows in variants.items()}
              for panel, variants in paths.items()}
    return dict(profiles=totals, fit=fit_data, api_rmb=prices, analytic=joint.complementarity(),
                analytic_reply=analytic_reply, analytic_request=analytic_request), paths


def live():
    prompts = files.load(REQUESTS)
    responses = files.load(RESPONSES) if RESPONSES.exists() else {}
    if not prompts:
        record(RESPONSES, {})
        return
    client = Campus(FLASH)
    for key, prompt in prompts.items():
        if key not in responses:
            response = client.complete(prompt, "vintage-queue-joint-evidence", limit=512)
            responses[key] = dict(prompt=prompt, response=response)
            files.save(RESPONSES, responses)
            print(f"Archived joint-evidence choices {len(responses)}/{len(prompts)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    flags = parser.add_mutually_exclusive_group()
    for flag in ("fit", "download", "prepare", "live", "record"):
        flags.add_argument(f"--{flag}", action="store_true")
    cli = parser.parse_args()
    settings = files.load(PROTOCOL)
    if cli.fit:
        fit(settings)
    elif cli.download:
        acquire(settings)
    elif cli.prepare:
        collect(settings, "prepare")
    elif cli.live:
        live()
    else:
        summary, trace = collect(settings, "held")
        record(SUMMARY, json.loads(json.dumps(summary)))
        record(TRACE, json.loads(json.dumps(trace)))
        paths = (MANIFEST, REQUESTS, RESPONSES, SUMMARY, TRACE, *(ROOT / k for k in registration()),
                 *(archive.philly.archive.RAW / row["file"] for row in files.load(MANIFEST)["assets"].values()))
        hashes = {str(p.relative_to(ROOT)): files.sha(p.read_bytes()) for p in paths}
        if cli.record:
            record(SEAL, hashes)
        elif hashes != files.load(SEAL):
            raise ValueError("The joint-evidence replay did not reproduce")
        print(f"Verified {sum(x['joint_menu']['batches'] for x in summary['profiles'].values())} paired conditions")
