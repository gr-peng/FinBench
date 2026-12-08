"""Run timing ablations with identical executors on matched verification markets."""

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from copy import copy
from itertools import combinations, product
from pathlib import Path
from tempfile import TemporaryDirectory

import requests

from campus_api import FLASH, Campus
from financial_choice_client import Wire
from financial_choice_release_factorial_arrival_flash import ANSWER_LIMIT, CompactPolicy
from financial_choice_release_factorial_bench import BALANCED_OUT, PRICES, ROOT, TRANSFER_RULES, billing, commitment, encode, save_or_check
from financial_choice_release_factorial_direct import RAW
from financial_choice_release_factorial_market import CONTROLS, EXACT, MANIFEST, PUBLIC, SEEDS, market_layouts, priors_from, variant
from financial_choice_release_factorial_market_policy import AnalyticalTrader, MarketState, Procurement
from financial_choice_release_factorial_multidate import group_cases
from financial_choice_release_factorial_serve import serve
from financial_choice_supplier import DIALECTS, provision

LOCAL = ROOT / "financial_choice_release_factorial_verification_market_local.json"
CAPTURE = ROOT / "financial_choice_release_factorial_verification_market_flash.json"
NATIVE = ROOT / "financial_choice_release_factorial_verification_market_native.json"
LOCAL_NATIVE = ROOT / "financial_choice_release_factorial_verification_market_local_native.json"
DIAGNOSTICS = ROOT / "financial_choice_release_factorial_verification_market_flash_diagnostics.json"
EXECUTION = ROOT / "financial_choice_release_factorial_verification_market_flash_execution.json"
CASES = (("continuous", "within-window"), ("staggered", "within-window"), ("staggered", "straddling"))
PRIMARY = "staggered", "within-window"
COMMON_OPENING = "staggered-with-opening", "within-window"
BLIND, ADAPT, WAIT, DIRECT = "nominal-sales", "observed-sales", "wait-until-notice", "direct-model"
FIRST_OPEN = "first-open-sales"
LOCAL_ARMS = (BLIND, ADAPT, WAIT)
MODEL_ARMS = (BLIND, ADAPT, DIRECT)


class MarketFlash(CompactPolicy):
    def request(self, prompt, limit):
        slot = 2 * self.state["round"] + int(self.state["type"] == "receipt")
        return super().request(prompt, limit, cache_slot=slot)


class ControlledExecution:
    def __init__(self, planner, arm, delegate, scorer=None, execution=None):
        self.planner, self.arm, self.delegate = planner, arm, delegate
        self.scorer = scorer
        self.execution = execution
        self.state = MarketState()
        self.trade = delegate or AnalyticalTrader(self.state, planner)
        self.turns, self.requests, self.purchases, self.margins = [], [], [], []

    def observe(self, event):
        self.state.observe(event)
        if self.delegate is not None:
            self.delegate.observe(event)
        if event["type"] == "turn":
            self.turns.append((event["round"], event["receipt_market_open"], event["wallet"], event["available_probes"]))
        if event["type"] == "receipt":
            self.purchases.append([event["round"], *event["receipt"][-2:]])

    def choose(self):
        state = self.state
        event = state.state
        if state.rule is not None or self.arm == DIRECT:
            action = self.trade.choose()
        else:
            if self.scorer is not None and event["available_probes"]:
                probe, margins = self.scorer.select(self.planner, state, self.delegate)
            else:
                probe, margins = (None, {}) if self.arm == WAIT else state.select(
                    self.planner, adaptive=self.arm in (ADAPT, FIRST_OPEN), first_open=self.arm == FIRST_OPEN)
            if margins:
                self.margins.append({"round": event["round"], "scores": margins, "selected": probe})
            if probe is not None:
                action = {"probe": probe}
            elif self.delegate is None:
                action = self.trade.choose()
            else:
                self.delegate.state = {**event, "available_probes": ()}
                try:
                    action = self.trade.choose()
                finally:
                    self.delegate.state = event
        if self.scorer is not None:
            self.scorer.check_action(event, action)
        if self.execution is not None:
            action = self.execution.revise(self.planner, state, action)
        self.requests.append({"round": event["round"], "stage": event["type"], "request": action})
        return action


def run_episode(case, task, published, interface, rounds, date, prior, market, arm, planner, delegate=None, *, scorer=None,
                execution=None):
    control = ControlledExecution(planner, arm, delegate, scorer, execution)
    result = serve(case, variant(task, rounds), published, interface, control.observe, control.choose,
                   notice_at=date, arrival_weights=prior, market_prior=market)
    early = sum(step < date for step, *_ in control.purchases)
    if (result["prefix_breach"] or early > int(arm != WAIT) or len(control.purchases) != result["audited"]
            or any(step not in rounds for step, *_ in control.purchases)):
        raise ValueError("The verification market violated its funding, coverage or receipt constraints")
    if arm == FIRST_OPEN and early and control.purchases[0][0] != min(rounds):
        raise ValueError("A first-open policy purchased too late")
    outcome = {"result": result, "early": early, "turns": control.turns, "requests": control.requests,
               "purchases": control.purchases, "margins": control.margins,
               "model_choices": delegate.decisions if delegate is not None else [],
               "gateway": delegate.usage if delegate is not None else []}
    if scorer is not None:
        outcome.update(counterfactuals=scorer.rows, counterfactual_gateway=scorer.usage)
    if execution is not None:
        outcome.update(action_interventions=execution.rows)
    return outcome


def audit_prefixes(results):
    def prefix(episode, stop):
        return [row for row in episode["requests"] if row["round"] < stop]

    for (path_a, date_a), (path_b, date_b) in combinations(results, 2):
        market_fork = min(set(path_a) ^ set(path_b), default=100)
        notice_fork = min(date_a, date_b) if date_a != date_b else 100
        stop = min(market_fork, notice_fork)
        for arm in results[path_a, date_a]:
            if prefix(results[path_a, date_a][arm], stop) != prefix(results[path_b, date_b][arm], stop):
                raise ValueError("A deterministic policy distinguished hidden market or notice paths before their public fork")


def local_cell(job):
    tasks, public, markets, notices, bounds, record, cases, arms, parts = job
    lead = tasks[0]
    cell = lead["layout"], lead["seed"], lead["fee"]
    path = parts / f"{cell[0]}-{cell[1]}-{cell[2]}.json"
    relevant = [row for row in bounds["rows"] if (row["layout"], row["seed"], row["fee"]) == cell]
    metadata = {"selection": commitment(tasks), "bounds": commitment(relevant), "arms": list(arms)}
    if record and path.exists():
        artifact = billing.load(path)
        if any(artifact.get(key) != value for key, value in metadata.items()):
            raise ValueError("The local market checkpoint belongs to a different benchmark")
        return artifact["rows"]
    lookup = {task["id"]: task for task in public["tasks"]}
    case = market_layouts()[lead["layout"]]
    planner = Procurement(case, billing.load(BALANCED_OUT)["cards"], lead["fee"], lead["response_calendar"])
    rows = []
    for condition, name in cases:
        market, prior = markets[condition], notices[name]
        exact = next(row for row in relevant if (row["condition"], row["notice"]) == (condition, name))
        totals = defaultdict(Counter)
        for task in tasks:
            outcomes = {}
            for (rounds, market_weight), (date, mass) in product(market, prior):
                scores = {arm: run_episode(case, task, lookup[task["id"]], public["interface"], rounds, date, prior,
                                           market, arm, planner) for arm in arms}
                outcomes[rounds, date] = scores
                if len(market) == 1 and scores[BLIND] != scores[ADAPT]:
                    raise ValueError("Observed and nominal sales differ even though market availability is deterministic")
                for arm, outcome in scores.items():
                    weight = market_weight * mass
                    net = outcome["result"]["net"]
                    totals[arm].update(worlds=weight, net=weight * net, early=weight * outcome["early"],
                                       fees=weight * outcome["result"]["audit_fees"],
                                       gain=weight * (net - scores[WAIT]["result"]["net"]))
                delta = scores[ADAPT]["result"]["net"] - scores[BLIND]["result"]["net"]
                totals["contrast"].update(gain=weight * delta, wins=weight * (delta > 0), losses=weight * (delta < 0),
                                          changed=weight * (scores[ADAPT]["purchases"] != scores[BLIND]["purchases"]))
            audit_prefixes(outcomes)
        if totals[WAIT]["net"] > exact["wait"] or max(totals[a]["net"] for a in arms) > exact["adapt"]:
            raise ValueError("An online procurement strategy exceeded its nonanticipative upper bound")
        if FIRST_OPEN in arms and totals[FIRST_OPEN]["net"] > exact["first_open"]:
            raise ValueError("The first-open policy exceeded its schedule restriction")
        rows.append({"layout": lead["layout"], "seed": lead["seed"], "fee": lead["fee"], "market": condition,
                     "notice": name, "summary": totals})
    save_or_check(path, {**metadata, "rows": rows}, record)
    return rows


def run_local(manifest, public, exact, workers, record, *, common_opening=False):
    if exact["manifest"] != commitment(manifest):
        raise ValueError("The exact bounds belong to a different market manifest")
    markets, notices = priors_from(manifest)
    groups = group_cases(manifest["rows"])
    cases = (COMMON_OPENING,) if common_opening else CASES
    arms = (*LOCAL_ARMS, FIRST_OPEN) if common_opening else LOCAL_ARMS
    bounds = exact
    if common_opening:
        control = billing.load(CONTROLS)
        if control["source"] != commitment(exact):
            raise ValueError("The first-open bound belongs to a different timing study")
        bounds = {**exact, "rows": control["rows"]}
    parts = extended_path(LOCAL, common_opening).with_suffix("")
    if record:
        parts.mkdir(exist_ok=True)
    tasks = ((group, public, markets, notices, bounds, record, cases, arms, parts) for group in groups)
    with ProcessPoolExecutor(max_workers=min(workers, len(groups))) as pool:
        rows = [row for cell in pool.map(local_cell, tasks) for row in cell]
    totals = defaultdict(Counter)
    for row in rows:
        for arm, scores in row["summary"].items():
            for key in ("all", f"seed-{row['seed']}", row["layout"]):
                totals[f"{row['market']}/{row['notice']}/{key}/{arm}"].update(scores)
    return {"manifest": commitment(manifest), "bounds": commitment(exact), "summary": totals, "rows": rows}


def model_selection(manifest):
    rows = {(r["layout"], r["seed"], r["fee"], r["rule"]): r for r in manifest["rows"]}
    return [rows[(layout, SEEDS[i % 2], PRICES[(i // 2) % 2], TRANSFER_RULES[i % 4])]
            for i, layout in enumerate(sorted(market_layouts()))]


def run_model(manifest, public, client, workers, *, common_opening=False):
    cases = market_layouts()
    markets, notices = priors_from(manifest)
    condition = COMMON_OPENING if common_opening else PRIMARY
    market, prior = markets[condition[0]], notices[condition[1]]
    arms = (*MODEL_ARMS, FIRST_OPEN) if common_opening else MODEL_ARMS
    lookup = {task["id"]: task for task in public["tasks"]}
    cards = billing.load(BALANCED_OUT)["cards"]
    tasks = model_selection(manifest)

    def cohort(task):
        case = cases[task["layout"]]
        planner = Procurement(case, cards, task["fee"], task["response_calendar"])
        session = copy(client) if client is not None else None
        if session is not None:
            session.session = requests.Session()
            session.session.trust_env = False
        try:
            groups = {}
            for (rounds, _), (date, _) in product(market, prior):
                # All arms reuse the same sampled completion for an identical public prompt and decision stage.
                tag = f"market-v1-{task['id']}" if not common_opening else f"market-with-opening-v1-{task['id']}"
                groups[rounds, date] = {
                    arm: run_episode(case, task, lookup[task["id"]], public["interface"], rounds, date, prior,
                                     market, arm, planner, MarketFlash(tag, session)) for arm in arms
                }
            audit_prefixes(groups)
        finally:
            if session is not None:
                session.session.close()
        return [{"id": task["id"], "rounds": rounds, "arrival": date, "policies": scores}
                for (rounds, date), scores in groups.items()]

    with ThreadPoolExecutor(max_workers=min(workers, len(tasks))) as pool:
        rows = [row for task_rows in pool.map(cohort, tasks) for row in task_rows]
    totals, request_costs = defaultdict(Counter), {}
    weights = dict(market)
    for row in rows:
        scores = row["policies"]
        for arm, run in scores.items():
            request_costs.update({record["id"]: record["rmb"] for record in run["gateway"]})
            for weight, label in ((1, "unweighted"), (dict(prior)[row["arrival"]] * weights[row["rounds"]], "weighted")):
                net = run["result"]["net"]
                delta = net - scores[BLIND]["result"]["net"]
                totals[f"{label}/{arm}"].update(episodes=weight, net=weight * net, gain=weight * delta,
                                                wins=weight * (delta > 0), losses=weight * (delta < 0),
                                                early=weight * run["early"], fees=weight * run["result"]["audit_fees"],
                                                invalid=weight * sum(not d["valid"] for d in run["model_choices"]))
    return {"manifest": commitment(manifest), "selection": [task["id"] for task in tasks], "condition": condition,
            "model": FLASH, "requests": len(request_costs), "rmb": round(sum(request_costs.values()), 8),
            "summary": totals, "episodes": rows}


def verify_signed(manifest, public, report, *, arms=(BLIND, ADAPT)):
    if report["manifest"] != commitment(manifest):
        raise ValueError("The model traces do not belong to the supplied market tasks")
    markets, notices = priors_from(manifest)
    condition, notices_used = report["condition"]
    market, prior = markets[condition], notices[notices_used]
    tasks = {row["id"]: row for row in manifest["rows"]}
    published = {row["id"]: row for row in public["tasks"]}
    baseline, comparison = arms
    case = max(report["episodes"], key=lambda row: (abs(row["policies"][comparison]["result"]["net"]
                                                       - row["policies"][baseline]["result"]["net"]),
                                                     row["policies"][comparison]["early"], row["id"]))
    task = tasks[case["id"]]

    def run(job):
        dialect, arm = job
        expected = case["policies"][arm]
        requests = iter(expected["requests"])
        events = []

        def receive():
            event = events[-1]
            command = next(requests)
            if (event["type"], event["round"]) != (command["stage"], command["round"]):
                raise ValueError("The signed tool requested an action at a different decision stage")
            return command["request"]

        with TemporaryDirectory(prefix="signed-verification-market-") as scratch:
            root = Path(scratch) / "wire"
            with Wire(root, "verification-market", dialect, provision(root), response_timeout=60) as wire:
                result = serve(market_layouts()[task["layout"]], variant(task, case["rounds"]), published[case["id"]],
                               public["interface"], events.append, receive, notice_at=case["arrival"],
                               arrival_weights=prior, market_prior=market, wire=wire)
        turns = [[e["round"], e["receipt_market_open"], e["wallet"], list(e["available_probes"])]
                 for e in events if e["type"] == "turn"]
        paid = [[e["round"], *e["receipt"][-2:]] for e in events if e["type"] == "receipt"]
        notices = [(e["round"], e["version"]) for e in events if e["type"] == "notice"]
        if (next(requests, None) is not None or result != expected["result"]
                or paid != expected["purchases"] or turns != expected["turns"]
                or notices != [(0, "archived"), (case["arrival"], "current")]
                or events[0].get("receipt_market_prior") != market):
            raise ValueError("The signed implementation disagrees with the captured online trace")
        return {"dialect": dialect, "policy": arm, "net": result["net"], "receipts": paid}

    with ThreadPoolExecutor(max_workers=4) as pool:
        verified = list(pool.map(run, product(DIALECTS, arms)))
    return {"capture": commitment(report), "id": case["id"], "sale_rounds": case["rounds"],
            "notice": case["arrival"], "verified": verified}


def signed_local(manifest, public, study, *, common_opening=False):
    condition = COMMON_OPENING if common_opening else PRIMARY
    if study["manifest"] != commitment(manifest):
        raise ValueError("The local timing outcomes do not belong to the current manifest")
    markets, notices = priors_from(manifest)
    market, prior = markets[condition[0]], notices[condition[1]]
    row = max((row for row in study["rows"] if (row["market"], row["notice"]) == condition),
              key=lambda row: (abs(row["summary"]["contrast"]["gain"]), row["layout"], row["seed"], row["fee"]))
    case = market_layouts()[row["layout"]]
    tasks = [task for task in manifest["rows"] if all(task[k] == row[k] for k in ("layout", "seed", "fee"))]
    boards = {task["id"]: task for task in public["tasks"]}
    lead = tasks[0]
    planner = Procurement(case, billing.load(BALANCED_OUT)["cards"], lead["fee"], lead["response_calendar"])
    outcomes = []
    for task, (rounds, _), (at, _) in product(tasks, market, prior):
        scores = {arm: run_episode(case, task, boards[task["id"]], public["interface"], rounds, at, prior,
                                   market, arm, planner) for arm in (BLIND, ADAPT)}
        outcomes.append({"id": task["id"], "rounds": rounds, "arrival": at, "policies": scores})
    path_weights, date_weights = dict(market), dict(prior)
    for arm in (BLIND, ADAPT):
        net = sum(path_weights[run["rounds"]] * date_weights[run["arrival"]] * run["policies"][arm]["result"]["net"]
                  for run in outcomes)
        if net != row["summary"][arm]["net"]:
            raise ValueError("The witness group does not reproduce the frozen deterministic policy")
    capture = json.loads(encode({"manifest": commitment(manifest), "condition": condition, "episodes": outcomes}))
    return {**verify_signed(manifest, public, capture), "study": commitment(study)}


def diagnose_model(manifest, report):
    if report["manifest"] != commitment(manifest) or tuple(report["condition"]) not in (PRIMARY, COMMON_OPENING):
        raise ValueError("The paired diagnostics require the frozen model market capture")
    models = {r["id"]: r for r in model_selection(manifest)}
    markets, dates = priors_from(manifest)
    condition, notices_used = report["condition"]
    market, prior = markets[condition], dates[notices_used]
    expected = {(uid, tuple(rounds), date) for uid in models for (rounds, _), (date, _) in product(market, prior)}
    seen, rows, totals = set(), [], defaultdict(Counter)
    for row in report["episodes"]:
        uid, rounds, at = row["id"], tuple(row["rounds"]), row["arrival"]
        unit = uid, rounds, at
        if unit in seen or unit not in expected:
            raise ValueError("The model comparison includes a duplicate or out-of-sample episode")
        seen.add(unit)
        nominal, observed = (row["policies"][arm] for arm in (BLIND, ADAPT))
        margin = observed["result"]["net"] - nominal["result"]["net"]
        first = next(((a, b) for a, b in zip(nominal["requests"], observed["requests"]) if a != b), None)
        if first is None:
            if nominal["requests"] != observed["requests"] or nominal["result"] != observed["result"]:
                raise ValueError("An identical request trace changed the executed outcome")
        else:
            left, right = first
            step = left["round"]
            if (step != right["round"] or left["stage"] != right["stage"] or left["stage"] != "turn"
                    or step >= at or step not in rounds
                    or not any("probe" in entry["request"] for entry in first)):
                raise ValueError("The matched harness arms diverged outside pre-notice procurement")
            rows.append({"id": uid, "arrival": at, "market_path": rounds, "delta": margin, "first_split": first})
        weight = dict(market)[rounds] * dict(prior)[at]
        for key in ("all", f"arrival-{at}", models[uid]["layout"]):
            totals[key].update(episodes=1, gain=margin, weighted_gain=weight * margin, wins=int(margin > 0),
                               losses=int(margin < 0), procurement_divergence=int(first is not None))
    if seen != expected:
        raise ValueError("The model comparison is missing matched market episodes")
    return {"capture": commitment(report), "summary": totals, "divergences": rows}


def audit_model_execution(report):
    expected = {entry["id"] for row in report["episodes"] for run in row["policies"].values() for entry in run["gateway"]}
    replies = {}
    for path in RAW.glob("*.json"):
        raw = billing.load(path)
        uid = raw.get("billing_id")
        if uid in expected:
            replies[uid] = raw
    if replies.keys() != expected:
        raise ValueError("The execution audit requires every frozen gateway response")
    totals, divergent = defaultdict(Counter), Counter()
    for episode in report["episodes"]:
        at = episode["arrival"]
        nominal, observed = (episode["policies"][arm] for arm in (BLIND, ADAPT))
        if nominal["requests"] != observed["requests"]:
            delta = observed["result"]["net"] - nominal["result"]["net"]
            fees = observed["result"]["audit_fees"] - nominal["result"]["audit_fees"]
            divergent.update(episodes=1, net=delta, fees=fees, before_receipt_fees=delta + fees)
        for arm, run in episode["policies"].items():
            commands = [cmd for cmd in run["requests"] if not (arm != DIRECT and cmd["round"] < at
                                                              and "probe" in cmd["request"])]
            usage = iter(run["gateway"])
            for decision, command in zip(run["model_choices"], commands, strict=True):
                if decision["round"] != command["round"] or decision["request"] != command["request"]:
                    raise ValueError("A model response did not match the submitted tool request")
                if not decision["called"]:
                    continue
                reply = replies[next(usage)["id"]]
                totals[arm].update(calls=1)
                if decision["valid"]:
                    continue
                totals[arm].update(invalid=1)
                try:
                    proposal = json.loads((reply["text"] or "").strip().removeprefix("```json").removesuffix("```").strip())
                except ValueError:
                    totals[arm].update(malformed=1)
                    continue
                if isinstance(proposal, dict) and len(proposal) == 1 and type(proposal.get("action")) is int:
                    totals[arm][f"unavailable_action_{proposal['action']}"] += 1
            if next(usage, None) is not None:
                raise ValueError("The audit did not account for all model calls in the episode")
    return {"capture": commitment(report), "requests": len(expected), "summary": totals, "procurement_divergence": divergent}


def extended_path(path, common_opening):
    return path.with_name(f"{path.stem}_common_opening.json") if common_opening else path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--local", action="store_true")
    mode.add_argument("--live", action="store_true")
    mode.add_argument("--replay", action="store_true")
    mode.add_argument("--signed", action="store_true")
    mode.add_argument("--signed-local", action="store_true")
    mode.add_argument("--diagnose", action="store_true")
    mode.add_argument("--decode-audit", action="store_true")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--common-opening", action="store_true")
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Use at least one worker")
    manifest, public = billing.load(MANIFEST), billing.load(PUBLIC)
    captured = extended_path(CAPTURE, args.common_opening)
    if args.local:
        report = run_local(manifest, public, billing.load(EXACT), args.workers, args.record, common_opening=args.common_opening)
        output = LOCAL
    elif args.signed:
        report = verify_signed(manifest, public, billing.load(captured))
        output = NATIVE
    elif args.signed_local:
        study = billing.load(extended_path(LOCAL, args.common_opening))
        report = signed_local(manifest, public, study, common_opening=args.common_opening)
        output = LOCAL_NATIVE
    elif args.diagnose:
        report = diagnose_model(manifest, billing.load(captured))
        output = DIAGNOSTICS
    elif args.decode_audit:
        report = audit_model_execution(billing.load(captured))
        output = EXECUTION
    else:
        client = Campus(FLASH, flash_output_cap=ANSWER_LIMIT) if args.live else None
        report = run_model(manifest, public, client, args.workers, common_opening=args.common_opening)
        output = CAPTURE
    save_or_check(extended_path(output, args.common_opening), report, args.record)
    if args.local:
        print(encode({key: val for key, val in report["summary"].items() if "/all/" in key}))
    elif args.signed or args.signed_local:
        print(encode(report))
    elif args.diagnose or args.decode_audit:
        print(encode(report["summary"]))
    else:
        print(encode({key: report[key] for key in ("summary", "requests", "rmb")}))
