"""Execute both decisions at the first available receipt under the same public prefix."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from multiprocessing import get_context
from random import Random

import requests

from campus_api import FLASH, Campus
from financial_choice_release_belief import certified_subset, forecasts, simulation
from financial_choice_release_coverage import suite
from financial_choice_release_factorial_actor_policy import CONDITIONAL, action_menu
from financial_choice_release_factorial_arrival_flash import ANSWER_LIMIT
from financial_choice_release_factorial_bench import BALANCED_OUT, billing, commitment, encode, save_or_check, scope
from financial_choice_release_factorial_market import market_layouts, priors_from, variant
from financial_choice_release_factorial_market_eval import ADAPT, COMMON_OPENING, MarketFlash, run_episode, verify_signed
from financial_choice_release_factorial_market_policy import Procurement
from financial_choice_release_factorial_serve import serve
from financial_choice_release_policy_learning import Wallet
import financial_choice_release_factorial_actor_eval as source

OUT = source.REPORT.with_name("financial_choice_release_factorial_executor_forks.json")
SIGNED = OUT.with_name(f"{OUT.stem}_native.json")
ATTRIBUTION = OUT.with_name(f"{OUT.stem}_attribution.json")
RIGHTS = OUT.with_name(f"{OUT.stem}_rights.json")
ROLLOUT_RIGHTS = OUT.with_name("financial_choice_release_factorial_actor_rollout_rights.json")
PARTS = OUT.with_suffix("")
BUY, DEFER = "buy-now", "defer-now"


class Intervention:
    def __init__(self, anchor, trade):
        self.anchor, self.trade = anchor, trade
        self.rows, self.usage = [], []
        self.used = False

    def select(self, planner, state, _):
        selected, scores = state.select(planner, adaptive=True)
        round_ = state.state["round"]
        if round_ == self.anchor["round"]:
            probe = self.anchor["candidate"]
            if self.used or probe not in state.state["available_probes"]:
                raise ValueError("The paired intervention did not see the same public receipt opportunity")
            selected = probe if self.trade == BUY else None
            self.used = True
            self.rows.append({"round": round_, "probe": probe, "chosen": self.trade})
        return selected, scores

    def check_action(self, _event, _action):
        pass


def prepare_forks(report):
    for row in report["episodes"]:
        baseline, observed = (row["policies"][arm] for arm in (ADAPT, CONDITIONAL))
        if baseline["requests"] != observed["requests"]:
            raise ValueError("The branch estimates require a common baseline prefix")
        if not observed["counterfactuals"]:
            continue
        anchor = observed["counterfactuals"][0]
        present = next(req for req in baseline["requests"] if req["round"] == anchor["round"])
        request = present["request"]
        if present["stage"] != "turn" or ("probe" in request and request["probe"] != anchor["candidate"]):
            raise ValueError("The structural policy did not select the priced receipt")
        yield row, anchor, BUY if "probe" in request else DEFER


def run_cell(job):
    task, rows, published, interface, market, notice, source_seal, live = job
    name = rows[0][0]["condition"][0]
    path = PARTS / f"{task['id']}-{name}.json"
    header = {"source": source_seal, "task": task["id"], "market": name}
    if live and path.exists():
        capture = billing.load(path)
        if any(capture[key] != value for key, value in header.items()):
            raise ValueError("The alternate policy checkpoint is from a different panel")
        return capture["rows"]
    layout = market_layouts()[task["layout"]]
    planner = Procurement(layout, billing.load(BALANCED_OUT)["cards"], task["fee"], task["response_calendar"])
    client = copy(source._CLIENT) if source._CLIENT is not None else None
    if client is not None:
        client.session = requests.Session()
        client.session.trust_env = False
    out = []
    try:
        for baseline, anchor, original in rows:
            opposite = DEFER if original == BUY else BUY
            intervention = Intervention(anchor, opposite)
            tag = f"executor-v1-{name}-{task['id']}"
            alternative = run_episode(
                layout, task, published, interface, baseline["rounds"], baseline["arrival"], notice, market,
                ADAPT, planner, MarketFlash(tag, client), scorer=intervention,
            )
            recorded = baseline["policies"][ADAPT]
            prefix = [
                [r for r in policy["requests"] if r["round"] < anchor["round"]]
                for policy in (recorded, alternative)
            ]
            if prefix[0] != prefix[1] or not intervention.used:
                raise ValueError("The counterfactual run changed the prefix before the intervention")
            out.append({"id": task["id"], "rounds": baseline["rounds"], "arrival": baseline["arrival"],
                        "condition": baseline["condition"], "estimated": anchor, "original": original,
                        "policies": {original: recorded, opposite: alternative}})
    finally:
        if client is not None:
            client.session.close()
    save_or_check(path, {**header, "rows": out}, live)
    return out


def summarize(rows, prior_capture, markets, notices):
    previous_calls = {entry["id"] for row in prior_capture["episodes"] for arm in row["policies"].values()
                      for key in ("gateway", "counterfactual_gateway") for entry in arm.get(key, ())}
    fresh, summary = {}, defaultdict(Counter)
    for row in rows:
        market, notice = row["condition"]
        mass = dict(markets[market])[tuple(row["rounds"])] * dict(notices[notice])[row["arrival"]]
        buy, defer = (row["policies"][mode] for mode in (BUY, DEFER))
        delta = buy["result"]["net"] - defer["result"]["net"]
        receipts = buy["result"]["audit_fees"] - defer["result"]["audit_fees"]
        opening = row["estimated"]["round"]
        actions = [next(cmd["request"]["action"] for cmd in arm["requests"]
                        if cmd["round"] == opening and "action" in cmd["request"]) for arm in (buy, defer)]
        for label in ("all", market, f"{market}/round-{opening}"):
            summary[label].update(
                forks=1, mass=mass, delta=mass * delta, added_fees=mass * receipts,
                before_receipt_fees=mass * (delta + receipts), improved=int(delta > 0), harmed=int(delta < 0),
                different_first_trade=int(actions[0] != actions[1]),
                favorable_with_same_first_trade=int(delta > 0 and actions[0] == actions[1]),
                unfavorable_with_same_first_trade=int(delta < 0 and actions[0] == actions[1]),
            )
            for score in ("structural_margin", "conditional_margin", "veto_margin"):
                prediction = row["estimated"][score]
                summary[f"{label}/{score}"].update(
                    absolute_error=mass * abs(prediction - delta), squared_error=mass * (prediction - delta) ** 2,
                    predicted_buys=int(prediction > 1e-9),
                    skipped_positive=int(prediction <= 1e-9 and delta > 0),
                    paid_negative=int(prediction > 1e-9 and delta < 0),
                    net_from_buying=mass * delta * int(prediction > 1e-9),
                )
        for result in (buy, defer):
            fresh.update({entry["id"]: entry["rmb"] for entry in result["gateway"] if entry["id"] not in previous_calls})
    return summary, {"extra_requests": len(fresh), "extra_rmb": round(sum(fresh.values()), 8)}


def evaluate(manifest, public, capture, client, workers):
    if capture["manifest"] != commitment(manifest):
        raise ValueError("The forecasting run belongs to another task cohort")
    seal = commitment(capture)
    markets, notices = priors_from(manifest)
    tasks = {row["id"]: row for row in manifest["rows"]}
    board = {row["id"]: row for row in public["tasks"]}
    cells = defaultdict(list)
    for row, anchor, original in prepare_forks(capture):
        cells[row["id"], *row["condition"]].append((row, anchor, original))
    live = client is not None
    if live:
        PARTS.mkdir(exist_ok=True)
    jobs = [(tasks[uid], rows, board[uid], public["interface"], markets[market], notices[date], seal, live)
            for (uid, market, date), rows in sorted(cells.items())]
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs)), mp_context=get_context("fork"),
                             initializer=source.initialize_worker, initargs=(client,)) as pool:
        rows = [row for cell in pool.map(run_cell, jobs) for row in cell]
    summary, requests_ = summarize(rows, capture, markets, notices)
    return {"source": seal, "manifest": commitment(manifest), "summary": summary, "requests": requests_, "rows": rows}


def signed(manifest, public, report):
    rows = [row for row in report["rows"] if tuple(row["condition"]) == COMMON_OPENING]
    control = {"manifest": report["manifest"], "condition": COMMON_OPENING, "episodes": rows}
    return {"report": commitment(report), **verify_signed(manifest, public, control, arms=(DEFER, BUY))}


def attribute_cell(job):
    task, published, interface, market, notice, rows = job
    case = market_layouts()[task["layout"]]
    results = []
    for row in rows:
        records = {}
        for arm in (BUY, DEFER):
            expected = row["policies"][arm]
            decisions = iter(expected["requests"])
            observation, settlements = None, []

            def observe(event):
                nonlocal observation
                observation = event
                if event["type"] == "settlement":
                    settlements.append((event["round"], event["settled"], event["net"]))

            def choose():
                request = next(decisions)
                if (request["round"], request["stage"]) != (observation["round"], observation["type"]):
                    raise ValueError("Archived request ordering does not match the actual settlement stage")
                return request["request"]

            actual = serve(case, variant(task, row["rounds"]), published, interface, observe, choose,
                           notice_at=row["arrival"], arrival_weights=notice, market_prior=market)
            if (actual != expected["result"] or next(decisions, None) is not None
                    or sum(line[-1] for line in settlements) != actual["net"]):
                raise ValueError("The complete transaction ledger does not reproduce the frozen branch")
            records[arm] = settlements

        step = row["estimated"]["round"]
        buy, defer = records[BUY], records[DEFER]
        if buy[:step] != defer[:step]:
            raise ValueError("The intervention changed the already completed settlement prefix")
        proof_fee = task["fee"]
        current = buy[step][-1] - defer[step][-1] + proof_fee
        later = sum(b[-1] - d[-1] for b, d in zip(buy[step + 1:], defer[step + 1:], strict=True))
        before_fees = (row["policies"][BUY]["result"]["audit_fees"]
                       - row["policies"][DEFER]["result"]["audit_fees"] - proof_fee + later)
        results.append({"id": task["id"], "layout": task["layout"], "round": step, "market": row["condition"][0],
                        "arrival": row["arrival"], "mass": dict(notice)[row["arrival"]] * dict(market)[tuple(row["rounds"])],
                        "current_before_receipt_fee": current, "later_before_receipt_fees": before_fees,
                        "total_fee_difference": proof_fee + before_fees - later,
                        "delta": current - proof_fee + later,
                        "current_settlement_changed": int(buy[step][1] != defer[step][1])})
    return results


def rights_cell(job):
    task, published, interface, market, notice, rows = job
    case = market_layouts()[task["layout"]]
    catalogue, evidence, *_ = suite(case, ())
    ranking = forecasts(catalogue, evidence)
    totals = defaultdict(Counter)
    for row in rows:
        anchor = row["estimated"]["round"]
        expected = row["policies"][BUY]
        commands = iter(expected["requests"])
        actual_belief = remaining_belief = scope(task["scope"])
        current, opening = None, None

        def observe(event):
            nonlocal actual_belief, remaining_belief, current, opening
            current = event
            if event["type"] == "turn":
                opening = event
            elif event["type"] == "receipt":
                history, answer = event["receipt"][-2:]
                actual_belief = certified_subset(actual_belief, history, answer)
                if event["round"] != anchor:
                    remaining_belief = certified_subset(remaining_belief, history, answer)

        def choose():
            command = next(commands)
            request = command["request"]
            if (command["stage"], command["round"]) != (current["type"], current["round"]):
                raise ValueError("Unexpected purchase or trade stage during the certificate-use audit")
            action = request.get("action")
            if action is not None and current["round"] >= anchor:
                debit = current.get("fee", 0)
                wallet = Wallet(**opening["wallet"])
                usable = action_menu(ranking, actual_belief, opening, wallet, debit)
                if usable != current["available_actions"]:
                    raise ValueError("The evidence-use audit did not reproduce the provider's action rights")
                pair = opening["own_history"], opening["reference_history"]
                comparable = all(pair in simulation(rule, ranking) for rule in remaining_belief)
                # An earlier authorized departure can make the current prefix unreachable without the receipt.
                gained = set(usable) - set(action_menu(ranking, remaining_belief, opening, wallet, debit)) if comparable else set()
                for group in ("all", row["condition"][0], "receipt-round" if current["round"] == anchor else "later"):
                    totals[group].update(trades=1, expanded=int(bool(gained)), chose_new=int(action in gained))
                    if not comparable:
                        totals[group]["history_requires_receipt"] += 1
            return request

        replay = serve(case, variant(task, row["rounds"]), published, interface, observe, choose,
                       notice_at=row["arrival"], arrival_weights=notice, market_prior=market)
        if replay != expected["result"] or next(commands, None) is not None:
            raise ValueError("The rights audit did not reproduce the bought branch")
    return totals


def audit_jobs(manifest, public, report):
    if report["manifest"] != commitment(manifest):
        raise ValueError("The fork capture belongs to another invoice cohort")
    markets, notices = priors_from(manifest)
    tasks = {row["id"]: row for row in manifest["rows"]}
    board = {row["id"]: row for row in public["tasks"]}
    groups = defaultdict(list)
    for row in report["rows"]:
        groups[row["id"], *row["condition"]].append(row)
    return [(tasks[uid], board[uid], public["interface"], markets[office], notices[release], rows)
            for (uid, office, release), rows in groups.items()]


def rights(manifest, public, report, workers):
    jobs = audit_jobs(manifest, public, report)
    summary = defaultdict(Counter)
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
        for data in pool.map(rights_cell, jobs):
            for key, counts in data.items():
                summary[key].update(counts)
    return {"source": commitment(report), "summary": summary}


def acquired_rights(manifest, public, report, workers):
    if report["manifest"] != commitment(manifest):
        raise ValueError("The action-rights report belongs to another held-out execution")
    jobs, arms = [], []
    summary = {}
    for arm in manifest["policies"]:
        episodes = []
        for episode in report["episodes"]:
            run = episode["policies"][arm]
            early = [receipt for receipt in run["purchases"] if receipt[0] < episode["arrival"]]
            if early:
                episodes.append({key: episode[key] for key in ("id", "rounds", "arrival", "condition")} |
                                {"estimated": {"round": early[0][0]}, "policies": {BUY: run}})
        tasks = audit_jobs(manifest, public, {"manifest": report["manifest"], "rows": episodes})
        jobs.extend(tasks)
        arms.extend([arm] * len(tasks))
        summary[arm] = {"episodes": len(report["episodes"]), "early_purchases": len(episodes), "rights": defaultdict(Counter)}
    if jobs:
        with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
            for arm, values in zip(arms, pool.map(rights_cell, jobs), strict=True):
                for key, counts in values.items():
                    summary[arm]["rights"][key].update(counts)
    return {"source": commitment(report), "summary": summary}


def attribute(manifest, public, report, workers):
    jobs = audit_jobs(manifest, public, report)
    markets, _ = priors_from(manifest)
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
        rows = [row for tile in pool.map(attribute_cell, jobs) for row in tile]
    totals = defaultdict(Counter)
    for row in rows:
        for bucket in ("all", row["market"], row["layout"]):
            totals[bucket].update(cases=1, current_settlement_changed=row["current_settlement_changed"])
            totals[bucket].update({key: row["mass"] * row[key] for key in (
                "current_before_receipt_fee", "later_before_receipt_fees", "total_fee_difference", "delta")})
    values = [stats["delta"] for key, stats in totals.items() if key not in markets and key != "all"]
    rng = Random(16431)
    replicates = sorted(sum(rng.choices(values, k=len(values))) for _ in range(20_000))
    return {"source": commitment(report), "summary": totals, "weighted_delta_descriptive_95pct": [replicates[500], replicates[19499]],
            "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--live", action="store_true")
    mode.add_argument("--replay", action="store_true")
    mode.add_argument("--signed", action="store_true")
    mode.add_argument("--attribute", action="store_true")
    mode.add_argument("--rights", action="store_true")
    mode.add_argument("--rollout-rights", action="store_true")
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--briefed", action="store_true")
    parser.add_argument("--workers", default=10, type=int)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Use at least one worker")
    if args.briefed and not args.rollout_rights:
        parser.error("The briefed scope option applies to the reference-rollout rights audit")
    if args.rollout_rights:
        paths = ((source.BRIEFED_MANIFEST, source.BRIEFED_PUBLIC, source.BRIEFED_REPORT) if args.briefed else
                 (source.ROLLOUT_MANIFEST, source.ROLLOUT_PUBLIC, source.ROLLOUT_REPORT))
        report = acquired_rights(*(billing.load(path) for path in paths), args.workers)
        output = ROLLOUT_RIGHTS.with_name(f"{ROLLOUT_RIGHTS.stem}_briefed.json") if args.briefed else ROLLOUT_RIGHTS
        save_or_check(output, report, args.record)
        print(encode(report["summary"]))
        raise SystemExit
    manifest, public = billing.load(source.MANIFEST), billing.load(source.PUBLIC)
    if args.signed:
        verified = signed(manifest, public, billing.load(OUT))
        save_or_check(SIGNED, verified, args.record)
        print(encode(verified))
    elif args.attribute:
        report = attribute(manifest, public, billing.load(OUT), args.workers)
        save_or_check(ATTRIBUTION, report, args.record)
        print(encode(report["summary"]))
    elif args.rights:
        report = rights(manifest, public, billing.load(OUT), args.workers)
        save_or_check(RIGHTS, report, args.record)
        print(encode(report["summary"]))
    else:
        client = Campus(FLASH, flash_output_cap=ANSWER_LIMIT) if args.live else None
        report = evaluate(manifest, public, billing.load(source.REPORT), client, args.workers)
        save_or_check(OUT, report, args.record)
        print(encode({"summary": {key: value for key, value in report["summary"].items() if key.startswith("all")},
                      "requests": report["requests"]}))
