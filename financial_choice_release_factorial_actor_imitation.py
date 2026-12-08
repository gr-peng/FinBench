"""Recover the frozen actor's admissible choices and test a forecastable action policy."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import permutations

from financial_choice_release_factorial_actor_eval import MANIFEST, PUBLIC, REPORT
from financial_choice_release_factorial_bench import billing, commitment, encode, save_or_check
from financial_choice_release_factorial_market import market_layouts, priors_from, variant
from financial_choice_release_factorial_market_eval import ADAPT
from financial_choice_release_factorial_serve import serve

OUT = REPORT.with_name("financial_choice_release_factorial_executor_imitation.json")
ORDERS = tuple(permutations(range(5)))


def recover(job):
    task, published, interface, market, notices, traces = job
    case = market_layouts()[task["layout"]]
    samples = Counter()
    for row in traces:
        outcome = row["policies"][ADAPT]
        replay = iter(outcome["requests"])
        office, version = row["condition"]
        visible = {}
        announced = False

        def observe(event):
            nonlocal announced
            visible["event"] = event
            if event["type"] == "turn":
                visible["opening"] = event
            if event["type"] == "notice" and event["version"] == "current":
                announced = True

        def choose():
            event = visible["event"]
            opening = visible["opening"]
            decision = next(replay)
            if (decision["stage"], decision["round"]) != (event["type"], event["round"]):
                raise ValueError("The actor action was recorded at a different public stage")
            request = decision["request"]
            if "action" in request and len(event["available_actions"]) > 1:
                choices = tuple(event["available_actions"])
                action = request["action"]
                if action not in choices:
                    raise ValueError("The recorded execution contradicts its admissible public menu")
                fee = event.get("fee", 0)
                phase = "receipt" if event["type"] == "receipt" else ("published" if announced else "pending")
                cash = opening["wallet"]["cash"] - fee
                samples[phase, cash, opening["baseline_action"], choices, action] += 1
            return request

        actual = serve(case, variant(task, row["rounds"]), published, interface, observe, choose,
                       notice_at=row["arrival"], arrival_weights=notices[version], market_prior=market[office])
        if next(replay, None) is not None or actual != outcome["result"]:
            raise ValueError("The actor trace did not reproduce under the same signed-tool contract")
    return task["seed"], task["layout"], samples


def fit(samples):
    def score(order):
        ranks = {action: i for i, action in enumerate(order)}
        return sum(n * (min(menu, key=ranks.__getitem__) == actual) for (menu, actual), n in samples.items())

    return max(ORDERS, key=score)


def evaluate(rows):
    classifications, fitted = defaultdict(Counter), {}
    seeds = sorted({seed for seed, _, _ in rows})
    for held in seeds:
        training = defaultdict(Counter)
        for seed, _, samples in rows:
            if seed == held:
                continue
            for (phase, cash, _, menu, actual), n in samples.items():
                for group in ((), (phase,), (phase, cash)):
                    training[group][menu, actual] += n
        policies = {group: fit(labels) for group, labels in training.items()}
        fitted[str(held)] = {"/".join(map(str, key)) or "all": value for key, value in policies.items()}
        for seed, layout, samples in rows:
            if seed != held:
                continue
            for (phase, cash, nominal, menu, actual), n in samples.items():
                global_policy = policies[()]
                phase_policy = policies.get((phase,), global_policy)
                cash_policy = policies.get((phase, cash), phase_policy)
                choices = {"reference": nominal if nominal in menu else menu[0],
                           "global": next(a for a in global_policy if a in menu),
                           "phase": next(a for a in phase_policy if a in menu),
                           "phase/cash": next(a for a in cash_policy if a in menu)}
                for key in ("all", f"seed-{held}", phase, layout):
                    classifications[key]["samples"] += n
                    for name, action in choices.items():
                        classifications[key][name] += n * int(action == actual)
    return classifications, fitted


def run(manifest, public, capture, workers):
    if capture["manifest"] != commitment(manifest):
        raise ValueError("The actor capture belongs to another benchmark")
    market, notices = priors_from(manifest)
    tasks = {row["id"]: row for row in manifest["rows"]}
    board = {row["id"]: row for row in public["tasks"]}
    episodes = defaultdict(list)
    for episode in capture["episodes"]:
        episodes[episode["id"]].append(episode)
    jobs = [(tasks[uid], board[uid], public["interface"], market, notices, traces) for uid, traces in episodes.items()]
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
        rows = list(pool.map(recover, jobs))
    accuracy, rankings = evaluate(rows)
    return {"capture": commitment(capture), "summary": accuracy, "rankings": rankings}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Use at least one worker")
    report = run(billing.load(MANIFEST), billing.load(PUBLIC), billing.load(REPORT), args.workers)
    save_or_check(OUT, report, args.record)
    print(encode(report["summary"]))
