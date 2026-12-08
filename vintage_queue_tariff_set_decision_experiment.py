"""Test set-valued repair and paid historical invoices on new archived workflows."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import groupby
import json

import numpy as np

from campus_api import Campus, FLASH, cost
import vintage_queue_growth_window as growth
import vintage_queue_tariff_falsification as audit
import vintage_queue_tariff_falsification_diagnostic as derivation
import vintage_queue_tariff_falsification_experiment as prior
import vintage_queue_tariff_open_grammar as language
import vintage_queue_tariff_set_decision as sets
import vintage_queue_tariff_synthesis as synth

ROOT, files, record, archive = prior.ROOT, prior.files, prior.record, prior.archive
NAME = "vintage_queue_tariff_set_decision"
PROTOCOL = prior.PROTOCOL.with_name(f"{NAME}_protocol.json")
MANIFEST = prior.MANIFEST.with_name(f"{NAME}_sources_normalized.json")
REQUESTS = prior.REQUESTS.with_name(f"{NAME}_requests.json")
RESPONSES = prior.RESPONSES.with_name(f"{NAME}_responses.json")
SUMMARY = prior.SUMMARY.with_name(f"{NAME}_summary.json")
TRACE = prior.TRACE.with_name(f"{NAME}_traces.json.gz")
SEAL = prior.SEAL.with_name(f"{NAME}_sha256.json")
TRUTH = {
    "product": prior.TRUTH["product"],
    "mixed": language.ExtendedTariff(1, 1, 1, 1, ("multiply", "x", ("add", "x", "y"))),
    "outside": language.ExtendedTariff(2, 2, 1, 1, ("multiply", ("add", "x", "y"), ("add", "x", "y"))),
    "supported": prior.TRUTH["supported"],
}
CONTROLS = ("single", "set", "latest", "entropy", "minimax1", "minimax2", "bayes2", "exact")


def registration():
    paths = (PROTOCOL, prior.SEAL, ROOT / f"{NAME}.py", ROOT / f"{NAME}_experiment.py",
             ROOT / "vintage_queue_tariff_falsification_diagnostic.py",
             ROOT / "vintage_queue_tariff_open_grammar.py", ROOT / "vintage_queue_growth_window.py")
    return {str(p.relative_to(ROOT)): files.sha(p.read_bytes()) for p in paths}


def acquire(cfg):
    with ThreadPoolExecutor(max_workers=2) as workers:
        assets = dict(workers.map(archive.philly.acquire, cfg["receivers"].items()))
    record(MANIFEST, dict(registration=registration(), assets=assets))
    print(f"Pinned {len(assets)} set-decision workbooks", flush=True)


def read_copy(x, invoices, ledger):
    if x not in invoices:
        raise ValueError("The itemized invoice must belong to a previously executed workflow")
    return ledger[x]


def model_prompt(options, payoff, groups, price, remaining):
    return (
        "Choose whether to buy one previously settled invoice before dispatch. Costs are in the same "
        "units. Use minimax regret: after a reply you may choose either workflow to minimize its maximum "
        "loss across fees still possible. Scan prospective outcomes, not merely the number of hypotheses. "
        "You may decline. Only return an object {\"invoice\":index} using the shown zero-based index, "
        "or {\"invoice\":null}. The invoice price and remaining budget are "
        + json.dumps([price, remaining]) + ". Current max regret by action: " + json.dumps(payoff)
        + ". Candidate invoice queries and the worst regret after each possible charge: "
        + json.dumps([dict(index=i, features=point, replies=rows)
                      for i, (point, rows) in enumerate(zip(options, groups, strict=True))], separators=(",", ":"))
    )


def request(prompt, mode, pending, replies):
    key = files.sha(prompt.encode())
    pending[key] = prompt
    if mode == "prepare":
        return None, key
    if replies[key]["prompt"] != prompt:
        raise ValueError("Invoice response is not bound to the same factual decision")
    text = replies[key]["response"]["text"]
    try:
        answer = json.loads(text)
    except (ValueError, TypeError):
        return None, key
    if type(answer) is not dict or set(answer) != {"invoice"} or type(answer["invoice"]) is not int:
        return None, key
    return answer["invoice"], key


def open_one(policy, costs, posterior, options, fee, remaining, ask):
    quoted = [posterior[:, sets.INDEX[x]] for x in options]
    regrets = costs - costs.min(axis=0)
    if policy in ("minimax1", "minimax2", "bayes2"):
        depth = 1 if policy == "minimax1" else min(2, remaining)
        method = "bayes" if policy == "bayes2" else "minimax"
        return sets.assess(regrets, quoted, fee, depth, method).query, None
    if policy == "model":
        prompt = model_prompt(options, sets.worst_regret(costs).round(6).tolist(),
                              sets.partition_stats(regrets, quoted), fee, remaining)
        answer, key = ask(prompt)
        return (answer if answer is not None and 0 <= answer < len(options) else None), key
    if policy == "latest":
        return 0, None
    return max(range(len(options)), key=lambda j: sets.information(quoted[j])), None


def choose_policy(policy, costs, posterior, choices, paid, cfg, fee, ask):
    if (not len(posterior) or not choices or not paid or policy in ("set", "single", "exact")
            or min(sets.worst_regret(costs)) <= 1e-9):
        return None, None
    return open_one(policy, costs, posterior, choices, fee, paid, ask)


def rollout(cases, actual, cfg, policy, fee, ask=None):
    original = synth.Grammar(synth.library())
    bank = np.array([language.semantic_vector(x) for x in original.formulas], dtype=np.int16)
    possible = bank
    width = 1 if policy == "exact" else cfg["width"]
    coarse, factual, read = [], {}, {}
    target = np.array(language.semantic_vector(actual))
    trace, model_key = [], None
    attempted, expanded = False, False
    for _, today in groupby(cases, key=lambda row: row.day):
        staged = []
        for row in today:
            inputs = list(reversed(factual))
            query_list = []
            while True:
                costs = sets.action_costs(row.public, possible if len(possible) else bank)
                choices = [x for x in inputs if x not in read and len(possible)
                           and np.ptp(possible[:, sets.INDEX[x]]) > 0]
                budget = cfg["query_cap"] - len(read) if expanded else 0
                if policy == "model" and model_key is not None:
                    budget = 0
                query, key = choose_policy(policy, costs, possible, choices, budget, cfg, fee, ask)
                if key is not None:
                    model_key = key
                if query is None:
                    break
                x = choices[query]
                observed = read_copy(x, inputs, factual)
                read[x] = observed
                query_list.append([*x, observed])
                possible = sets.restrict(possible, x, observed, 1)
            cap = sets.worst_regret(costs)
            if policy == "bayes2":
                choice = int(np.argmin(costs.mean(axis=1)))
            else:
                choice = int(np.argmin(cap))
            prices = tuple(actual.fee(x) for x in row.delays)
            realized = tuple(c + price for c, price in zip(row.base, prices, strict=True))
            delay = row.delays[choice]
            staged.append((audit.Invoice(delay, prices[choice] // width), prices[choice]))
            fees = possible[:, sets.INDEX[row.delays[1 - choice]]]
            span = (int(fees.min()), int(fees.max())) if len(fees) else None
            covered = span is not None and span[0] <= prices[1 - choice] <= span[1]
            trace.append(dict(
                authority=row.authority, day=row.day, cost=realized[choice] + fee * len(query_list),
                operational=realized[choice], regret=realized[choice] - min(realized),
                worst_bound=float(cap[choice]) if len(possible) else None, paid_queries=query_list,
                chose=choice, covered=covered, false_exact=span is not None and span[0] == span[1] and not covered,
                recovered=len(possible) == 1 and bool(np.all(possible[0] == target)),
                support=len(possible), decision=bool(len(possible) > 0 and cap[choice] <= 1e-9), reach=expanded,
            ))
        for receipt, amount in staged:
            if receipt.delay in factual and factual[receipt.delay] != amount:
                raise ValueError("A versioned invoice returned unequal exact charges from the same formula")
            factual[receipt.delay] = amount
            coarse.append(receipt)
            possible = sets.restrict(possible, receipt.delay, receipt.bucket, width)
        if not len(possible) and not attempted and len(factual) >= cfg["minimum_inputs"]:
            attempted = True
            if policy == "single":
                expr = derivation.find_term(coarse, width)
                part = [] if expr is None else [np.array([language.amount(expr, x) for x in language.DOMAIN])]
                possible = sets.fee_tables(part, coarse, width)
            else:
                possible = sets.compiled(coarse, width)
            if len(possible):
                expanded = True
                bank = possible
    stats = Counter(
        batches=len(trace), expanded=int(expanded), prompts=int(model_key is not None),
        final_models=len(possible),
        final_truth=int(np.any(np.all(possible == target, axis=1))),
    )
    for row in trace:
        for key in ("cost", "operational", "regret", "covered", "false_exact", "recovered", "decision", "reach"):
            stats[key] += row[key]
        stats["queries"] += len(row["paid_queries"])
    return dict(stats), trace


def demo():
    # Each single query leaves one optimal action for each hypothesis in both branches.
    regrets = np.array(((0, 3, 3, 0), (3, 0, 0, 3)))
    options = (np.array([0, 0, 1, 1]), np.array([0, 1, 0, 1]))
    one, two = [sets.assess(regrets, options, 1, d, "minimax") for d in (1, 2)]
    return dict(one=dict(query=one.query, loss=one.objective), two=dict(query=two.query, loss=two.objective))


def live():
    pending = files.load(REQUESTS)
    replies = files.load(RESPONSES) if RESPONSES.exists() else {}
    client = Campus(FLASH)
    for key, prompt in pending.items():
        if key in replies:
            if replies[key]["prompt"] != prompt:
                raise ValueError("Saved invoice query prompt differs")
            continue
        answer = client.complete(prompt, "vintage-queue-tariff-set-decision", limit=96)
        replies[key] = dict(prompt=prompt, response=answer)
        files.save(RESPONSES, replies)
        print(f"Archived invoice decisions {len(replies)}/{len(pending)}", flush=True)


def collect(cfg, mode):
    manifest = files.load(MANIFEST)
    if manifest["registration"] != registration():
        raise ValueError("Held acquisition does not match the frozen query policies")
    base_study = prior.prior
    receipts = base_study.prior.prior.prior.prior
    pconf, cconf, qconf, _, base = receipts.configs()
    qconf |= {"seed": cfg["seed"]}
    releases = files.load(base_study.queue.prior.PARENT.parent.prior.prior.PROTOCOL)["receiver_vintages"]
    sources = {c: tuple(growth.editions(archive.philly.archive, c, row, releases))
               for c, row in manifest["assets"].items()}
    service = base_study.queue
    data = {k: tuple(service.archived_batches(qconf, base, sources, releases, k)) for k in qconf["macro_profiles"]}
    data["edgar"] = tuple(sorted(service.sec_batches(qconf, base), key=lambda b: b.authority.split("/")[1]))
    responses = files.load(RESPONSES) if mode != "prepare" else {}
    pending, scores, traces = {}, {}, {}
    def ask(prompt):
        return request(prompt, mode, pending, responses)

    for term, layout in (("early", pconf["early_layout"]), ("late", qconf["layouts"]["elastic"])):
        for name, cases in data.items():
            sec = name == "edgar"
            days = tuple(b.authority.split("/")[1] if sec else b.authority for b in cases)
            receiver = receipts.Receiver(pconf, cconf, qconf, base, layout, cases, (name,) * len(cases))
            market = base_study.prior.collect(receiver, days, ((0, 1), tuple(layout["exports"])))
            for style, actual in TRUTH.items():
                for fee in cfg["fees"]:
                    key = f"{name}/{term}/{style}/fee{fee}"
                    policies = list(CONTROLS)
                    if style in ("product", "mixed") and fee == cfg["fees"][0]:
                        policies.append("model")
                    scores[key], traces[key] = {}, {}
                    for policy in policies:
                        if mode == "prepare" and policy != "model":
                            continue
                        stats, detail = rollout(market, actual, cfg, policy, fee, ask)
                        scores[key][policy], traces[key][policy] = stats, detail
    # A separate synthetic decision where a single exact lookup has no worst-case benefit.
    regrets = np.array(((0, 3, 3, 0), (3, 0, 0, 3)))
    options = (np.array([0, 0, 1, 1]), np.array([0, 1, 0, 1]))
    analytic, _ = ask(model_prompt(((0, 1), (1, 0)), (3, 3), sets.partition_stats(regrets, options), 1, 2))
    if mode == "prepare":
        record(REQUESTS, pending)
        print(f"Prepared {len(pending)} distinct invoice-decision requests")
        return None, None
    if pending != files.load(REQUESTS):
        raise ValueError("Model decision replay did not reproduce the registered prompts")
    spending = {key: cost(row["response"]["usage"]["prompt_tokens"], row["response"]["usage"]["completion_tokens"], FLASH)
                for key, row in responses.items()}
    return dict(profiles=scores, analytic=demo() | {"model_query": analytic}, api_rmb=spending,
                source=files.sha(MANIFEST.read_bytes())), traces


def run(args):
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
        hashes = {str(x.relative_to(ROOT)): files.sha(x.read_bytes()) for x in paths}
        if args.record:
            record(SEAL, hashes)
        elif hashes != files.load(SEAL):
            raise ValueError("Set-decision replay did not reproduce")
        print(f"Verified {sum(p['set']['batches'] for p in summary['profiles'].values())} set-decision cases")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    flags = parser.add_mutually_exclusive_group()
    for flag in ("download", "prepare", "live", "record"):
        flags.add_argument(f"--{flag}", action="store_true")
    run(parser.parse_args())
