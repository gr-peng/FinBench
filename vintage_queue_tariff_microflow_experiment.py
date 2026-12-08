"""Test executable contrast acquisition and scope-aware transfer on held releases."""

import argparse
from collections import Counter
from functools import lru_cache
from itertools import groupby, product
import json

import numpy as np

from campus_api import Campus, FLASH, cost
import vintage_feedback_queue_experiment as queue
import vintage_queue_tariff_microflow as micro
import vintage_queue_tariff_set_decision_experiment as previous

NAME = "vintage_queue_tariff_microflow"
ROOT, files, record, archive = previous.ROOT, previous.files, previous.record, previous.archive
PROTOCOL = previous.PROTOCOL.with_name(f"{NAME}_protocol.json")
MANIFEST = previous.MANIFEST.with_name(f"{NAME}_sources.json")
REQUESTS = previous.REQUESTS.with_name(f"{NAME}_requests.json")
RESPONSES = previous.RESPONSES.with_name(f"{NAME}_responses.json")
SUMMARY = previous.SUMMARY.with_name(f"{NAME}_summary.json")
TRACE = previous.TRACE.with_name(f"{NAME}_traces.json.gz")
SEAL = previous.SEAL.with_name(f"{NAME}_sha256.json")
POLICIES = ("coarse", "history", "portable", "scoped", "known_scope")


def registration():
    paths = (PROTOCOL, previous.SEAL, ROOT / f"{NAME}.py", ROOT / f"{NAME}_experiment.py")
    return {str(path.relative_to(ROOT)): files.sha(path.read_bytes()) for path in paths}


def acquire(cfg):
    assets = dict(archive.philly.acquire(item) for item in cfg["receivers"].items())
    record(MANIFEST, dict(registration=registration(), assets=assets))
    print(f"Pinned {len(assets)} pilot workbooks", flush=True)


@lru_cache(maxsize=1)
def original_bank():
    return np.array([previous.language.semantic_vector(f) for f in previous.synth.library()], dtype=np.int16)


@lru_cache(maxsize=1024)
def repair(coarse, width):
    return previous.sets.compiled(coarse, width)


def panel_data(cfg, manifest):
    study = previous.prior.prior
    receipts = study.prior.prior.prior.prior
    pconf, cconf, qconf, _, base = receipts.configs()
    qconf |= {"seed": cfg["seed"]}
    releases = files.load(queue.prior.PARENT.parent.prior.prior.PROTOCOL)["receiver_vintages"]
    books = {code: tuple(previous.growth.editions(archive.philly.archive, code, row, releases))
             for code, row in manifest["assets"].items()}
    data = {name: tuple(queue.archived_batches(qconf, base, books, releases, name))
            for name in qconf["macro_profiles"]}
    data["edgar"] = tuple(sorted(queue.sec_batches(qconf, base), key=lambda b: b.authority.split("/")[1]))
    for term, layout in (("early", pconf["early_layout"]), ("late", qconf["layouts"]["elastic"])):
        for name, batches in data.items():
            days = tuple(b.authority.split("/")[1] if name == "edgar" else b.authority for b in batches)
            receiver = receipts.Receiver(pconf, cconf, qconf, base, layout, batches, (name,) * len(batches))
            cohorts = ((0, 1), tuple(layout["exports"]))
            market = study.prior.collect(receiver, days, cohorts)
            slots = [queue.slots(batch, layout) for batch in batches]
            flows = [micro.legal_flows(tuple(slot.deadline for slot in group), cohorts) for group in slots]
            yield name, term, receiver, market, slots, cohorts, flows


def snapshot(row, support, waivers, factual, flows, price):
    """Measure the first missing decision contrast while holding the production prefix fixed."""
    costs = previous.sets.action_costs(row.public, support)
    _, residual = micro.choose(costs)
    if residual <= 1e-9:
        return None
    exact = np.ones(len(support), dtype=bool)
    for delay, bill in factual.items():
        exact &= support[:, previous.sets.INDEX[delay]] == bill
    if not np.any(exact):
        return dict(before=residual, all_history=None)
    _, exact_loss = micro.choose(costs[:, exact])
    trials = []
    for flow in flows:
        query = micro.Query("pilot", flow.delay, flow.order)
        branches = micro.evaluate(query, costs[:, exact], support[exact], waivers[exact],
                                  price, 0, float("inf"))
        trials.append((max(x["regret"] for x in branches), query.delay, query.order))
    best = min(trials, default=(exact_loss, None, None))
    return dict(before=residual, all_history=exact_loss, after_pilot=best[0], exposure=best[1],
                order=best[2], executed_exposures=len(factual), feasible_pilot_exposures=len(flows))


def model_prompt(stop, menu):
    options = [dict(index=i, source=q.source, exposure=q.delay, order=q.order, outcomes=rows)
               for i, (q, (_, rows)) in enumerate(menu.items())]
    for opt in options:
        for row in opt["outcomes"]:
            row.update(regret=round(row["regret"], 6), paid=round(row["paid"], 6))
    return ("Choose at most one evidence acquisition before dispatch. Minimize the worst, over possible replies, "
            "of fee paid plus deployment regret after optimally choosing a dispatch given that reply. "
            "If no choice strictly improves on stopping, return {\"invoice\":null}. Otherwise return "
            "{\"invoice\":index} only. Stop regret: " + str(round(stop, 6)) +
            ". Possible acquisitions and reply-dependent losses: " + json.dumps(options, separators=(",", ":")))


def rollout(panel, tariff, waiver, cfg, policy, price, ask=None):
    receiver, market, slots, cohorts, flows = panel
    widths = cfg["width"]
    scopes = cfg["waivers"] if policy in ("scoped", "model", "coarse") else (waiver if policy == "known_scope" else 0,)
    bank = np.repeat(original_bank(), len(scopes), axis=0)
    waivers = np.tile(scopes, len(original_bank()))
    ordinary = np.ones(len(bank), dtype=bool)
    joint = ordinary.copy()
    target = np.array(previous.language.semantic_vector(tariff))
    truth = np.all(bank == target, axis=1)
    factual, bought, pilot_read = {}, set(), set()
    coarse, trace = [], []
    paid_count = 0
    repaired = attempted = disavowed = model_asked = False
    diagnostic = None
    for _, today in groupby(enumerate(market), key=lambda item: item[1].day):
        staged = []
        for i, row in today:
            tables = bank[joint] if np.any(joint) else bank
            costs = previous.sets.action_costs(row.public, tables)
            initial, stop = micro.choose(costs)
            if policy == "coarse" and repaired and diagnostic is None:
                diagnostic = snapshot(row, tables, waivers[joint], factual, flows[i], price) if np.any(joint) else None
            observed, rolled, request = None, False, None
            if policy != "coarse" and repaired and paid_count < cfg["query_cap"] and stop > 1e-9 and np.any(joint):
                options = [micro.Query("history", x) for x in reversed(factual) if x not in bought]
                if policy != "history" and not disavowed:
                    options.extend(micro.Query("pilot", f.delay, f.order) for f in flows[i]
                                   if f.delay not in pilot_read and price.charge(len(f.order), cfg["trial_max_bill"])
                                   <= cfg["max_payment"])
                menu = micro.menu(costs, tables, waivers[joint], options, price, cfg["copy_fee"], cfg["max_payment"])
                planned = micro.pick(menu, stop)
                query = planned
                if policy == "model" and not model_asked and planned is not None and planned.source == "pilot":
                    model_asked = True
                    shortlist = dict(sorted(menu.items(), key=lambda item: item[1][0])[:6])
                    # Copy rows so prompt serialization cannot change the policy's optimization scores.
                    shortlist = {key: (loss, [entry.copy() for entry in rows])
                                 for key, (loss, rows) in shortlist.items()}
                    selected, request = ask(model_prompt(stop, shortlist))
                    query = list(shortlist)[selected] if selected is not None and 0 <= selected < len(shortlist) else None
                if query is not None:
                    paid_count += 1
                    if query.source == "history":
                        bought.add(query.delay)
                        observed = dict(delay=query.delay, bill=factual[query.delay], charge=cfg["copy_fee"])
                    else:
                        pilot_read.add(query.delay)
                        flow = micro.Flow(query.order, query.delay)
                        observed = micro.execute(receiver.engine, receiver.batches[i], slots[i], cohorts, flow, tariff,
                                                 waiver, price, cfg["seed"] + i)
                        if observed["bill"] > cfg["trial_max_bill"]:
                            raise ValueError("Pilot interface violated the hard bill ceiling")
                    restriction = micro.replies(query, bank, waivers) == observed["bill"]
                    ordinary, joint, rolled = micro.reconcile(ordinary, joint, restriction, query.source)
                    disavowed |= rolled
                    observed.update(source=query.source, planned_bound=menu[query][0])
                    tables = bank[joint] if np.any(joint) else bank
                    costs = previous.sets.action_costs(row.public, tables)
            selected, bound = micro.choose(costs)
            bills = tuple(tariff.fee(d) for d in row.delays)
            realized = tuple(float(base + bill) for base, bill in zip(row.base, bills, strict=True))
            delay = row.delays[selected]
            staged.append((delay, bills[selected]))
            fees = bank[joint, previous.sets.INDEX[row.delays[1 - selected]]]
            production = realized[selected]
            alternative = bills[1 - selected]
            trace.append(dict(day=row.day, authority=row.authority, selected=selected, pre_action=initial,
                              pre_bound=stop, bound=bound if np.any(joint) else None, repaired=repaired,
                              execution=production, regret=production - min(realized),
                              paid=observed["charge"] if observed else 0, observed=observed, request=request,
                              rollback=rolled, released_rollback=False, support=int(np.sum(joint)),
                              truth=bool(np.any(joint & truth)), coverage=int(alternative in fees),
                              wrong_unique=bool(len(fees) and np.all(fees == fees[0]) and alternative != fees[0])))
        for delay, bill in staged:
            if factual.setdefault(delay, bill) != bill:
                raise ValueError("The same production exposure was billed differently")
            label = bill // widths
            coarse.append(previous.audit.Invoice(delay, label))
            restrict = bank[:, previous.sets.INDEX[delay]] // widths == label
            ordinary, joint, rolled = micro.reconcile(ordinary, joint, restrict, "history")
            trace[-1]["released_rollback"] |= rolled
            disavowed |= rolled
        if not np.any(ordinary) and not attempted and len(factual) >= cfg["minimum_inputs"]:
            attempted = True
            expanded = repair(tuple(dict.fromkeys(coarse)), widths)
            if len(expanded):
                bank = np.repeat(expanded, len(scopes), axis=0)
                waivers = np.tile(scopes, len(expanded))
                ordinary = np.ones(len(bank), dtype=bool)
                joint = ordinary.copy()
                truth = np.all(bank == target, axis=1)
                repaired = True
    stats = Counter(batches=len(trace), prompts=int(model_asked), repaired=sum(r["repaired"] for r in trace))
    for row in trace:
        stats.update({name: row[name] for name in ("execution", "paid", "regret", "coverage", "wrong_unique")})
        stats["truth_after_repair"] += row["truth"] and row["repaired"]
        stats["total"] += row["execution"] + row["paid"]
        stats["rollback"] += row["rollback"] or row["released_rollback"]
        if row["observed"]:
            stats[row["observed"]["source"]] += 1
            stats["purchases_changed_action"] += row["pre_action"] != row["selected"]
    return dict(stats), trace, diagnostic


def analytic():
    domain = previous.sets.DOMAIN
    tables = np.array([[2 * x for x, y in domain], [0 for x, y in domain]])
    costs = np.array([[1, 1], [2, 0]])
    query = micro.Query("pilot", (1, 0), (1, 0, 2))
    price = micro.Pricing(.25, .125, 1 / 128)
    zero = micro.evaluate(query, costs, tables, np.zeros(2), price, .25, 4)
    crossed = micro.evaluate(query, np.repeat(costs, 2, axis=1), np.repeat(tables, 2, axis=0),
                             np.tile((0, 3), 2), price, .25, 4)
    assert micro.pick({query: (max(x["paid"] + x["regret"] for x in zero), zero)}, 1) == query
    assert micro.pick({query: (max(x["paid"] + x["regret"] for x in crossed), crossed)}, 1) is None
    return dict(stop=1, no_waiver=zero, unknown_waiver=crossed)


def collect(cfg, mode):
    manifest = files.load(MANIFEST)
    if manifest["registration"] != registration():
        raise ValueError("Acquired sources do not match the frozen implementation")
    responses = files.load(RESPONSES) if mode == "replay" else {}
    pending, results, traces, diagnostics = {}, {}, {}, {}

    def ask(prompt):
        return previous.request(prompt, mode, pending, responses)

    for name, term, *panel in panel_data(cfg, manifest):
        for style, waiver, setup in product(cfg["tariffs"], cfg["waivers"], cfg["trial_setups"]):
            model = (term == "late" and name != "edgar" and waiver == max(cfg["waivers"])
                     and setup == cfg["trial_setups"][0] and style in ("product", "mixed"))
            if mode == "prepare" and not model:
                continue
            key = f"{name}/{term}/{style}/waiver{waiver}/setup{setup}"
            results[key], traces[key] = {}, {}
            price = micro.Pricing(setup, cfg["trial_per_task"], cfg["trial_rate"])
            rules = (POLICIES + ("model",) * model) if mode != "prepare" else ("model",)
            for policy in rules:
                stats, rows, diagnostic = rollout(panel, previous.TRUTH[style], waiver, cfg, policy, price, ask)
                results[key][policy], traces[key][policy] = stats, rows
                if diagnostic is not None and waiver == 0 and setup == cfg["trial_setups"][0]:
                    diagnostics[key] = diagnostic
    if mode == "prepare":
        record(REQUESTS, pending)
        print(f"Prepared {len(pending)} distinct pilot menus", flush=True)
        return None, None
    if mode == "replay" and pending != files.load(REQUESTS):
        raise ValueError("Pilot replies were not replayed at the registered predecision states")
    spending = {key: cost(row["response"]["usage"]["prompt_tokens"], row["response"]["usage"]["completion_tokens"], FLASH)
                for key, row in responses.items()}
    return dict(profiles=results, contrasts=diagnostics, analytic=analytic(), api_rmb=spending), traces


def live():
    pending = files.load(REQUESTS)
    replies = files.load(RESPONSES) if RESPONSES.exists() else {}
    if not pending:
        record(RESPONSES, {})
        return
    client = Campus(FLASH)
    for key, prompt in pending.items():
        if key in replies:
            if replies[key]["prompt"] != prompt:
                raise ValueError("Saved pilot prompt differs")
            continue
        answer = client.complete(prompt, "vintage-queue-tariff-microflow", limit=96)
        replies[key] = dict(prompt=prompt, response=answer)
        files.save(RESPONSES, replies)
        print(f"Archived pilot choices {len(replies)}/{len(pending)}", flush=True)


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
        summary, traces = collect(cfg, "replay")
        record(SUMMARY, json.loads(json.dumps(summary)))
        record(TRACE, json.loads(json.dumps(traces)))
        paths = (MANIFEST, REQUESTS, RESPONSES, SUMMARY, TRACE, *(ROOT / k for k in registration()),
                 *(archive.philly.archive.RAW / row["file"] for row in files.load(MANIFEST)["assets"].values()))
        hashes = {str(x.relative_to(ROOT)): files.sha(x.read_bytes()) for x in paths}
        if args.record:
            record(SEAL, hashes)
        elif hashes != files.load(SEAL):
            raise ValueError("Pilot replay did not reproduce")
        print(f"Verified {sum(x['coarse']['batches'] for x in summary['profiles'].values())} pilot-decision cases")


if __name__ == "__main__":
    main()
