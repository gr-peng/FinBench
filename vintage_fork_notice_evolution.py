"""Teach identical-prefix counterexamples, then score frozen paid-query programs."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from itertools import accumulate
import json

from campus_api import Campus, FLASH, cost
import vintage_fork_notice_policy as policy
import vintage_fork_proposal as prior

study = prior.study
scopes = prior.scopes
files = prior.files
PROTOCOL = prior.PROTOCOL.with_name("vintage_fork_notice_evolution_protocol.json")
MANIFEST = prior.MANIFEST.with_name("vintage_fork_notice_evolution_sources.json")
FIT = prior.FIT.with_name("vintage_fork_notice_evolution_fit.json")
RESPONSES = prior.RESPONSES.with_name("vintage_fork_notice_evolution_responses.json")
OUT = prior.OUT.with_name("vintage_fork_notice_evolution.json.gz")
SUMMARY = prior.SUMMARY.with_name("vintage_fork_notice_evolution_summary.json")
SEAL = prior.SEAL.with_name("vintage_fork_notice_evolution_sha256.json")


def registration():
    paths = (PROTOCOL, prior.SEAL, prior.ROOT / "vintage_fork_notice_policy.py", prior.ROOT / "vintage_fork_notice_evolution.py")
    return {str(p.relative_to(prior.ROOT)): files.sha(p.read_bytes()) for p in paths}


def source_key(tape):
    return tape.key.split("/", 2)[1]


def notice_cases(tapes):
    return [{"fields": r.public, "tape": r.key.split("/", 1)[0], "delta": r.exact} for r in tapes]


def sample(train, count, seed):
    groups = defaultdict(list)
    for i, row in enumerate(train):
        groups[row.key.split("/", 1)[1]].append(i)
    owners = defaultdict(list)
    for name, values in sorted(groups.items()):
        offered = {train[i].key.split("/", 1)[0] for i in values}
        if offered != set(policy.TAPES) or len(values) != len(offered) or any(train[i].public != train[values[0]].public for i in values):
            raise ValueError("Paired futures must have the same payable prefix")
        owners[source_key(train[values[0]])].append((sha256(f"{seed}/{name}".encode()).hexdigest(), values))
    return [ids for each in owners.values() for _, ids in sorted(each)[:count]]


def make_packet(train, ids, fee, old):
    rows, packed, costs = [], [], {}
    for group in ids:
        inputs = train[group[0]].public
        entries = []
        for i in group:
            row = train[i]
            exact = row.envelopes[-1]
            if exact.lower != exact.upper or exact.lower != row.exact:
                raise ValueError("Prompt attempted to show an unpaid shadow outcome")
            tape = row.key.split("/", 1)[0]
            bits = {signal: policy.signal(tape, signal) for signal in policy.NOTICES}
            entry = {"notice_bits": bits, "regional_minus_incumbent": exact.observed}
            entries.append(entry)
            rows.append({"fields": inputs, "tape": tape, "delta": exact.observed})
            costs[i] = exact.acquired
        change = min(e["regional_minus_incumbent"] for e in entries) < 0 < max(e["regional_minus_incumbent"] for e in entries)
        blind = min(0, sum(e["regional_minus_incumbent"] for e in entries))
        values = {}
        for notice in policy.NOTICES:
            informed = sum(min(0, sum(r["regional_minus_incumbent"] for r in entries if r["notice_bits"][notice] == bit))
                           for bit in (0, 1))
            values[notice] = blind - informed - len(entries) * fee
        packed.append(dict(live=inputs, old_action=policy.leaf(old, inputs), alternatives=entries,
                           opposite_actions=change, net_receipt_value=values))
    return rows, packed, costs


def prompt(packet, mode, old, fee, seed):
    if mode == "paired":
        examples = packet
        instruction = ("Each group fixes the live inputs and changes only the future contract. The old action is committed before future arrivals. "
                       "Opposite actions flag a counterexample to any constant decision at this prefix. For each receipt the net value is relative to the best no-receipt action across that group's equal-weight alternatives. "
                       "Use the positive-value counterexamples to revise when the tool is called. Include narrow query rules and preserve working behavior elsewhere.")
    else:
        examples = [{"live": group["live"], **entry} for group in packet for entry in group["alternatives"]]
        examples.sort(key=lambda entry: sha256(f"{seed}/{json.dumps(entry,sort_keys=True)}".encode()).digest())
        instruction = "These trajectories give development feedback. Revise the old program. Include several distinct candidate strategies."
    return (
        "Maintain a financial archive agent. At a real fork choose 0 to retain its current snapshot policy or 1 to continue regional reads. "
        "regional_minus_incumbent is the signed multi-release expense difference; negative means 1 was cheaper. The future is hidden when choosing. "
        f"A policy may buy exactly zero or one binding notice for {fee} cost units: " + json.dumps(policy.NOTICES) + ". "
        "Live integer fields: " + json.dumps(prior.DEFINITIONS) + ". "
        "Return JSON only with three candidates. Valid terminals are 0, 1, or {\"notice\":\"next_snapshot\",\"zero\":0,\"one\":1}. "
        "An internal node has field, integer cutoff, le, gt. Maximum two live-field splits per path. The zero and one actions are run only after the receipt is paid. Your programs may not use scenario IDs, hidden outcomes, or predictions as fields. "
        "Old program: " + json.dumps(old, separators=(",", ":")) + ". " + instruction + " Evidence: " + json.dumps(examples, separators=(",", ":")) +
        ". Return {\"candidates\":[program1,program2,program3]} with three complete programs."
    )


def pay_answer(client, transcript, label, text):
    if label not in transcript:
        if client is None:
            raise ValueError(f"Missing archived campus response {label}")
        answer = client.complete(text, f"vintage-fork-notice-evolution/{label}", limit=640)
        transcript[label] = {"prompt": text, "response": answer}
        files.save(RESPONSES, transcript)
        print(f"Captured notice-policy candidates for {label}", flush=True)
    item = transcript[label]
    if item["prompt"] != text:
        raise ValueError("Archived answer prompt does not match")
    return policy.parse_response(item["response"]["text"])


def capabilities(tapes, programs, fee):
    masks, charges = {}, {}
    for name, tree in programs.items():
        selected = set()
        ask = 0
        for i, row in enumerate(tapes):
            desk = policy.Desk(row.key.split("/", 1)[0], fee)
            if policy.decision(tree, row.public, desk):
                selected.add(i)
            ask += desk.paid
        masks[name], charges[name] = frozenset(selected), ask
    return masks, charges


def review(tapes, programs, receipts, cap, review_fee, fee):
    warm = prior.reuse(tapes, receipts)
    masks, charges = capabilities(warm, programs, fee)
    acquired = [0] * len(tapes)
    current = [t.envelopes[0] for t in warm]
    paid = []

    def span(left, right):
        lower, upper = scopes.difference(masks[left], masks[right], current)
        static = charges[left] - charges[right]
        return lower + static, upper + static

    def promote():
        chosen = min(programs, key=lambda name: (span(name, "keep")[1], name != "keep", name))
        return chosen, span(chosen, "keep")[1]

    for _ in range(cap // review_fee):
        best, _ = promote()
        if best != "keep":
            break
        options = []
        for name in programs:
            low, high = span(name, best)
            if low >= 0:
                continue
            feasible = [i for i in masks[name] ^ masks[best] if current[i].stop == "budget"]
            ranked = sorted(feasible, key=lambda i: (current[i].lower - current[i].upper, i))
            cumulative = accumulate(current[i].upper - current[i].lower for i in ranked)
            for count, potential in enumerate(cumulative, 1):
                if potential > high:
                    options.append((count, high, name, ranked[0]))
                    break
        if not options:
            break
        i = min(options)[-1]
        acquired[i] += 1
        next_state = warm[i].envelopes[acquired[i]]
        if next_state.acquired != current[i].acquired + 1:
            raise ValueError("Reviewer advanced without buying one shadow bill")
        current[i] = next_state
        paid.append(tapes[i].key)
    winner, upper = promote()
    actual = sum(tapes[i].exact for i in masks[winner]) + charges[winner]
    if actual > upper:
        raise ValueError("Paid acquisition proof excludes the true cost")
    return dict(choice=winner, upper=upper, actual=actual, paid=len(paid) * review_fee, purchased=paid)


def freeze(cfg, client=None):
    tapes, review_fee = prior.teaching_cases()
    fee = cfg["receipt_fee"]
    transcript = files.load(RESPONSES) if RESPONSES.exists() else {}
    old = files.load(study.pilot.FIT)["models"]["late"]["tree"]
    frozen = dict(registration=registration(), groups={}, samples={})
    for seed in cfg["seeds"]:
        blocks = sample(tapes, cfg["examples_per_source"], seed)
        rows, packet, bills = make_packet(tapes, blocks, fee, old)
        cost_to_teach = sum(bills.values()) * review_fee
        frozen["samples"][str(seed)] = {"shadow_fees": cost_to_teach, "groups": len(blocks),
                                        "opposite_actions": sum(p["opposite_actions"] for p in packet),
                                        "positive_next_notice": sum(p["net_receipt_value"]["next_snapshot"] > 0 for p in packet),
                                        "positive_duration_notice": sum(p["net_receipt_value"]["prolonged_outage"] > 0 for p in packet)}
        portfolios = {}
        for mode in ("flat", "paired"):
            response = pay_answer(client, transcript, f"{seed}/{mode}", prompt(packet, mode, old, fee, seed))
            portfolios[mode] = response
        portfolios["tree"] = ({"learned": policy.empirical_fit(rows, 2, tuple(policy.NOTICES), fee),
                               "direct": policy.empirical_fit(rows, 2, (), fee),
                               "zero_harm": policy.empirical_fit(rows, 2, tuple(policy.NOTICES), fee, require_no_harm=True)}, 0)
        for name, (trees, rejected) in portfolios.items():
            menus = {"keep": 0, **trees}
            score = {k: sum(policy.paid_cost(tree, row, fee) for row in rows) for k, tree in menus.items()}
            chosen = min(score, key=lambda k: (score[k], k != "keep", k))
            audited = review(tapes, menus, bills, cfg["review_budget"], review_fee, fee)
            frozen["groups"][f"{seed}/{name}"] = dict(trees=menus, rejected=rejected, teaching_fee=cost_to_teach,
                                                       proxy=chosen, certified=audited)
        controls = {"old": old, "always_regional": 1, "keep": 0}
        for notice in policy.NOTICES:
            actions = [int(sum(r["delta"] for r in rows if policy.signal(r["tape"], notice) == value) < 0) for value in (0, 1)]
            controls[f"mandatory_{notice}"] = {"notice": notice, "zero": actions[0], "one": actions[1]}
        frozen["groups"][f"{seed}/controls"] = dict(trees=controls, rejected=0, teaching_fee=cost_to_teach,
                                                    proxy="old", certified={"choice": "old", "paid": 0})
    frozen["responses"] = files.sha(RESPONSES.read_bytes())
    study.valuation.interventions.scope.recorded(FIT, frozen)
    return frozen


def download(cfg):
    if files.load(FIT)["registration"] != registration():
        raise ValueError("The new archive acquisition requires frozen notice-gate programs")
    with ThreadPoolExecutor(max_workers=2) as pool:
        assets = dict(pool.map(study.philly.acquire, cfg["receiver_workbooks"].items()))
    study.valuation.interventions.scope.recorded(MANIFEST, {"fit": files.sha(FIT.read_bytes()), "assets": assets})
    print(f"Pinned {len(assets)} new workbooks after the notice regression freeze", flush=True)


def run_policy(tree, tapes, fee, *, invert=False, force=False):
    total = Counter()
    traces = {}
    for row in tapes:
        tape = row.key.split("/", 1)[0]
        desk = policy.Desk(tape, fee, invert)
        a = policy.decision(tree, row.public, desk, force=force)
        gross = -a * row.exact
        expense = desk.paid - gross
        total.update(cases=1, gross_savings=gross, receipt_spend=desk.paid, savings=-expense,
                     operational_harm=int(gross < 0), net_harm=int(expense > 0), action=a,
                     query_count=int(desk.noticed is not None))
        traces[row.key] = {"action": a, "notice": desk.noticed, "simulated_fee": desk.paid, "net_cost": expense}
        if desk.noticed is not None:
            total[desk.noticed] += 1
    return dict(total), traces


def evaluate(cfg, frozen, submitted=None):
    manifest = files.load(MANIFEST)
    if manifest["fit"] != files.sha(FIT.read_bytes()) or set(manifest["assets"]) != set(cfg["receiver_workbooks"]):
        raise ValueError("Frozen candidates and downloaded workbooks do not match")
    fees = cfg["receipt_fee"]
    metrics, paths, worlds = {}, {}, {}
    for regime, tariff in cfg["receivers"].items():
        cases = tuple(prior.holdout(cfg, manifest, tariff))
        worlds[regime] = {c.key: {"live": c.public, "delta": c.exact} for c in cases}
        if submitted is not None:
            metrics[regime] = {r: run_policy(submitted, cases, fees, invert=r == "inverted", force=r == "mandatory")[0]
                               for r in ("authentic", "inverted", "mandatory")}
            continue
        buckets, trace = {}, {}
        for label, arm in frozen["groups"].items():
            results = {}
            for name, tree in arm["trees"].items():
                results[name], trace[f"{label}/{name}"] = run_policy(tree, cases, fees)
            selected = {}
            for selector, chosen in (('proxy', arm["proxy"]), ('certified', arm["certified"]["choice"])):
                extra = arm["certified"]["paid"] if selector == "certified" else 0
                teaching = arm["teaching_fee"] if not label.endswith("/controls") else 0
                stats, logged = run_policy(arm["trees"][chosen], cases, fees)
                inverted, flipped = run_policy(arm["trees"][chosen], cases, fees, invert=True)
                forced, _ = run_policy(arm["trees"][chosen], cases, fees, force=True)
                changes = sum(logged[r]["action"] != flipped[r]["action"] for r in logged)
                selected[selector] = {**stats, "chosen": chosen, "teaching_plus_review_spend": teaching + extra,
                                      "net_if_one_deployment_pays": stats["savings"] / len(policy.TAPES) - teaching - extra,
                                      "flipping_notice_changes_action": changes, "inverted_savings": inverted["savings"],
                                      "mandatory_savings": forced["savings"]}
            buckets[label] = dict(candidates=results, selected=selected)
        metrics[regime], paths[regime] = buckets, trace
    billed = {k: cost(v["response"]["usage"]["prompt_tokens"], v["response"]["usage"]["completion_tokens"], FLASH)
              for k, v in files.load(RESPONSES).items()}
    return dict(metrics=metrics, api_rmb=billed, cases=worlds, trajectories=paths)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    for mode in ("live", "fit", "download", "record"):
        modes.add_argument(f"--{mode}", action="store_true")
    modes.add_argument("--score")
    args = parser.parse_args()
    cfg = files.load(PROTOCOL)
    if args.download:
        download(cfg)
    elif args.live or args.fit:
        freeze(cfg, Campus(FLASH, flash_output_cap=640) if args.live else None)
        print("Notice-selection candidates and gate reviews frozen", flush=True)
    elif args.score:
        result = evaluate(cfg, files.load(FIT), policy.parse(files.load(prior.ROOT / args.score)))
        print(json.dumps(result["metrics"], sort_keys=True, indent=2), flush=True)
    else:
        result = evaluate(cfg, freeze(cfg))
        files.save(OUT, result)
        files.save(SUMMARY, {k: result[k] for k in ("metrics", "api_rmb")})
        paths = (OUT, SUMMARY, FIT, RESPONSES, MANIFEST, *(prior.ROOT / p for p in registration()),
                 *(study.philly.archive.RAW / row["file"] for row in files.load(MANIFEST)["assets"].values()))
        seals = {str(p.relative_to(prior.ROOT)): files.sha(p.read_bytes()) for p in paths}
        if args.record:
            study.valuation.interventions.scope.recorded(SEAL, seals)
        elif seals != files.load(SEAL):
            raise ValueError("Notice-gate evolution did not reproduce")
        print(f"Verified model and deterministic notice gates on {len(result['metrics'])} tool contracts", flush=True)
