"""Estimate the economics and scope of a decoder learned from scoped receipt audits."""

import argparse
from collections import Counter
from dataclasses import replace
import json

from campus_api import Campus, FLASH, cost
import vintage_queue_codec_learning as codec
import vintage_queue_receipt_reconstruction as recon
import vintage_queue_receipt_reconstruction_experiment as prior

ROOT, files, record = prior.ROOT, prior.files, prior.record
NAME = "vintage_queue_codec_learning"
PROTOCOL = prior.PROTOCOL.with_name(f"{NAME}_protocol.json")
DEVELOPMENT = prior.SUMMARY.with_name(f"{NAME}_development.json")
REQUESTS = prior.REQUESTS.with_name(f"{NAME}_requests.json")
RESPONSES = prior.RESPONSES.with_name(f"{NAME}_responses.json")
SUMMARY = prior.SUMMARY.with_name(f"{NAME}_summary.json")
TRACE = prior.TRACE.with_name(f"{NAME}_traces.json.gz")
SEAL = prior.SEAL.with_name(f"{NAME}_sha256.json")
VARIANTS = ("incumbent", "full", "stamps", "frozen", "batch", "whole", "fieldwise", "points", "local_points", "monitor", "oracle")


def registration():
    paths = (PROTOCOL, prior.SEAL, prior.prior.SEAL, DEVELOPMENT, REQUESTS, RESPONSES,
             ROOT / f"{NAME}.py", ROOT / f"{NAME}_experiment.py")
    return {str(x.relative_to(ROOT)): files.sha(x.read_bytes()) for x in paths}


def audit_at(batch, snapshot, edition, site):
    return codec.Audit(edition, site, batch.worlds[site.job][site.field], snapshot.worlds[site.job][site.field])


def development(cfg):
    earlier = prior.prior
    old = files.load(earlier.MANIFEST)
    samples = {regime: {} for regime in (codec.LEGACY, 6)}
    for name, _, receiver, _, slates, _, _ in earlier.methods.prior.prior.panel_data(cfg, old):
        if name == "edgar":
            continue
        for batch, slots in zip(receiver.batches, slates, strict=True):
            for regime, collected in samples.items():
                if len(collected) == 4:
                    continue
                normalized = codec.prepare_snapshot(batch, slots, regime)
                for site, bits, _ in codec.offers(slots, codec.PROGRAMS):
                    event = audit_at(batch, normalized, ("development",), site)
                    if event.wire != codec.MATCH:
                        collected.setdefault(bits, dict(archive=batch.authority, code=bits,
                                             risk=bool(bits & 2), cached=bool(bits & 4),
                                             input=event.wire, output=event.canonical))
        if all(len(rows) == 4 for rows in samples.values()):
            break
    return {str(regime): list(rows.values()) for regime, rows in samples.items()}


def prompt(rows):
    return ("A deterministic receipt decoder maps wire codes 0,1,2 to the canonical codes. "
            "0 is unchanged. Codes 1 and 2 swap exactly when the XOR of a subset of Boolean "
            "features is true. Features constant, risk, cached are the only choices. "
            "constant is always true. Infer the subset from the observed tool traces. "
            "Return only JSON of the form {\"xor\":[\"risk\"]} or {\"xor\":[]} as appropriate. "
            "The supplied examples are " + json.dumps(rows, separators=(",", ":")))


def prepare(cfg):
    samples = development(cfg)
    prompts = {}
    for regime, rows in samples.items():
        actual = int(regime)
        registry = codec.Registry()
        for row in rows:
            site = codec.Site(0, 0)
            registry.observe(codec.Audit(("development",), site, row["input"], row["output"]),
                             ("development",), site, row["code"])
        if registry.candidates != (actual,):
            raise ValueError("Development traces do not uniquely identify the sampled decoder")
        prompts[regime] = prompt([{k: v for k, v in row.items() if k in ("risk", "cached", "input", "output")}
                                  for row in rows])
    record(DEVELOPMENT, samples)
    record(REQUESTS, prompts)
    print(f"Prepared {len(prompts)} executable decoder questions", flush=True)


def live():
    prompts = files.load(REQUESTS)
    responses = files.load(RESPONSES) if RESPONSES.exists() else {}
    client = Campus(FLASH)
    for key, query in prompts.items():
        if key not in responses:
            answer = client.complete(query, "queue-codec-induction", limit=512)
            responses[key] = dict(prompt=query, response=answer)
            files.save(RESPONSES, responses)
            print(f"Archived decoder proposal {len(responses)}/{len(prompts)}", flush=True)


def model_result():
    learned, expenditure = {}, 0.0
    prompts = files.load(REQUESTS)
    archived = files.load(RESPONSES)
    if set(prompts) != set(archived):
        raise ValueError("A registered decoder query has no reply")
    for label, case in archived.items():
        if prompts[label] != case["prompt"]:
            raise ValueError("Decoder reply is bound to a different query")
        reply = case["response"]
        try:
            record0 = json.loads(reply["text"])
            candidate = codec.published_program(record0["xor"]) if set(record0) == {"xor"} else None
        except (ValueError, TypeError, KeyError):
            candidate = None
        learned[label] = dict(candidate=candidate, exact=candidate == int(label))
        expenditure += cost(reply["usage"]["prompt_tokens"], reply["usage"]["completion_tokens"], FLASH)
    return dict(predictions=learned, estimated_rmb=expenditure)


def select_site(pair, slots, programs, previous, challenge, cycle):
    options = list(codec.offers(slots, programs, previous if not challenge else (), challenge))
    if not options:
        return None
    if challenge:
        return options[cycle % len(options)]
    def value(option):
        site, context, split = option
        law = pair.compiled.engine.events
        s = pair.slots[site.job]
        p = pair.compiled.engine.stationary
        stale = sum(weight * (1 - event["match"][s.task.risk[site.field]])
                    for event, weight in zip(law, (1 - p, p), strict=True))
        return stale * split
    return max(options, key=value)


def audits(registry, pair, batch, actual, scope, method, cfg, times, checked):
    raw = registry.candidates
    pointwise = method in ("points", "local_points")
    if pointwise:
        selected = select_site(pair, pair.slots, codec.PROGRAMS, registry.audits, False, checked)
        if selected is None:
            return None, 0, checked
        site, context, _ = selected
        result = audit_at(batch, actual, scope, site)
        registry.observe(result, scope, site, context)
        return dict(job=site.job, field=site.field, context=context, wire=result.wire,
                    canonical=result.canonical, alarm=False, challenge=False), cfg["dual_read_price"], checked
    eligible = method in ("batch", "whole", "fieldwise", "monitor") and raw
    challenge = bool(method == "monitor" and raw and len(raw) == 1 and times % cfg["monitor_every"] == 0)
    if not eligible or (not challenge and len(raw) == 1):
        return None, 0, checked
    selected = select_site(pair, pair.slots, raw, registry.audits, challenge, checked)
    if selected is None:
        return None, 0, checked
    site, context, _ = selected
    result = audit_at(batch, actual, scope, site)
    conflict = all(codec.convert(p, context, result.wire) != result.canonical for p in raw)
    if conflict and challenge:
        registry.candidates = codec.PROGRAMS
        registry.audits.clear()
    registry.observe(result, scope, site, context)
    if challenge:
        checked += 1
    return dict(job=site.job, field=site.field, context=context, wire=result.wire,
                canonical=result.canonical, alarm=conflict, challenge=challenge), cfg["dual_read_price"], checked


def run_costs(pair, shadow, fees):
    ends = []
    for arm in (0, 1):
        cursors, support = pair.initial()
        total = 0.
        while cursors[arm].mask:
            action = pair.action(arm, cursors[arm])
            options = pair.outcomes(action, support)
            value = pair.observe(action, shadow)
            cursors, support = pair.advance(cursors, support, arm, value, options)
            total += value.bill[0]
        exposure = recon.joint.delay_for(cursors[arm].order, pair.cohorts)
        ends.append([total + f.fee(exposure) for f in fees])
    return [a - b for a, b in zip(*ends, strict=True)]


def run_trial(planner, compiler, state, accurate, primitive, truth, scope, cfg, method, seed):
    ledger = dict(paid=state.paid)

    def bought_exact(job, query):
        ledger["paid"] += cfg["receipt_ticks"][query.tool] / cfg["clock"]
        return primitive(job, query)

    def buy(order):
        ledger["paid"] += cfg["binding_price"]
        return truth.fee(order.delay)

    def execute_shadow(job, policy, cap):
        ledger["paid"] += cfg["shadow_ticks"] / cfg["clock"]
        return accurate(job, policy, cap)

    try:
        row = recon.execute(planner, compiler, state, execute_shadow, buy, bought_exact, scope,
                            cfg["budget"], cfg["shadow_ticks"], cfg["clock"], method, seed)
    except ValueError as err:
        if str(err) not in ("Shadow settlement fell outside the authenticated world set",
                            "New observations contradicted the maintained cost envelope"):
            raise
        return dict(accept=False, paid=ledger["paid"], steps=[], bound=None, aborted=True)
    if abs(row["paid"] - ledger["paid"]) > 1e-9:
        raise ValueError("Decoder rollout charges disagree with tool receipts")
    return dict(row, aborted=False)


def grade(pair, shadow, row, gain, exposed):
    mismatch = 0
    for step in row["steps"]:
        if step["kind"] not in ("reconstructed", "deduced", "full"):
            continue
        key = step["job"], step["policy"]
        if key not in exposed:
            exposed[key] = pair.observe(key, shadow)
        actual = exposed[key]
        mismatch += (step["settled"], step["export"], step["likelihood"]) != (actual.bill, actual.receipts, actual.likelihood)
    if row["bound"] is not None:
        lo, hi = row["bound"]
        wrong_bound = not lo - 1e-9 <= gain <= hi + 1e-9
    else:
        wrong_bound = False
    gross = gain if row["accept"] else 0.
    return dict(gross=gross, paid=row["paid"], net=gross - row["paid"], bad_interval=wrong_bound,
                wrong_signature=mismatch, unsupported_approval=bool(row["accept"] and (wrong_bound or mismatch)),
                wrong_decision=row["accept"] and gain < 0.)


def panel_replay(panel, cfg):
    name, layout, receiver, market, slates, groups, _ = panel
    tariffs = prior.prior.methods.tariffs_for(cfg)
    fees = tuple(tariffs.values())
    releases = tuple(dict.fromkeys(case.day for case in market))
    post_upgrade = set(releases[len(releases) // 2:])
    board, traces = {}, {}
    for mode in cfg["regimes"]:
        states = {variant: codec.Registry((codec.LEGACY,)) for variant in VARIANTS}
        counts = Counter()
        challenges = Counter()
        for i, row in enumerate(market):
            after_upgrade = row.day in post_upgrade and mode != "stable"
            announced = after_upgrade and mode in ("announced", "outside")
            regime = ("conjunction" if mode == "outside" else 6) if after_upgrade else 0
            edition = (name, layout, "v2" if announced else "v1")
            offered, _ = prior.prior.methods.prior.forecast(row, fees)
            if not offered:
                continue
            batch = receiver.batches[i]
            actual = codec.prepare_snapshot(batch, slates[i], regime)
            native = prior.prior.methods.prior.make_reader(actual)
            pair = prior.prior.new_pair(receiver, slates[i], groups)
            planner = recon.joint.Planner(pair, cfg["shadow_ticks"] / cfg["clock"], cfg["binding_price"],
                                         cfg["budget"], "menu", 1, cfg["seed"] + i)
            exposed, compiled = {}, {}
            try:
                costs = run_costs(pair, native, fees)
                for variant, registry in states.items():
                    if variant == "local_points":
                        registry = codec.Registry()
                        registry.edition = edition
                    elif variant == "batch":
                        registry = codec.Registry(codec.PROGRAMS if announced else (0,))
                        registry.edition = edition
                    elif registry.edition is None:
                        registry.edition = edition
                        if announced:
                            registry.candidates = codec.PROGRAMS
                    else:
                        registry.open(edition)
                    counts[variant] += 1
                    if variant == "stamps":
                        registry.candidates = ()
                    elif variant == "frozen":
                        registry.candidates = (codec.LEGACY,)
                    elif variant == "oracle":
                        registry.candidates = (regime,)
                    proof, fee, challenges[variant] = audits(registry, pair, batch, actual, edition, variant, cfg,
                                                              counts[variant], challenges[variant])
                    codes = registry.candidates
                    points = registry.audits if variant in ("points", "local_points") else None
                    context_signs = codec.authorization(pair.slots, codes, points, variant == "whole")
                    key_compiler = tuple(context_signs)
                    if key_compiler not in compiled:
                        compiled[key_compiler] = codec.DecodedCompiler(pair, cfg["receipt_ticks"], context_signs)
                    compiler = compiled[key_compiler]
                    scope = (*edition, row.day, row.authority)
                    reader = codec.bound_receipt(batch, pair.slots, context_signs, scope)
                    for (name_fee, actual_fee), gain in zip(tariffs.items(), costs, strict=True):
                        # The calibration purchase is made for each matched economic condition.
                        state = replace(planner.new(fees), paid=fee)
                        outcome = dict(accept=False, paid=0., steps=[], bound=None, aborted=False)
                        if variant != "incumbent":
                            outcome = run_trial(planner, compiler, state, native, reader, actual_fee, scope, cfg,
                                                "full" if variant == "full" else "reconstruct", cfg["seed"] + i)
                        scored = grade(pair, native, outcome, gain, exposed)
                        k = f"{name}/{layout}/{mode}/{name_fee}"
                        aggregate = board.setdefault(k, {}).setdefault(variant, Counter())
                        aggregate.update(rows=1, audits=int(proof is not None), alarms=int(proof is not None and proof["alarm"]),
                                         audits_paid=fee, accepted=int(outcome["accept"]), aborted=int(outcome["aborted"]),
                                         available_fields=codec.singleton_slot_count(pair.slots, context_signs),
                                         reconstructed=sum(s["kind"] == "reconstructed" for s in outcome["steps"]), **scored)
                        traces.setdefault(k, {}).setdefault(variant, []).append(dict(
                            authority=row.authority, day=row.day, upgraded=after_upgrade, candidates=codes,
                            audit=proof, steps=outcome["steps"], gain=gain, **scored))
            finally:
                for compiler in compiled.values():
                    compiler.close()
                pair.close()
    return ({k: {p: dict(v) for p, v in x.items()} for k, x in board.items()}, traces)


def run():
    cfg = files.load(PROTOCOL)
    assets = files.load(prior.MANIFEST)
    stats, details = {}, {}
    for panel in prior.prior.methods.prior.prior.panel_data(cfg, assets):
        result, traces = panel_replay(panel, cfg)
        stats.update(result)
        details.update(traces)
        print(f"replay {panel[0]}/{panel[1]}", flush=True)
    return dict(profiles=stats, model=model_result()), details


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    flags = parser.add_mutually_exclusive_group()
    for option in ("prepare", "live", "record"):
        flags.add_argument(f"--{option}", action="store_true")
    args = parser.parse_args()
    cfg = files.load(PROTOCOL)
    if args.prepare:
        prepare(cfg)
    elif args.live:
        live()
    else:
        summary, traces = run()
        record(SUMMARY, json.loads(json.dumps(summary)))
        record(TRACE, json.loads(json.dumps(traces)))
        hashes = registration()
        hashes.update({str(p.relative_to(ROOT)): files.sha(p.read_bytes()) for p in (SUMMARY, TRACE)})
        if args.record:
            record(SEAL, hashes)
        elif hashes != files.load(SEAL):
            raise ValueError("Codec learning did not reproduce on the held archives")
        print(f"Verified {sum(r['fieldwise']['rows'] for r in summary['profiles'].values())} offered codec conditions")
