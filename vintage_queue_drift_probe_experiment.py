"""Compare active codec checks with batch-scoped proofs on silent version changes."""

import argparse
from collections import Counter
from dataclasses import replace
import json

from campus_api import Campus, FLASH, cost
import vintage_queue_codec_learning as codec
import vintage_queue_codec_learning_experiment as old
import vintage_queue_drift_probe as probe
import vintage_queue_on_use_guard as guard
import vintage_queue_receipt_reconstruction as recon

ROOT, files, record = old.ROOT, old.files, old.record
NAME = "vintage_queue_drift_probe"
PROTOCOL = old.PROTOCOL.with_name(f"{NAME}_protocol.json")
REQUESTS = old.REQUESTS.with_name(f"{NAME}_requests.json")
RESPONSES = old.RESPONSES.with_name(f"{NAME}_responses.json")
SUMMARY = old.SUMMARY.with_name(f"{NAME}_summary.json")
TRACE = old.TRACE.with_name(f"{NAME}_traces.json.gz")
SEAL = old.SEAL.with_name(f"{NAME}_sha256.json")
VARIANTS = ("full", "stamps", "frozen", "round4", "frequency4", "impact4", "impact2",
            "guard", "guard_no_reuse", "guard_cheap", "guard_expensive", "oracle")
POLL = {"round4": 4, "frequency4": 4, "impact4": 4, "impact2": 2, "model": 4}
REGIMES = {"stable": 0, "silent_xor": 6, "silent_risk": 2, "silent_outside": "conjunction"}


def paths():
    return (PROTOCOL, old.SEAL, REQUESTS, RESPONSES, ROOT / f"{NAME}.py",
            ROOT / f"{NAME}_experiment.py", ROOT / "vintage_queue_on_use_guard.py")


def frozen_hashes():
    return {str(path.relative_to(ROOT)): files.sha(path.read_bytes()) for path in (*paths(), SUMMARY, TRACE)}


def make_prompt(options):
    return ("Select which field to audit before the next shadow step. The priority is the product "
            "of stale probability and signature dependence. Return just a JSON object with "
            "integer key invoice, the selected index. Options: "
            + json.dumps(options, separators=(",", ":")))


def model_pick(options, ask):
    rows = [dict(i=i, context=context, stale=round(stale, 6), dependence=round(impact, 6))
            for i, (_, context, stale, impact) in enumerate(options)]
    value, key = ask(make_prompt(rows))
    return (value if value is not None and 0 <= value < len(options) else None), key


def select(pair, registry, cfg, strategy, ticks, turn, past, ask=None):
    if strategy not in POLL or not registry.candidates:
        return None, None, past
    determined = len(registry.candidates) == 1
    if determined:
        if turn % POLL[strategy]:
            return None, None, past
        if strategy == "round4":
            result = old.select_site(pair, pair.slots, registry.candidates, (), True, past)
            return (result[0:2] if result else None), None, past + bool(result)
        _, support = pair.initial()
        influence = {} if strategy == "frequency4" else probe.relevant_contexts(pair, cfg["receipt_ticks"], ticks, support)
        options = probe.ranked_sites(pair, influence)
        key = None
        if strategy == "model" and ask is not None and len(options) > 1 and any(x[3] for x in options):
            index, key = model_pick(options, ask)
        else:
            index = None
        if index is None:
            index = max(range(len(options)), key=lambda i: (options[i][2] * options[i][3], options[i][2]))
        return options[index][0:2], key, past + 1
    proposal = old.select_site(pair, pair.slots, registry.candidates, registry.audits, False, past)
    return (proposal[0:2] if proposal else None), None, past


def update(registry, batch, actual, scope, options):
    if options is None:
        return None
    site, context = options
    evidence = old.audit_at(batch, actual, scope, site)
    known = registry.candidates
    contradicted = all(codec.convert(p, context, evidence.wire) != evidence.canonical for p in known)
    if contradicted and len(known) == 1:
        registry.candidates = codec.PROGRAMS
        registry.audits.clear()
    registry.observe(evidence, scope, site, context)
    return dict(job=site.job, field=site.field, context=context, wire=evidence.wire, canonical=evidence.canonical,
                alarm=contradicted)


def raw_reader(batch, scope):
    def read(job, query):
        return recon.Reply(scope, job, query, recon.observation(batch.worlds[job][query.field], query.tool))
    return read


def summarize(row, key, variant, target, guard_proofs):
    board = target.setdefault(key, {}).setdefault(variant, Counter())
    board.update(rows=1, net=row["net"], gross=row["gross"], paid=row["paid"], audit_calls=bool(row["audit"]),
                 authenticated_reads=guard_proofs, unsupported_approval=row["unsupported_approval"],
                 wrong_decision=row["wrong_decision"], wrong_signature=row["wrong_signature"],
                 bad_interval=row["bad_interval"], launched=int(bool(row["steps"])),
                 certified=int(row["accept"]), reconstructed=sum(s["kind"] == "reconstructed" for s in row["steps"]))


def panel_run(panel, cfg, mode, ask=None):
    name, layout, receiver, market, slots, groups, _ = panel
    tariffs = old.prior.prior.methods.tariffs_for(cfg)
    fees = tuple(tariffs.values())
    releases = tuple(dict.fromkeys(case.day for case in market))
    later = set(releases[len(releases) // 2:])
    traces, scores = {}, {}
    asked = False
    model_panel = (name, layout) == ("historical", "late")
    for label in cfg["conditions"]:
        changed = REGIMES[label]
        if mode == "prepare" and (not model_panel or label != "silent_xor"):
            continue
        settings = VARIANTS + (("model",) if model_panel and label == "silent_xor" else ())
        if mode == "prepare":
            settings = ("model",)
        regs = {name: codec.Registry((codec.LEGACY,)) for name in settings}
        counts, past = Counter(), Counter()
        for index, case in enumerate(market):
            favorable, _ = old.prior.prior.methods.prior.forecast(case, fees)
            if not favorable or (mode == "prepare" and asked):
                continue
            shifted = changed != 0 and case.day in later
            hidden = changed if shifted else 0
            input0 = receiver.batches[index]
            canonical = codec.prepare_snapshot(input0, slots[index], hidden)
            native = old.prior.prior.methods.prior.make_reader(canonical)
            scope = (name, layout, case.day, case.authority)
            pair = old.prior.prior.new_pair(receiver, slots[index], groups)
            p = recon.joint.Planner(pair, cfg["shadow_ticks"] / cfg["clock"], cfg["binding_price"],
                                    cfg["budget"], "menu", 1, cfg["seed"] + index)
            accurate_prices = old.run_costs(pair, native, fees) if mode == "replay" else ()
            compiled, guarded, local_cache = {}, {}, {}
            try:
                for variant, registry in regs.items():
                    counts[variant] += 1
                    selection, request, past[variant] = select(pair, registry, cfg, variant, cfg["shadow_ticks"],
                                                               counts[variant], past[variant], None if asked else ask)
                    if request is not None:
                        asked = True
                    paid_audit = update(registry, input0, canonical, scope, selection)
                    audit_fee = cfg["dual_read_price"] if paid_audit else 0.
                    if mode == "prepare":
                        continue
                    hypothesis = registry.candidates
                    if variant == "stamps":
                        hypothesis = ()
                    if variant == "oracle":
                        hypothesis = (hidden,)
                    signs = codec.authorization(pair.slots, hypothesis)
                    capability = tuple(sorted(signs))
                    if capability not in compiled:
                        compiled[capability] = codec.DecodedCompiler(pair, cfg["receipt_ticks"], signs)
                    for (fee_name, tariff), gain in zip(tariffs.items(), accurate_prices, strict=True):
                        state = replace(p.new(fees), paid=audit_fee)
                        if variant.startswith("guard"):
                            premium = cfg["verification_ticks"]
                            if variant == "guard_cheap":
                                premium //= 2
                            elif variant == "guard_expensive":
                                premium *= 2
                            reuse = variant != "guard_no_reuse"
                            if variant not in guarded:
                                guarded[variant] = guard.GuardCompiler(pair, cfg["receipt_ticks"], premium, reuse)
                            outcome = guard.execute(p, guarded[variant], state, native, lambda order: tariff.fee(order.delay),
                                                    raw_reader(input0, scope),
                                                    lambda job, field: old.audit_at(input0, canonical, scope,
                                                                                   codec.Site(job, field)),
                                                    scope, cfg["budget"], cfg["shadow_ticks"], cfg["clock"])
                        else:
                            read = codec.bound_receipt(input0, pair.slots, signs, scope)
                            outcome = old.run_trial(p, compiled[capability], state, native, read, tariff, scope, cfg,
                                                    "full" if variant == "full" else "reconstruct", cfg["seed"] + index)
                        grade = old.grade(pair, native, outcome, gain, local_cache)
                        if variant.startswith("guard") and (grade["wrong_signature"] or grade["bad_interval"]):
                            raise ValueError("Scoped on-use verification failed its replay oracle")
                        row = dict(grade, authority=case.authority, day=case.day, shifted=shifted, episode_gain=gain,
                                   audit=paid_audit, steps=outcome["steps"], request=request, accept=outcome["accept"])
                        key = f"{name}/{layout}/{label}/{fee_name}"
                        traces.setdefault(key, {}).setdefault(variant, []).append(row)
                        proofs = sum(s["kind"] == "verify" for s in row["steps"])
                        summarize(row, key, variant, scores, proofs)
            finally:
                for unit in (*compiled.values(), *guarded.values()):
                    unit.close()
                pair.close()
    stats = {k: {p: dict(values) for p, values in rows.items()} for k, rows in scores.items()}
    return stats, traces


def collect(cfg, mode):
    path = old.prior.MANIFEST
    assets = files.load(path)
    pending, traces, totals = {}, {}, {}
    replies = files.load(RESPONSES) if mode == "replay" else {}

    def ask(question):
        return old.prior.prior.methods.prior.prior.previous.request(question, mode, pending, replies)

    for panel in old.prior.prior.methods.prior.prior.panel_data(cfg, assets):
        report, log = panel_run(panel, cfg, mode, ask)
        traces.update(log)
        totals.update(report)
        print(f"{mode} {panel[0]}/{panel[1]}", flush=True)
    answer, _ = ask(make_prompt([dict(i=0, context=1, stale=.91, dependence=.15),
                                 dict(i=1, context=3, stale=.68, dependence=.66)]))
    if mode == "prepare":
        record(REQUESTS, pending)
        print(f"Prepared {len(pending)} drift probe menus", flush=True)
        return None, None
    if pending != files.load(REQUESTS):
        raise ValueError("Registered drift probe requests did not reproduce")
    api = {key: cost(item["response"]["usage"]["prompt_tokens"], item["response"]["usage"]["completion_tokens"], FLASH)
           for key, item in replies.items()}
    return dict(profiles=totals, calibration_answer=answer, api_rmb=api), traces


def live():
    requests = files.load(REQUESTS)
    answers = files.load(RESPONSES) if RESPONSES.exists() else {}
    client = Campus(FLASH)
    for key, question in requests.items():
        if key not in answers:
            answer = client.complete(question, "vintage-queue-drift-probe", limit=512)
            answers[key] = dict(prompt=question, response=answer)
            files.save(RESPONSES, answers)
            print(f"Archived model probe replies {len(answers)}/{len(requests)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group()
    for verb in ("prepare", "live", "record"):
        options.add_argument(f"--{verb}", action="store_true")
    args = parser.parse_args()
    cfg = files.load(PROTOCOL)
    if args.prepare:
        collect(cfg, "prepare")
    elif args.live:
        live()
    else:
        if not args.record and frozen_hashes() != files.load(SEAL):
            raise ValueError("Silent drift evidence differs from its manifest")
        result, traces = collect(cfg, "replay")
        result, traces = json.loads(json.dumps((result, traces)))
        if args.record:
            record(SUMMARY, result)
            record(TRACE, traces)
            record(SEAL, frozen_hashes())
        elif result != files.load(SUMMARY) or traces != files.load(TRACE):
            raise ValueError("Silent drift replay did not reproduce")
        print(f"Verified {sum(x['guard']['rows'] for x in result['profiles'].values())} matched drift conditions")
