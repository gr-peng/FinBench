"""Compare paying for a status probe with learning from ordinary settlements."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from itertools import product
import json
from random import Random

from campus_api import Campus, FLASH, cost
import vintage_endogenous_feedback as sim
import vintage_receipt_audit_value_experiment as previous

ROOT, files, record, archive = previous.ROOT, previous.files, previous.record, previous.archive
NAME = "vintage_endogenous_feedback"
PROTOCOL = previous.PROTOCOL.with_name(f"{NAME}_protocol.json")
FIT = previous.FIT.with_name(f"{NAME}_fit.json")
RESPONSES = previous.RESPONSES.with_name(f"{NAME}_responses.json")
MANIFEST = previous.MANIFEST.with_name(f"{NAME}_sources.json")
SUMMARY = previous.SUMMARY.with_name(f"{NAME}_summary.json")
TRACE = previous.TRACE.with_name(f"{NAME}_traces.json.gz")
SEAL = previous.SEAL.with_name(f"{NAME}_sha256.json")
PARENT = previous.previous.parent


def registration():
    paths = (PROTOCOL, previous.SEAL, ROOT / f"{NAME}.py", ROOT / f"{NAME}_experiment.py")
    return {str(p.relative_to(ROOT)): files.sha(p.read_bytes()) for p in paths}


def parse(program, cfg):
    if (not isinstance(program, dict) or set(program) != {"horizon", "margin"}
            or type(program["horizon"]) is not int or program["horizon"] not in cfg["horizons"]
            or type(program["margin"]) not in (int, float) or program["margin"] not in cfg["margins"]):
        raise ValueError("Expected a registered horizon and minimum margin")
    return sim.Rule("joint", program["horizon"], program["margin"])


def controls(cfg):
    reference = parse(cfg["reference"], cfg)
    return {
        "ordinary_myopic": replace(reference, mode="passive"),
        "ordinary_planned": replace(reference, mode="no_audit"),
        "periodic_stamp": replace(reference, mode="periodic"),
        "silent_forecast": replace(reference, mode="silent"),
        "full_forecast": reference,
    }


def controller(cfg, base, *, fine=False):
    return sim.Planner(base["fees"], base["common_events"], tuple(cfg["palette"]), cfg["stationary_stress"],
                       cfg["mode_retention"], cfg["grid_check"] if fine else cfg["grid"])


def rollout(engine, cfg, blocks, rule, channel):
    return engine.stream(blocks, rule, visibility=cfg["visibility"][channel],
                         spend_per_release=cfg["supplemental_cap_per_release"], memory=cfg["past_templates"])


def summarize(rows):
    totals = Counter()
    for block in rows:
        for row in block:
            result = row["result"]
            totals.update({k: result[k] for k in ("verified", "fees", "objective", "audits", "audit_fees", "lookups")})
            totals["jobs"] += 1
            totals["exported"] += row["exported"]
            totals["offers_over_price"] += any(x["net"] > 1e-9 for x in row["offers"])
    return dict(totals)


def synthetic(cfg, base, profile, channel):
    rng, exports = Random(89347), Random(cfg["visibility_seed"])
    stress = rng.random() < cfg["stationary_stress"]
    for section in range(12):
        block = []
        for j in range(8):
            if profile == "persistent":
                if rng.random() > cfg["mode_retention"]:
                    stress = rng.random() < cfg["stationary_stress"]
            else:
                stress = 3 <= section <= 7 and j not in (0, 7)
            event = base["common_events"][int(stress)]
            width = 2 if j % 2 == 0 else 4
            cached = tuple(rng.random() < 0.57 for _ in range(width))
            risk = tuple(i % 2 for i in range(width))
            law = sim.evidence.likelihoods(cached, risk, event)
            world = tuple(rng.choices(sim.evidence.REPORTS, row, k=1)[0] for row in law)
            k = PARENT.threshold(("any", "majority", "all")[(j + section) % 3], width)
            cap = base["budgets"][str(width)][(j // 2 + section) % 2]
            task = sim.base.Task(cached, risk, k, cap)
            flag, age = rng.random() < 0.57, j % 2
            likelihood, = sim.evidence.likelihoods((flag,), (age,), event)
            probe = rng.choices(sim.evidence.REPORTS, likelihood, k=1)[0]
            block.append(sim.Case(task, world, exports.random() < cfg["visibility"][channel], flag, age, probe))
        yield tuple(block)


def develop(cfg, base):
    engine = controller(cfg, base)
    grid = {f"h{h}/m{m}": sim.Rule("joint", h, m) for h, m in product(cfg["horizons"], cfg["margins"])}
    matched = {f"no_audit/{h}": sim.Rule("no_audit", h) for h in cfg["horizons"]}
    matrix = {}
    for profile, channel in product(("persistent", "switchback"), cfg["visibility"]):
        blocks = tuple(synthetic(cfg, base, profile, channel))
        rows = matrix[f"{profile}/{channel}"] = {}
        for name, rule in (controls(cfg) | grid | matched).items():
            score = summarize(rollout(engine, cfg, blocks, rule, channel))
            rows[name] = [score[k] for k in ("objective", "audit_fees", "verified")]
    return matrix


def ask(cfg, client, replies, label, prompt):
    if label not in replies:
        if client is None:
            raise ValueError(f"Missing archived endogenous-feedback response {label}")
        reply = client.complete(prompt, f"vintage-endogenous-feedback/{label}", limit=160)
        replies[label] = dict(prompt=prompt, response=reply)
        files.save(RESPONSES, replies)
        print(f"Archived endogenous-feedback response {label}", flush=True)
    if replies[label]["prompt"] != prompt:
        raise ValueError("The archived response belongs to a different endogenous-feedback protocol")
    raw = (replies[label]["response"]["text"] or "").strip()
    if raw.startswith("\x60\x60\x60json\n") and raw.endswith("\x60\x60\x60"):
        raw = raw[8:-3].strip()
    try:
        row = json.loads(raw)
        parse(row, cfg)
        return row
    except (TypeError, ValueError):
        return None


def freeze(cfg, client=None):
    replies = files.load(RESPONSES) if RESPONSES.exists() else {}
    prompt = (
        "Configure a recurrent procurement harness. Each settlement buys valid evidence and pays a cost of "
        "18 for failure to certify. It uses a finite-horizon Bayes planner to predict what receipt logs future "
        "settlements will naturally return and choose the ordinary purchase policy accordingly. After a "
        "settlement is final, the harness may pay 1 for a stamp or 4 for a quote on a separate calibration "
        "receipt. Buy only when this lowers estimated subsequent settlement costs by more than the fee plus "
        "a margin. One environment reports every ordinary receipt log. Another exports each log with "
        "probability 0.125. Ordinary decisions are always certified locally. Regime changes are unannounced. "
        "Output only JSON with horizon (4,8,12) and margin (0,0.25,0.5,1)."
    )
    initial = ask(cfg, client, replies, "initial", prompt)
    development = develop(cfg, files.load(PARENT.PROTOCOL))
    details = {p: {n: v for n, v in arms.items() if n.startswith(("h", "no_audit/"))}
               for p, arms in development.items()}
    repair = ask(cfg, client, replies, "repair", prompt + " Synthetic development only. "
                 "Each vector is [total cost, supplemental fees, certified count]. Reduce total cost across regimes. "
                 + json.dumps(details, sort_keys=True, separators=(",", ":")))
    selected = min(product(cfg["horizons"], cfg["margins"]),
                   key=lambda x: (sum(p[f"h{x[0]}/m{x[1]}"][0] for p in development.values()), *x))
    fit = dict(registration=registration(), development=development,
               parsed=dict(initial=initial is not None, repair=repair is not None),
               programs={"deepseek_initial": initial or cfg["reference"],
                         "deepseek_repaired": repair or initial or cfg["reference"],
                         "synthetic_selection": dict(horizon=selected[0], margin=selected[1])},
               transcript=files.sha(RESPONSES.read_bytes()))
    record(FIT, fit)
    return fit


def download(cfg):
    if files.load(FIT)["registration"] != registration():
        raise ValueError("Freeze the feedback policies before acquiring the validation workbooks")
    with ThreadPoolExecutor(max_workers=2) as pool:
        assets = dict(pool.map(archive.philly.acquire, cfg["receivers"].items()))
    record(MANIFEST, dict(fit=files.sha(FIT.read_bytes()), assets=assets))
    print(f"Pinned {len(assets)} held endogenous-feedback workbooks", flush=True)


def probe(books, release, seed, known, profile, base):
    seen = {(x["series"], x["quarter"]) for x in known}
    rotation = (seed + release) % 4
    for candidate_seed in range(seed + 95111, seed + 95111 + 16 * 293, 293):
        cached, risk, world, rows = PARENT.job(books, release, 4, candidate_seed, profile, base)
        pool = tuple(zip(cached, risk, world, rows, strict=True))
        for v, age, observed, row in pool[rotation:] + pool[:rotation]:
            if (row["series"], row["quarter"]) not in seen:
                return v, age, observed
    raise ValueError("No distinct reserved receipt was available for the calibration probe")


def archive_cases(cfg, base, books, release_count, profile, channel):
    low, high = cfg["switch_releases"]
    simulated = base | {"cohort_revocation_fraction": 1}
    exports = Random(cfg["visibility_seed"])
    for release in range(1, release_count):
        block = []
        for j, seed in enumerate(cfg["archive_task_seeds"]):
            width = 2 if j % 2 == 0 else 4
            affected = profile == "coordinated" and low <= release <= high and j not in (0, 7)
            contract = "cohort_revocation" if affected else "historical"
            cached, risk, world, rows = PARENT.job(books, release, width, seed, contract, simulated)
            k = PARENT.threshold(("any", "majority", "all")[(j + release) % 3], width)
            cap = base["budgets"][str(width)][(j // 2 + release) % 2]
            block.append(sim.Case(sim.base.Task(cached, risk, k, cap), world,
                                  exports.random() < cfg["visibility"][channel],
                                  *probe(books, release, seed, rows, contract, simulated)))
        yield tuple(block)


def panel(cfg, fit):
    manifest = files.load(MANIFEST)
    if manifest["fit"] != files.sha(FIT.read_bytes()) or set(manifest["assets"]) != set(cfg["receivers"]):
        raise ValueError("Validation workbooks differ from the frozen programs")
    base = files.load(PARENT.PROTOCOL)
    releases = files.load(PARENT.parent.prior.prior.PROTOCOL)["receiver_vintages"]
    books = archive.editions(manifest["assets"], releases)
    engine, fine = controller(cfg, base), controller(cfg, base, fine=True)
    rules = controls(cfg)
    for name, program in fit["programs"].items():
        rule = parse(program, cfg)
        rules[name] = rule
        rules[f"{name}_no_audit"] = replace(rule, mode="no_audit")
    rules["fine_full_forecast"] = rules["full_forecast"]
    rules["fine_ordinary_planned"] = rules["ordinary_planned"]
    profiles, traces = {}, {}
    for profile, channel in product(cfg["archives"], cfg["visibility"]):
        blocks = tuple(archive_cases(cfg, base, books, len(releases), profile, channel))
        label = f"{profile}/{channel}"
        profiles[label], traces[label] = {}, {}
        for name, rule in rules.items():
            frames = rollout(fine if name.startswith("fine_") else engine, cfg, blocks, rule, channel)
            profiles[label][name] = dict(total=summarize(frames), releases=[summarize([b]) for b in frames])
            traces[label][name] = frames
    spend = {name: cost(r["response"]["usage"]["prompt_tokens"], r["response"]["usage"]["completion_tokens"], FLASH)
             for name, r in files.load(RESPONSES).items()}
    return dict(profiles=profiles, api_rmb=spend, development=fit), traces


def run(args):
    cfg = files.load(PROTOCOL)
    if args.live or args.fit:
        freeze(cfg, Campus(FLASH) if args.live else None)
    elif args.download:
        download(cfg)
    else:
        result, traces = panel(cfg, freeze(cfg))
        record(SUMMARY, result)
        record(TRACE, json.loads(json.dumps(traces)))
        assets = tuple(archive.philly.archive.RAW / row["file"] for row in files.load(MANIFEST)["assets"].values())
        paths = (FIT, RESPONSES, MANIFEST, SUMMARY, TRACE, *assets, *(ROOT / name for name in registration()))
        signatures = {str(p.relative_to(ROOT)): files.sha(p.read_bytes()) for p in paths}
        if args.record:
            record(SEAL, signatures)
        elif signatures != files.load(SEAL):
            raise ValueError("Endogenous-feedback replay differs from the pinned experiment")
        jobs = sum(p["ordinary_myopic"]["total"]["jobs"] for p in result["profiles"].values())
        print(f"Verified {jobs} endogenous-feedback cases", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    for name in ("live", "fit", "download", "record"):
        group.add_argument(f"--{name}", action="store_true")
    run(parser.parse_args())
