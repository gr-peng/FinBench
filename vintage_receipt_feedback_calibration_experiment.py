"""Prospective closed-loop replay of evidence acquisition and statistical updates."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from itertools import product
import json
from random import Random

from campus_api import Campus, FLASH, cost
import vintage_active_action_evidence_experiment as parent
import vintage_receipt_feedback_calibration as sim


ROOT, files, record, archive = parent.ROOT, parent.files, parent.record, parent.archive
PROTOCOL = parent.PROTOCOL.with_name("vintage_receipt_feedback_calibration_protocol.json")
FIT = parent.FIT.with_name("vintage_receipt_feedback_calibration_fit.json")
RESPONSES = parent.RESPONSES.with_name("vintage_receipt_feedback_calibration_responses.json")
MANIFEST = parent.MANIFEST.with_name("vintage_receipt_feedback_calibration_sources.json")
SUMMARY = parent.SUMMARY.with_name("vintage_receipt_feedback_calibration_summary.json")
TRACE = parent.TRACE.with_name("vintage_receipt_feedback_calibration_traces.json.gz")
SEAL = parent.SEAL.with_name("vintage_receipt_feedback_calibration_sha256.json")


def registration():
    paths = (PROTOCOL, parent.SEAL, *(ROOT / name for name in (
        "vintage_receipt_feedback_calibration.py", "vintage_receipt_feedback_calibration_experiment.py",
        "vintage_active_action_calibration.py",
    )))
    return {str(p.relative_to(ROOT)): files.sha(p.read_bytes()) for p in paths}


def references():
    return {
        "static": sim.Rule(0, True, "none", 0),
        "cumulative": sim.Rule(0, True, "none", 0),
        "recent": sim.Rule(16, True, "none", 0),
        "successful_logs": sim.Rule(16, False, "none", 0),
        "recent_after_stamp": sim.Rule(16, True, "after_stamp", 4),
        "recent_after_quote": sim.Rule(16, True, "after_quote", 4),
        "recent_before_quote": sim.Rule(16, True, "before_quote", 4),
        "transferred_logs": sim.Rule(16, True, "none", 0),
    }


def summarize(frames):
    total = Counter()
    for edition in frames:
        for case in edition["jobs"]:
            total.update({k: v for k, v in case["result"].items() if k not in ("evidence", "evidence_mask")})
    return dict(total)


def developed(base, cfg):
    rng = Random(1229)
    scores = {}
    for label in ("historical", "switchback"):
        releases = []
        for edition in range(13):
            jobs = []
            for j in range(4):
                width = 2 if j < 2 else 4
                cached = tuple(rng.random() < 0.6 for _ in range(width))
                risk = tuple(i % 2 for i in range(width))
                event = base["common_events"][int(label == "switchback" and 4 <= edition < 9 and j != 1)]
                laws = parent.sim.likelihoods(cached, risk, event)
                world = tuple(rng.choices(parent.sim.REPORTS, rates, k=1)[0] for rates in laws)
                jobs.append(sim.Job(cached, risk, width if j % 2 else width // 2 + 1, 2 + 2 * width, world))
            releases.append(tuple(jobs))
        config = base | cfg
        scores[label] = {}
        for name, rule in references().items():
            if name == "transferred_logs":
                continue
            frames, _ = sim.stream(releases, config, rule, fixed=name == "static")
            sums = summarize(frames)
            scores[label][name] = {n: sums.get(n, 0) for n in ("objective", "verified", "fees", "audits")}
    return scores


def parse_model(row):
    raw = (row["text"] or "").strip()
    if raw.startswith("```json\n") and raw.endswith("```"):
        raw = raw[8:-3].strip()
    try:
        return sim.parse(json.loads(raw))
    except (ValueError, TypeError):
        return None


def request(client, replies, label, prompt):
    if label not in replies:
        if client is None:
            raise ValueError(f"Missing saved feedback-policy response {label}")
        replies[label] = dict(prompt=prompt, response=client.complete(prompt, f"vintage-receipt-feedback/{label}", limit=210))
        files.save(RESPONSES, replies)
        print(f"Archived feedback-policy response {label}", flush=True)
    if replies[label]["prompt"] != prompt:
        raise ValueError("The saved response belongs to a different evidence budget problem")
    return parse_model(replies[label]["response"])


def freeze(cfg, client=None):
    replies = files.load(RESPONSES) if RESPONSES.exists() else {}
    base = files.load(parent.PROTOCOL)
    prompt = (
        "Configure an online receipt-harness calibration loop. The exact planner uses a latent common-staleness prior. "
        "It buys verified disclosure within each task budget, and an unresolved task carries an 18-unit penalty. "
        "Each release's forecasts are fixed before that release, then the harness may fit actual paid logs using missing-data likelihood. "
        "During some releases a hidden scope change makes receipts jointly stale, then ordinary conditions return. "
        "window: 0 for all earlier jobs, or choose 8,16,32. include_failures controls whether logs from unresolved tasks are retained. "
        "audit: none, before_quote, after_quote, or after_stamp. before_quote costs 4 inside that decision's budget and contributes evidence. "
        "After-decision audits do not affect that decision, cost 4 for quote or 1 for stamp in a separate paid budget, and can improve later estimates. "
        "A stamp failure reveals no actual vote. Set every to 0 for none or to 4 or 8 otherwise. "
        "Minimize fees plus no-decision penalty over unknown regimes, preserving certified action safety. "
        "Return only a JSON object with window, include_failures, audit, every."
    )
    original = request(client, replies, "initial", prompt)
    initial = original or references()["recent"]
    dev = developed(base, cfg)
    repaired = request(client, replies, "repair", prompt + " Review the synthetic closed-loop trial. "
                       + json.dumps(dict(incumbent=asdict(initial), developer=dev), sort_keys=True, separators=(",", ":")))
    fit = dict(registration=registration(), development=dev, parsed=dict(initial=original is not None, repair=repaired is not None),
               rules={"deepseek_initial": asdict(initial), "deepseek_repaired": asdict(repaired or initial)},
               transcript=files.sha(RESPONSES.read_bytes()))
    record(FIT, fit)
    return fit


def download(cfg):
    if files.load(FIT)["registration"] != registration():
        raise ValueError("Freeze policy and feedback settings before acquiring receiver workbooks")
    with ThreadPoolExecutor(max_workers=2) as pool:
        assets = dict(pool.map(archive.philly.acquire, cfg["receivers"].items()))
    record(MANIFEST, dict(fit=files.sha(FIT.read_bytes()), assets=assets))
    print(f"Pinned {len(assets)} held feedback loop workbooks", flush=True)


def world_jobs(cfg, base, editions, n_releases, profile):
    lower, upper = cfg["editions_with_change"]
    for release in range(1, n_releases):
        jobs = []
        for (width, caps), seed in product(cfg["budgets"].items(), cfg["seeds"]):
            size = int(width)
            args = (editions, release, size, seed)
            cached, risk, world, details = parent.job(*args, "historical", base)
            triggered = lower <= release <= upper and (release * 17 + seed + size) % 4 != 0
            if profile != "historical" and triggered:
                _, _, revoked, _ = parent.job(*args, "cohort_revocation", base | {"cohort_revocation_fraction": 1})
                issuer = sorted(editions)[(release + seed) % len(editions)]
                world = tuple(r if profile == "switchback" or row["series"] == issuer else w
                              for r, w, row in zip(revoked, world, details, strict=True))
            count = parent.threshold(("any", "majority", "all")[(release + seed + size) % 3], size)
            for cap in caps:
                jobs.append(sim.Job(cached, risk, count, cap, world))
        yield tuple(jobs)


def panel(cfg, frozen):
    manifest = files.load(MANIFEST)
    if manifest["fit"] != files.sha(FIT.read_bytes()) or set(manifest["assets"]) != set(cfg["receivers"]):
        raise ValueError("The closed-loop validation is detached from its frozen programs")
    base = files.load(parent.PROTOCOL)
    vintage_names = files.load(parent.parent.prior.prior.PROTOCOL)["receiver_vintages"]
    books = archive.editions(manifest["assets"], vintage_names)
    controls = references() | {name: sim.parse(p) for name, p in frozen["rules"].items()}
    results, trajectories = {}, {}
    for profile in cfg["profiles"]:
        blocks = tuple(world_jobs(cfg, base, books, len(vintage_names), profile))
        frames, reference = sim.stream(blocks, base | cfg, controls["static"], fixed=True)
        results[profile], trajectories[profile] = {}, {}
        for name, rule in controls.items():
            arm = frames if name == "static" else sim.stream(blocks, base | cfg, rule,
                    external=reference if name == "transferred_logs" else None)[0]
            overall = summarize(arm)
            overall["changed_evidence_jobs"] = sum(a["state"] != b["state"]
                for x, y in zip(arm, frames, strict=True) for a, b in zip(x["jobs"], y["jobs"], strict=True))
            results[profile][name] = dict(total=overall, releases=[summarize([r]) for r in arm],
                                          prior_by_release=[r["prior"] for r in arm])
            trajectories[profile][name] = arm
    api_rmb = {stage: cost(r["response"]["usage"]["prompt_tokens"], r["response"]["usage"]["completion_tokens"], FLASH)
               for stage, r in files.load(RESPONSES).items()}
    return dict(profiles=results, api_rmb=api_rmb, fitting=frozen), trajectories


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    flags = cli.add_mutually_exclusive_group()
    for name in ("live", "fit", "download", "record"):
        flags.add_argument(f"--{name}", action="store_true")
    args = cli.parse_args()
    cfg = files.load(PROTOCOL)
    if args.live or args.fit:
        freeze(cfg, Campus(FLASH) if args.live else None)
    elif args.download:
        download(cfg)
    else:
        result, trace = panel(cfg, freeze(cfg))
        record(SUMMARY, result)
        record(TRACE, trace)
        assets = tuple(archive.philly.archive.RAW / row["file"] for row in files.load(MANIFEST)["assets"].values())
        paths = (FIT, RESPONSES, MANIFEST, SUMMARY, TRACE, *assets, *(ROOT / p for p in registration()))
        signatures = {str(p.relative_to(ROOT)): files.sha(p.read_bytes()) for p in paths}
        if args.record:
            record(SEAL, signatures)
        elif signatures != files.load(SEAL):
            raise ValueError("The closed-loop replay differs from the frozen results")
        print(f"Verified {sum(p['static']['total']['jobs'] for p in result['profiles'].values())} feedback-loop cases", flush=True)
