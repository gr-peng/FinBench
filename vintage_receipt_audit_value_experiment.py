"""Prospective evaluation of decision-valued post-settlement audits."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from itertools import product
import json
from random import Random

from campus_api import Campus, FLASH, cost
import vintage_receipt_feedback_calibration_experiment as previous
import vintage_receipt_audit_value as sim


ROOT, files, record, archive = previous.ROOT, previous.files, previous.record, previous.archive
NAME = "vintage_receipt_audit_value"
PROTOCOL = previous.PROTOCOL.with_name(f"{NAME}_protocol.json")
FIT = previous.FIT.with_name(f"{NAME}_fit.json")
RESPONSES = previous.RESPONSES.with_name(f"{NAME}_responses.json")
MANIFEST = previous.MANIFEST.with_name(f"{NAME}_sources.json")
SUMMARY = previous.SUMMARY.with_name(f"{NAME}_summary.json")
TRACE = previous.TRACE.with_name(f"{NAME}_traces.json.gz")
SEAL = previous.SEAL.with_name(f"{NAME}_sha256.json")


def registration():
    paths = (PROTOCOL, previous.SEAL, ROOT / f"{NAME}.py", ROOT / f"{NAME}_experiment.py")
    return {str(p.relative_to(ROOT)): files.sha(p.read_bytes()) for p in paths}


def parse(obj, cfg):
    if (not isinstance(obj, dict) or set(obj) != {"horizon", "retention_pct"}
            or any(type(v) is not int for v in obj.values())
            or obj["horizon"] not in cfg["horizons"] or obj["retention_pct"] not in cfg["retentions_pct"]):
        raise ValueError("Expected a registered audit horizon and retention")
    return sim.Rule("value", obj["horizon"], obj["retention_pct"] / 100)


def references(cfg):
    default = parse(cfg["reference"], cfg)
    return {
        "fixed": replace(default, signal="none"),
        "no_extra": replace(default, signal="none"),
        "periodic_stamp": replace(default, signal="periodic"),
        "entropy": replace(default, signal="entropy"),
        "decision_value": default,
        "short_horizon": replace(default, horizon=min(cfg["horizons"])),
        "long_horizon": replace(default, horizon=max(cfg["horizons"])),
        "free_decision_value": default,
    }


def summarize(rows):
    totals = Counter()
    for block in rows:
        for row in block:
            result = row["result"]
            totals.update({k: result[k] for k in ("objective", "verified", "authorized", "fees", "audits", "audit_fees")})
            totals["jobs"] += 1
            totals["positive_offer_jobs"] += any(x["net"] > 1e-9 for x in row["offers"])
            totals["zero_value_positive_entropy_jobs"] += any(
                x["bits"] > 1e-9 and x["value"] <= 1e-9 for x in row["offers"]
            )
            totals["audit_state_changes"] += (
                row["purchase"] is not None and abs(row["after_task"] - row["after_audit"]) > 1e-9
            )
    return dict(totals)


def evaluate(controller, blocks, cfg, name, rule):
    return controller.stream(blocks, rule, spend_per_release=cfg["supplemental_cap_per_release"],
                             memory=cfg["past_templates"], fixed=name == "fixed", free=name == "free_decision_value")


def synthetic(cfg, base, profile):
    rng = Random(2389)
    for release in range(12):
        block = []
        for j in range(8):
            width = 2 if j % 2 == 0 else 4
            cached = tuple(rng.random() < 0.58 for _ in range(width))
            risk = tuple((i + j) % 2 for i in range(width))
            event = base["common_events"][int(3 <= release <= 7 and j not in (0, 7))] if profile == "coordinated" else (
                base["common_events"][int(j in (2, 5))]
            )
            law = sim.evidence.likelihoods(cached, risk, event)
            world = tuple(rng.choices(sim.evidence.REPORTS, row, k=1)[0] for row in law)
            k = previous.parent.threshold(("any", "majority", "all")[(j + release) % 3], width)
            cap = base["budgets"][str(width)][(j // 2 + release) % 2]
            block.append((sim.Task(cached, risk, k, cap), world))
        yield tuple(block)


def development(cfg, base):
    controller = sim.Controller(base["fees"], base["common_events"], tuple(cfg["palette"]), cfg["stationary_stress"])
    grid = {f"h{h}/r{p}": sim.Rule("value", h, p / 100)
            for h, p in product(cfg["horizons"], cfg["retentions_pct"])}
    result = {}
    for profile in ("coordinated", "transient"):
        blocks = tuple(synthetic(cfg, base, profile))
        comparison = references(cfg) | grid
        result[profile] = {}
        for name, rule in comparison.items():
            row = summarize(evaluate(controller, blocks, cfg, name, rule))
            result[profile][name] = {k: row[k] for k in ("objective", "verified", "audit_fees")}
    return result


def request(cfg, client, replies, label, prompt):
    if label not in replies:
        if client is None:
            raise ValueError(f"Missing archived audit-value response {label}")
        response = client.complete(prompt, f"vintage-receipt-audit-value/{label}", limit=140)
        replies[label] = dict(prompt=prompt, response=response)
        files.save(RESPONSES, replies)
        print(f"Archived audit-value response {label}", flush=True)
    if replies[label]["prompt"] != prompt:
        raise ValueError("The archived response belongs to a different audit-value protocol")
    output = (replies[label]["response"]["text"] or "").strip()
    if output.startswith("```json\n") and output.endswith("```"):
        output = output[8:-3].strip()
    try:
        row = json.loads(output)
        parse(row, cfg)
        return row
    except (TypeError, ValueError):
        return None


def freeze(cfg, client=None):
    replies = files.load(RESPONSES) if RESPONSES.exists() else {}
    prompt = (
        "Choose two parameters for an evidence-acquisition harness that settles repeated financial decisions. "
        "A task can commit only with authenticated receipts. Within each task choose an exact purchase policy "
        "from five alternatives designed for different regime priors. After settling, the harness can spend 1 "
        "for an unused stamp (a stale stamp reveals no vote) or 4 for a fresh quote. "
        "Buy only when the projected reduction in expected future settlement costs exceeds the extra fee. "
        "The projection uses recent public task shapes and omits the evidence future tasks would gather anyway. "
        "Actual runtime updates from both its ordinary receipts and extra purchases. The underlying environment may "
        "shift across many jobs together or revert quickly. Unresolved tasks cost 18. "
        "Return only JSON with horizon (4,8,16,32 tasks) and retention_pct (85,95,98 per task)."
    )
    first = request(cfg, client, replies, "initial", prompt)
    dev = development(cfg, files.load(previous.parent.PROTOCOL))
    concise = {p: {n: [r["objective"], r["audit_fees"]] for n, r in rows.items()
                   if n.startswith("h") or n == "no_extra"} for p, rows in dev.items()}
    repaired = request(cfg, client, replies, "repair", prompt + " Synthetic held-aside development only. "
                       "Each vector is [total cost,audit fees]. Lower total cost is better. "
                       + json.dumps(concise, separators=(",", ":"), sort_keys=True))
    fitted = dict(registration=registration(), development=dev, parsed=dict(initial=first is not None, repair=repaired is not None),
                  programs={"deepseek_initial": first or cfg["reference"],
                            "deepseek_repaired": repaired or first or cfg["reference"]},
                  transcript=files.sha(RESPONSES.read_bytes()))
    record(FIT, fitted)
    return fitted


def download(cfg):
    if files.load(FIT)["registration"] != registration():
        raise ValueError("Freeze the audit policy before retrieving the validation workbooks")
    with ThreadPoolExecutor(max_workers=2) as pool:
        assets = dict(pool.map(archive.philly.acquire, cfg["receivers"].items()))
    record(MANIFEST, dict(fit=files.sha(FIT.read_bytes()), assets=assets))
    print(f"Pinned {len(assets)} held audit-value workbooks", flush=True)


def archive_jobs(cfg, base, books, release_count, profile):
    lower, upper = cfg["switch_releases"]
    for release in range(1, release_count):
        block = []
        for j, seed in enumerate(cfg["seeds"]):
            width = 2 if j % 2 == 0 else 4
            args = books, release, width, seed
            cached, risk, actual, witnesses = previous.parent.job(*args, "historical", base)
            in_switch = lower <= release <= upper and j not in (0, 7)
            transient = j in (2, 5) or (j == 0 and release in (1, release_count - 1))
            if (profile in ("coordinated", "local") and in_switch) or (profile == "transient" and transient):
                _, _, revoked, _ = previous.parent.job(*args, "cohort_revocation",
                                                        base | {"cohort_revocation_fraction": 1})
                issuer = sorted(books)[(j + release) % len(books)]
                actual = tuple(r if profile != "local" or witness["series"] == issuer else a
                               for r, a, witness in zip(revoked, actual, witnesses, strict=True))
            k = previous.parent.threshold(("any", "majority", "all")[(j + release) % 3], width)
            cap = base["budgets"][str(width)][(j // 2 + release) % 2]
            block.append((sim.Task(cached, risk, k, cap), actual))
        yield tuple(block)


def panel(cfg, frozen):
    manifest = files.load(MANIFEST)
    if manifest["fit"] != files.sha(FIT.read_bytes()) or set(manifest["assets"]) != set(cfg["receivers"]):
        raise ValueError("Held receipt workbooks do not correspond to the frozen policy")
    base = files.load(previous.parent.PROTOCOL)
    vintages = files.load(previous.parent.parent.prior.prior.PROTOCOL)["receiver_vintages"]
    books = archive.editions(manifest["assets"], vintages)
    controller = sim.Controller(base["fees"], base["common_events"], tuple(cfg["palette"]), cfg["stationary_stress"])
    rules = references(cfg)
    for name, program in frozen["programs"].items():
        rule = parse(program, cfg)
        rules[name] = rule
        rules[f"{name}_no_extra"] = replace(rule, signal="none")
    profiles, traces = {}, {}
    for profile in cfg["profiles"]:
        blocks = tuple(archive_jobs(cfg, base, books, len(vintages), profile))
        profiles[profile], traces[profile] = {}, {}
        for name, rule in rules.items():
            rows = evaluate(controller, blocks, cfg, name, rule)
            profiles[profile][name] = dict(total=summarize(rows), releases=[summarize([block]) for block in rows])
            traces[profile][name] = rows
    spend = {label: cost(row["response"]["usage"]["prompt_tokens"], row["response"]["usage"]["completion_tokens"], FLASH)
             for label, row in files.load(RESPONSES).items()}
    return dict(profiles=profiles, fitting=frozen, api_rmb=spend), traces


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
        assets = tuple(archive.philly.archive.RAW / asset["file"] for asset in files.load(MANIFEST)["assets"].values())
        paths = (FIT, RESPONSES, MANIFEST, SUMMARY, TRACE, *assets, *(ROOT / name for name in registration()))
        signatures = {str(p.relative_to(ROOT)): files.sha(p.read_bytes()) for p in paths}
        if args.record:
            record(SEAL, signatures)
        elif signatures != files.load(SEAL):
            raise ValueError("Audit-value replay differs from the pinned experiment")
        cases = sum(p["fixed"]["total"]["jobs"] for p in result["profiles"].values())
        print(f"Verified {cases} audit-value cases", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mutually_exclusive = parser.add_mutually_exclusive_group()
    for flag in ("live", "fit", "download", "record"):
        mutually_exclusive.add_argument(f"--{flag}", action="store_true")
    run(parser.parse_args())
