"""Prospective replay of compound financial settlements with in-flight receipt changes."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from decimal import Decimal
from itertools import product
import json
from random import Random

from campus_api import Campus, FLASH, cost
import vintage_fork_receipt_lease_experiment as prior
import vintage_joint_receipt_commit as sim


ROOT, files = prior.ROOT, prior.files
archive = prior.prior.prior.study.first.study
record = prior.prior.prior.record
PROTOCOL = prior.PROTOCOL.with_name("vintage_joint_receipt_commit_protocol.json")
FIT = prior.FIT.with_name("vintage_joint_receipt_commit_fit.json")
MANIFEST = prior.MANIFEST.with_name("vintage_joint_receipt_commit_sources.json")
RESPONSES = prior.RESPONSES.with_name("vintage_joint_receipt_commit_responses.json")
SUMMARY = prior.SUMMARY.with_name("vintage_joint_receipt_commit_summary.json")
TRACE = prior.TRACE.with_name("vintage_joint_receipt_commit_traces.json.gz")
SEAL = prior.SEAL.with_name("vintage_joint_receipt_commit_sha256.json")
REPLAY_SEAL = prior.SEAL.with_name("vintage_joint_receipt_commit_replay_sha256.json")
PREREGISTERED_RUNNER = FIT.with_name("vintage_joint_receipt_commit_preregistered_runner.py")


def registration(*, frozen=False):
    paths = (PROTOCOL, prior.SEAL, *(ROOT / name for name in (
        "vintage_joint_receipt_commit.py", "vintage_joint_receipt_commit_experiment.py")))
    registered = {str(p.relative_to(ROOT)): files.sha(p.read_bytes()) for p in paths}
    if frozen and PREREGISTERED_RUNNER.exists():
        registered["vintage_joint_receipt_commit_experiment.py"] = files.sha(PREREGISTERED_RUNNER.read_bytes())
    return registered


def references():
    return {
        "lease_deadline_only": sim.Rule("unchecked", "stop", "same_id", 3),
        "sequential_validation": sim.Rule("point_checks", "stop", "same_id", 3),
        "epoch_validation": sim.Rule("epoch_only", "changed", "same_id", 3),
        "reject_without_repair": sim.Rule("full_vector", "stop", "same_id", 3),
        "refresh_all": sim.Rule("full_vector", "all", "same_id", 3),
        "retain_valid_receipts": sim.Rule("full_vector", "changed", "same_id", 3),
        "new_id_after_timeout": sim.Rule("full_vector", "changed", "new_id", 3),
    }


def scenarios(real, profile, updated, target, width):
    finish = width + 1
    adjacent = (target + 1) % width
    stamp = updated[target]
    revoked = replace(stamp, epoch=real[target].epoch + 1)
    more = replace(updated[adjacent], epoch=real[adjacent].epoch + 1)
    changes = {
        "stable": (),
        "change_before_checks": (sim.Change(1, target, revoked),),
        "revocation_after_checks": (sim.Change(finish, target, revoked),),
        "quote_after_checks": (sim.Change(finish, target, stamp),),
        "change_during_repair": (sim.Change(finish, target, revoked), sim.Change(finish + 2, adjacent, more)),
        "persistent_churn": tuple(sim.Change(t, target, replace(revoked, epoch=revoked.epoch + i))
                                  for i, t in enumerate(range(finish, finish + 5 * (width + 1)))),
        "lost_ack": (),
        "lost_ack_then_revocation": (sim.Change(finish + 1, target, revoked),),
    }
    return sim.Flight(real, changes[profile], profile.startswith("lost_ack"))


def semantic_receivers(pairs, width, seed, threshold):
    cells = []
    rng = Random(seed)
    per_series, remainder = divmod(width, len(pairs))
    if per_series < 1 or remainder:
        raise ValueError("Every held authority must contribute the same positive number of receipts")
    for code, (older, newer) in pairs.items():
        prior_series, follow = older.series[code], newer.series[code]
        common = sorted(prior_series.keys() & follow.keys())[-12:]
        cells.extend((code, quarter, prior_series[quarter], follow[quarter])
                     for quarter in rng.sample(common, per_series))
    rng.shuffle(cells)
    before, after, lineage = [], [], []
    offsets = (Decimal("0"), Decimal("-0.10"), Decimal("0.10"))
    for i, (code, quarter, old, new) in enumerate(cells):
        floor = old.value + offsets[(i + seed) % len(offsets)]
        previous = sim.Receipt((code, quarter), 0, 0, old.value >= floor)
        active = sim.Receipt(previous.scope, 0, 1, new.value >= floor) if abs(new.value - old.value) > threshold else previous
        before.append(previous)
        after.append(active)
        lineage.append(dict(series=code, quarter=quarter, cells=[old.location, new.location],
                            growth=[str(old.value), str(new.value)], trigger=str(floor)))
    return tuple(before), tuple(after), lineage


def compact(metrics):
    names = ("jobs", "exactly_once_valid", "acknowledged_valid", "stale_receipts", "wrong_actions",
             "duplicate_settlements", "outcome_unknown", "unsettled", "fees", "elapsed_ticks")
    return {key: metrics.get(key, 0) for key in names}


def dev(cfg, rule):
    cases = {}
    for width in cfg["widths"]:
        original = tuple(sim.Receipt(("developer", n), 0, 0, True) for n in range(width))
        changed = tuple(replace(r, revision=1, approval=False) for r in original)
        for profile in cfg["profiles"]:
            flight = scenarios(original, profile, changed, 0, width)
            totals, trace = sim.execute(flight, rule, cfg["fees"])
            events = [e for e in trace if e["event"] in ("rejected", "settled", "deduplicated")]
            cases[f"{width}/{profile}"] = dict(metrics=compact(totals), events=events)
    return cases


def parse_model(row):
    text = (row["text"] or "").strip()
    if text.startswith("```json\n") and text.endswith("```"):
        text = text[8:-3].strip()
    try:
        return sim.parse(json.loads(text))
    except (ValueError, TypeError, AttributeError):
        return None


def ask(client, replies, label, prompt):
    if label not in replies:
        if client is None:
            raise ValueError(f"The frozen settlement model is missing response {label}")
        replies[label] = dict(prompt=prompt, response=client.complete(prompt, f"vintage-joint-receipt-commit/{label}", limit=230))
        files.save(RESPONSES, replies)
        print(f"Archived multi-receipt settlement response {label}", flush=True)
    if replies[label]["prompt"] != prompt:
        raise ValueError("Frozen response does not match its registered developer evidence")
    return parse_model(replies[label]["response"])


def freeze(cfg, client=None):
    replies = files.load(RESPONSES) if RESPONSES.exists() else {}
    prompt = (
        "Configure an agent that settles a joint financial instruction using two or four revocable tool receipts. "
        "Maximize acknowledged exactly-once correct settlement, preserve each receipt's authority scope and quote revision, "
        "then minimize supplier fees and completion time. A quote or authoritative reply may change while another check is in flight. "
        "validate options: unchecked uses cached receipts; point_checks checks sources individually during preparation; "
        "epoch_only checks scope and epoch at the atomic settlement event; full_vector also checks ordinary quote revision and approval there. "
        "repair: all renews the entire bundle after rejection; changed renews only sources named by the conflict response; stop abandons. "
        "retry: same_id retries an acknowledgement loss with the identical operation ID and payload; new_id creates a new operation. "
        "attempts is the finite maximum count of submitted attempts, ranged 1 to 5. A matching checkout costs 1, a full replacement 4, "
        "and a submission 1. After renewal the policy can revalidate, and a new change may occur. "
        "Return strictly a single JSON object with validate, repair, retry and attempts."
    )
    first = ask(client, replies, "initial", prompt)
    initial = first or references()["refresh_all"]
    feedback = dev(cfg, initial)
    repaired = ask(client, replies, "repair", prompt + " Revise after auditing these development calls. "
                   + json.dumps(dict(current=asdict(initial), evidence=feedback), sort_keys=True, separators=(",", ":")))
    programs = references() | {"deepseek_initial": initial, "deepseek_repaired": repaired or initial}
    final = dict(registration=registration(frozen=True), models={name: asdict(r) for name, r in programs.items()},
                 parsed=dict(initial=first is not None, repair=repaired is not None), development=feedback,
                 transcript=files.sha(RESPONSES.read_bytes()))
    record(FIT, final)
    return final


def download(cfg):
    if files.load(FIT)["registration"] != registration(frozen=True):
        raise ValueError("Freeze the settlement programs before acquiring held sources")
    with ThreadPoolExecutor(max_workers=2) as pool:
        acquired = dict(pool.map(archive.philly.acquire, cfg["receivers"].items()))
    record(MANIFEST, dict(fit=files.sha(FIT.read_bytes()), assets=acquired))
    print(f"Pinned {len(acquired)} held multi-receipt workbooks", flush=True)


def replay(cfg, fit):
    manifest = files.load(MANIFEST)
    if manifest["fit"] != files.sha(FIT.read_bytes()) or set(manifest["assets"]) != set(cfg["receivers"]):
        raise ValueError("The held settlement trajectories are detached from frozen programs")
    names = files.load(prior.prior.PROTOCOL)["receiver_vintages"]
    books = archive.editions(manifest["assets"], names)
    policies = {n: sim.parse(p) for n, p in fit["models"].items()}
    panels = {code: tuple(zip(series, series[1:])) for code, series in books.items()}
    volume = len(names) - 1
    totals, detail, examples = {}, {}, {}
    for width, profile, seed in product(cfg["widths"], cfg["profiles"], cfg["seeds"]):
        key = f"{width}/{profile}/{seed}"
        totals[key] = {model: Counter() for model in policies}
        detail[key] = []
        for edition in range(volume):
            sources = {code: editions[edition] for code, editions in panels.items()}
            before, after, lineage = semantic_receivers(sources, width, seed + edition * 311,
                                                        Decimal(cfg["minimum_revision_points"]))
            flight = scenarios(before, profile, after, (edition + seed) % width, width)
            counts = {}
            events = {}
            for model, rule in policies.items():
                counts[model], events[model] = sim.execute(flight, rule, cfg["fees"])
                if model in ("retain_valid_receipts", "refresh_all", "reject_without_repair") and (
                    counts[model].get("unsafe_settlements", 0) or counts[model].get("duplicate_settlements", 0)
                ):
                    raise ValueError("A certified joint settlement policy accepted an unsafe payment")
                totals[key][model].update(counts[model])
            detail[key].append(dict(edition=edition, receipts=lineage, metrics=counts))
            if edition == 0:
                bodies = [asdict(r) | {"scope": list(r.scope)} for r in before]
                change_bodies = [{"tick": c.tick, "source": c.source,
                                  "receipt": asdict(c.receipt) | {"scope": list(c.receipt.scope)}}
                                 for c in flight.changes]
                examples[key] = dict(before=bodies, changes=change_bodies, replies=events)
    api_rmb = {s: cost(r["response"]["usage"]["prompt_tokens"], r["response"]["usage"]["completion_tokens"], FLASH)
               for s, r in files.load(RESPONSES).items()}
    return dict(models=fit["models"], grouped=totals, detailed=detail, api_rmb=api_rmb), examples


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    flags = cli.add_mutually_exclusive_group()
    for flag in ("live", "fit", "download", "record"):
        flags.add_argument(f"--{flag}", action="store_true")
    args = cli.parse_args()
    cfg = files.load(PROTOCOL)
    if args.live or args.fit:
        freeze(cfg, Campus(FLASH) if args.live else None)
    elif args.download:
        download(cfg)
    else:
        result, trace = replay(cfg, freeze(cfg))
        record(SUMMARY, result)
        record(TRACE, trace)
        assets = tuple(archive.philly.archive.RAW / v["file"] for v in files.load(MANIFEST)["assets"].values())
        archived = (PREREGISTERED_RUNNER, SEAL) if PREREGISTERED_RUNNER.exists() else ()
        paths = (FIT, RESPONSES, MANIFEST, SUMMARY, TRACE, *assets, *archived, *(ROOT / k for k in registration()))
        signed = {str(p.relative_to(ROOT)): files.sha(p.read_bytes()) for p in paths}
        seal = REPLAY_SEAL if archived else SEAL
        if args.record:
            record(seal, signed)
        elif signed != files.load(seal):
            raise ValueError("Compound settlements did not match the registered replay")
        print(f"Replayed {sum(map(len, result['detailed'].values()))} in-flight receipt trajectories", flush=True)
