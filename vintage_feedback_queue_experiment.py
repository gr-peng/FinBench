"""Freeze deadline-safe schedulers and score new macro releases and SEC transfer."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from decimal import Decimal
import gzip
from itertools import product
import json
from random import Random

from campus_api import Campus, FLASH, cost
import vintage_endogenous_feedback_experiment as prior
import vintage_feedback_queue as sim

ROOT, files, record, archive = prior.ROOT, prior.files, prior.record, prior.archive
NAME = "vintage_feedback_queue"
PROTOCOL = prior.PROTOCOL.with_name(f"{NAME}_protocol.json")
FIT = prior.FIT.with_name(f"{NAME}_fit.json")
RESPONSES = prior.RESPONSES.with_name(f"{NAME}_responses.json")
MANIFEST = prior.MANIFEST.with_name(f"{NAME}_sources.json")
SUMMARY = prior.SUMMARY.with_name(f"{NAME}_summary.json")
TRACE = prior.TRACE.with_name(f"{NAME}_traces.json.gz")
SEAL = prior.SEAL.with_name(f"{NAME}_sha256.json")


@dataclass(frozen=True)
class Batch:
    tasks: tuple
    worlds: tuple
    probe: tuple
    authority: str


def registration(cfg):
    paths = (PROTOCOL, prior.SEAL, ROOT / cfg["sec_input"], ROOT / f"{NAME}.py", ROOT / f"{NAME}_experiment.py")
    return {str(p.relative_to(ROOT)): files.sha(p.read_bytes()) for p in paths}


def parse(program, cfg):
    if (not isinstance(program, dict) or set(program) != {"advance", "allow_probe"}
            or type(program["advance"]) is not int or program["advance"] not in cfg["advance_options"]
            or type(program["allow_probe"]) is not bool):
        raise ValueError("Expected a registered advance cap and a boolean probe choice")
    return sim.Rule("planned", **program)


def controls(cfg):
    planner = parse(cfg["reference"], cfg)
    n = len(cfg["widths"]) - 1
    return {
        "fifo": sim.Rule("cost", 0, False),
        "independent_fifo": sim.Rule("cost", 0, False, transfer_logs=False),
        "cost_first": sim.Rule("cost", n, False),
        "entropy_first": sim.Rule("entropy", n, False),
        "random_feasible": sim.Rule("random", n, False),
        "planned_fifo": replace(planner, advance=0),
        "planned_fifo_probe": replace(planner, advance=0, allow_probe=True),
        "planned_queue": planner,
        "planned_queue_probe": replace(planner, allow_probe=True),
        "omits_log_value": replace(planner, credit_logs=False),
    }


def slots(batch, layout):
    count = len(batch.tasks)
    return tuple(sim.Slot(task, min(count, i + 1 + layout["slack"]), i in layout["exports"])
                 for i, task in enumerate(batch.tasks))


def run_batch(engine, batch, layout, rule, seed):
    result = sim.run_queue(engine, slots(batch, layout), batch.worlds, batch.probe[:2], batch.probe[2], rule, seed)
    return dict(result, authority=batch.authority)


def rollout(engine, batches, layout, rule, cfg, *, adaptive=False):
    log_odds = 0.0
    records = []
    for i, batch in enumerate(batches):
        use_shared = not adaptive or log_odds >= cfg["gate"]["minimum_log_odds"]
        applied = rule if use_shared else sim.Rule("cost", 0, False, transfer_logs=False)
        result = run_batch(engine, batch, layout, applied, cfg["seed"] + i)
        effect = sim.shared_log_evidence(result, engine.stationary)
        result.update(shared_model=bool(use_shared and rule.transfer_logs), gate_log_odds=log_odds,
                      shared_log_evidence=effect)
        log_odds = cfg["gate"]["history_weight"] * log_odds + effect
        records.append(result)
    return records


def summarize(entries):
    totals = Counter()
    for entry in entries:
        totals["batches"] += 1
        totals["shared_batches"] += entry["shared_model"]
        totals["objective"] += entry["objective"]
        totals["audit_fees"] += entry["audit_fee"]
        totals["probes"] += entry["probe"] is not None
        for task in entry["tasks"]:
            totals["jobs"] += 1
            totals["verified"] += task["result"]["verified"]
            totals["fees"] += task["result"]["fees"]
            totals["moved"] += task["index"] != task["time"] - 1
            totals["late"] += task["time"] > task["slot"]["deadline"]
    totals["fees"] += totals["audit_fees"]
    if totals["late"]:
        raise ValueError("A batch missed a mandatory deadline")
    return dict(totals)


def shape(task, cached, risk, index, base):
    width = len(cached)
    threshold = prior.PARENT.threshold(("any", "majority", "all")[(task + index) % 3], width)
    cap = base["budgets"][str(width)][(task // 2 + index) % 2]
    return sim.base.Task(tuple(cached), tuple(risk), threshold, cap)


def synthetic(cfg, base, profile):
    rng = Random(cfg["seed"])
    events = base["common_events"]
    for batch_id in range(24):
        common = rng.random() < 0.42
        tasks, worlds = [], []
        for j, width in enumerate(cfg["widths"]):
            mode = common if profile == "shared" else rng.random() < 0.42
            cached = tuple(rng.random() < 0.56 for _ in range(width))
            risk = tuple(i % 2 for i in range(width))
            probabilities = sim.evidence.likelihoods(cached, risk, events[int(mode)])
            worlds.append(tuple(rng.choices(sim.evidence.REPORTS, p, k=1)[0] for p in probabilities))
            tasks.append(shape(j, cached, risk, batch_id, base))
        mode = common if profile == "shared" else rng.random() < 0.42
        rates, = sim.evidence.likelihoods((True,), (batch_id % 2,), events[int(mode)])
        probe_world = rng.choices(sim.evidence.REPORTS, rates, k=1)[0]
        yield Batch(tuple(tasks), tuple(worlds), (True, batch_id % 2, probe_world), f"synthetic/{batch_id}")


def develop(cfg, base):
    engine = prior.controller(cfg | {"stationary_stress": 0.42, "mode_retention": 1.0,
                                     "palette": [0.02, 0.25, 0.5, 0.75, 0.98]}, base)
    search = {f"a{a}/p{int(probe)}": sim.Rule("planned", a, probe)
              for a, probe in product(cfg["advance_options"], (False, True))}
    results = {}
    for profile, layout in product(("shared", "broken"), ("elastic", "proof_only")):
        batches = tuple(synthetic(cfg, base, profile))
        arms = results[f"{profile}/{layout}"] = {}
        rules = controls(cfg) | search | {"adaptive_queue": controls(cfg)["planned_queue"]}
        for name, rule in rules.items():
            totals = summarize(rollout(engine, batches, cfg["layouts"][layout], rule, cfg,
                                       adaptive=name.startswith("adaptive_")))
            arms[name] = [totals[k] for k in ("objective", "probes", "moved", "verified")]
    return results


def ask(cfg, client, replies, label, prompt):
    if label not in replies:
        if client is None:
            raise ValueError(f"Missing archived queue-policy response {label}")
        response = client.complete(prompt, f"vintage-feedback-queue/{label}", limit=120)
        replies[label] = dict(prompt=prompt, response=response)
        files.save(RESPONSES, replies)
        print(f"Archived queue-policy response {label}", flush=True)
    if replies[label]["prompt"] != prompt:
        raise ValueError("The archived response belongs to a different queue problem")
    raw = (replies[label]["response"]["text"] or "").strip()
    if raw.startswith("\x60\x60\x60json\n") and raw.endswith("\x60\x60\x60"):
        raw = raw[8:-3].strip()
    try:
        program = json.loads(raw)
        parse(program, cfg)
        return program
    except (ValueError, TypeError):
        return None


def freeze(cfg, client=None):
    saved = files.load(RESPONSES) if RESPONSES.exists() else {}
    prompt = (
        "Choose scheduling parameters for a queue of six mandatory financial evidence tasks. "
        "All public due slots and whether a task exports its purchase log are known. "
        "A fitted Bayesian planner can schedule an evidence-rich task early, then update the remaining tasks "
        "with the certified log. It always preserves every deadline and every ordinary task acquisition cap. "
        "advance (1,2,5) is how many queued tasks can be overtaken in a single dispatch. "
        "With allow_probe=true, the planner may buy a single probe for 1 unit for a stamp or 4 for a quote. "
        "The probe may provide useful feedback when ordinary log signals are unavailable. "
        "Some batches have strong shared scope changes; some task faults are unrelated. "
        "Minimize all purchase fees plus 18 per unresolved task. Return only JSON with advance and allow_probe."
    )
    initial = ask(cfg, client, saved, "initial", prompt)
    dev = develop(cfg, files.load(prior.PARENT.PROTOCOL))
    payload = {p: {n: v[:3] for n, v in a.items() if n.startswith("a") or n == "planned_fifo"}
               for p, a in dev.items()}
    repair = ask(cfg, client, saved, "repair", prompt + " Synthetic evaluation only. Each vector is "
                 "[total cost, probes, moved jobs]. " + json.dumps(payload, separators=(",", ":"), sort_keys=True))
    best = min(product(cfg["advance_options"], (False, True)),
               key=lambda x: (sum(arms[f"a{x[0]}/p{int(x[1])}"][0] for arms in dev.values()), x))
    fit = dict(registration=registration(cfg), development=dev,
               parsed=dict(initial=initial is not None, repair=repair is not None),
               programs={"deepseek_initial": initial or cfg["reference"],
                         "deepseek_repaired": repair or initial or cfg["reference"],
                         "synthetic_selection": dict(advance=best[0], allow_probe=best[1])},
               transcript=files.sha(RESPONSES.read_bytes()))
    record(FIT, fit)
    return fit


def download(cfg):
    if files.load(FIT)["registration"] != registration(cfg):
        raise ValueError("Freeze the queue policies before acquiring new workbooks")
    with ThreadPoolExecutor(max_workers=2) as pool:
        assets = dict(pool.map(archive.philly.acquire, cfg["receivers"].items()))
    record(MANIFEST, dict(fit=files.sha(FIT.read_bytes()), assets=assets))
    print(f"Pinned {len(assets)} held task-ordering workbooks", flush=True)


def archived_batches(cfg, base, books, editions, profile):
    low, high = cfg["switch_releases"]
    revision = Decimal(base["minimum_revision_points"])
    codes = sorted(books)
    offsets = (Decimal("0.12"), Decimal("0"), Decimal("-0.12"))
    for release in range(1, len(editions)):
        rng = Random(cfg["seed"] + release)
        windows, references = {}, {}
        for code in codes:
            new, late, old = (books[code][max(0, release - j)].series[code] for j in range(3))
            windows[code] = new, late, old
            targets = sorted(new.keys() & late.keys() & old.keys())[-12:]
            references[code] = iter(rng.sample(targets, len(targets)))
        common = profile == "coordinated" and low <= release <= high
        spread = {(release * 5) % 6, (release * 5 + 2) % 6}
        if release in (1, len(editions) - 1):
            spread.add((release * 5 + 4) % 6)

        def receipt(code, age, j, revoke):
            reference = next(references[code])
            new, *old = windows[code]
            cached, current = old[age][reference].value, new[reference].value
            floor = cached + offsets[(j + release) % len(offsets)]
            changed = abs(current - cached) > revision or revoke
            return cached >= floor, sim.evidence.MATCH if not changed else (
                sim.evidence.YES if current >= floor else sim.evidence.NO
            )

        tasks, worlds = [], []
        for j, width in enumerate(cfg["widths"]):
            revoke = common or (profile == "dispersed" and j in spread)
            menu = [(code, age) for code in codes for age in range(width // len(codes))]
            rows = [receipt(code, age, j + i, revoke) for i, (code, age) in enumerate(menu)]
            cached, world = zip(*rows, strict=True)
            tasks.append(shape(j, cached, [age for _, age in menu], release, base))
            worlds.append(world)
        age = release % 2
        cached, observed = receipt(codes[age], age, 7, common or (profile == "dispersed" and release % 3 == 0))
        yield Batch(tuple(tasks), tuple(worlds), (cached, age, observed), editions[release])


def sec_batches(cfg, base):
    panels = defaultdict(dict)
    with gzip.open(ROOT / cfg["sec_input"], "rt") as stream:
        for row in map(json.loads, stream):
            if (
                "metric" in row and row["delay_days"] == 0 and row["filed"] == row["cutoff"]
                and row["filed"] >= cfg["sec_min_date"] and row["prior_support"] and row["fresh_support"]
            ):
                identity = row["frequency"], row["period"], row["metric"]
                panels[row["issuer"], row["filed"], row["accession"]][identity] = row
    selected = Counter()
    width_sum = sum(cfg["sec_widths"])
    for (issuer, filed, accession), rows in sorted(panels.items(), reverse=True):
        if len(rows) <= width_sum or selected[issuer] >= cfg["sec_batches_per_issuer"]:
            continue
        selected[issuer] += 1
        rng = Random(f"{cfg['seed']}/{accession}")
        positions = rng.sample(sorted(rows), width_sum + 1)

        def receipt(position, offset):
            row = rows[position]
            cached, current = row["prior"], row["fresh"]
            floor = Decimal(cached) + max(1, abs(cached)) * Decimal(offset) / 500
            age = int(row["frequency"] == "annual")
            stable = row["prior_support"] == row["fresh_support"]
            if stable and cached != current:
                raise ValueError("A fixed EDGAR receipt has two different authoritative values")
            observed = sim.evidence.MATCH if stable else sim.evidence.YES if current >= floor else sim.evidence.NO
            return cached >= floor, age, observed

        tasks, worlds, index = [], [], 0
        for j, width in enumerate(cfg["sec_widths"]):
            chunk = [receipt(positions[i], (i + j) % 3 - 1) for i in range(index, index + width)]
            cached, risk, world = zip(*chunk, strict=True)
            tasks.append(shape(j, cached, risk, selected[issuer], base))
            worlds.append(world)
            index += width
        yield Batch(tuple(tasks), tuple(worlds), receipt(positions[-1], 0), f"{issuer}/{filed}/{accession}")


def panel(cfg, fit):
    manifest = files.load(MANIFEST)
    if manifest["fit"] != files.sha(FIT.read_bytes()) or set(manifest["assets"]) != set(cfg["receivers"]):
        raise ValueError("The archive receiver does not match the queue freeze")
    base = files.load(prior.PARENT.PROTOCOL)
    parameters = cfg | {"stationary_stress": 0.42, "mode_retention": 1.0,
                        "palette": [0.02, 0.25, 0.5, 0.75, 0.98]}
    general, fine = prior.controller(parameters, base), prior.controller(parameters, base, fine=True)
    vintages = files.load(prior.PARENT.parent.prior.prior.PROTOCOL)["receiver_vintages"]
    books = archive.editions(manifest["assets"], vintages)
    data = {name: tuple(archived_batches(cfg, base, books, vintages, name)) for name in cfg["macro_profiles"]}
    data["edgar"] = tuple(sec_batches(cfg, base))
    rules = controls(cfg)
    for name, program in fit["programs"].items():
        rule = parse(program, cfg)
        rules[name] = rule
        rules[f"{name}_fifo"] = replace(rule, advance=0)
    rules["adaptive_queue"] = rules["planned_queue"]
    rules["adaptive_fifo"] = rules["planned_fifo"]
    rules["fine_queue"] = rules["planned_queue"]
    rules["fine_fifo"] = rules["planned_fifo"]
    profiles, traces = {}, {}
    for (name, batches), (layout, restrictions) in product(data.items(), cfg["layouts"].items()):
        key = f"{name}/{layout}"
        profiles[key], traces[key] = {}, {}
        for arm, rule in rules.items():
            engine = fine if arm.startswith("fine_") else general
            records = rollout(engine, batches, restrictions, rule, cfg, adaptive=arm.startswith("adaptive_"))
            profiles[key][arm] = dict(total=summarize(records), per_batch=[summarize([b]) for b in records])
            traces[key][arm] = records
    billing = {k: cost(row["response"]["usage"]["prompt_tokens"], row["response"]["usage"]["completion_tokens"], FLASH)
               for k, row in files.load(RESPONSES).items()}
    counts = {name: len(rows) for name, rows in data.items()}
    return dict(profiles=profiles, counts=counts, fit=fit, api_rmb=billing), traces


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
        assets = tuple(archive.philly.archive.RAW / item["file"] for item in files.load(MANIFEST)["assets"].values())
        paths = (FIT, RESPONSES, MANIFEST, SUMMARY, TRACE, *assets, *(ROOT / p for p in registration(cfg)))
        signatures = {str(p.relative_to(ROOT)): files.sha(p.read_bytes()) for p in paths}
        if args.record:
            record(SEAL, signatures)
        elif signatures != files.load(SEAL):
            raise ValueError("Queue replay differs from the pinned result")
        cases = sum(r["planned_fifo"]["total"]["jobs"] for r in result["profiles"].values())
        print(f"Verified {cases} task dispatches through the paired queues", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group()
    for flag in ("live", "fit", "download", "record"):
        options.add_argument(f"--{flag}", action="store_true")
    run(parser.parse_args())
