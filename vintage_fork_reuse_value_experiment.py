"""Freeze workload-aware queries before testing them on unpublished-to-the-planner archives."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from decimal import Decimal
import json
from itertools import pairwise, product
from random import Random

from campus_api import Campus, FLASH, cost
import vintage_fork_active_probes as study
import vintage_fork_reuse_value as value


ROOT, files, probe, policy = study.ROOT, study.files, study.probe, study.policy
PROTOCOL = study.PROTOCOL.with_name("vintage_fork_reuse_value_protocol.json")
MANIFEST = study.MANIFEST.with_name("vintage_fork_reuse_value_sources.json")
FIT = study.FIT.with_name("vintage_fork_reuse_value_fit.json")
RESPONSES = study.RESPONSES.with_name("vintage_fork_reuse_value_responses.json")
SUMMARY = study.SUMMARY.with_name("vintage_fork_reuse_value_summary.json")
OUT = study.OUT.with_name("vintage_fork_reuse_value_receipts.json.gz")
SEAL = study.SEAL.with_name("vintage_fork_reuse_value_sha256.json")
record = study.first.study.valuation.interventions.scope.recorded


def registration():
    paths = (PROTOCOL, study.SEAL, *(ROOT / name for name in ("vintage_fork_reuse_value.py",
             "vintage_fork_reuse_value_experiment.py", "vintage_fork_partial_probe.py",
             "vintage_fork_probe_policy.py", "vintage_fork_receipt_policy.py")))
    return {str(p.relative_to(ROOT)): files.sha(p.read_bytes()) for p in paths}


def model_selector(client, replies, name, rows, cfg):
    def choose(worlds, options, history, anchors, budget, survivor_mask):
        ready = [p.describes(anchors) for p in options]
        prompt = (
            "Select the next paid evidence for a deployable financial receipt-cache policy, or stop. "
            "Maximize forecast savings from safe reuse of receipts across pairs of clients, minus diagnostic cost. "
            "The budget is a cap and savings are measured relative to buying a new receipt every time. Each pair starts with its own fresh cache. "
            "Any changed field that could still belong to the true notice scope blocks reuse. The scope bit is an OR across the tested changed fields. "
            "A zero implies that none of them matters. A timing bit tells whether the amendment is already delivered by the given arrival. "
            "Unknown or delayed timing requires a paid conditional validation. Joint tests return scope bit then timing bit. "
            "The hidden fields are independent fair bits and each channel's delay is uniformly 0, 1, or 2. "
            "The stable-version fraction applies to all pairs. A probe can be worthwhile if another probe is later bought within the budget. "
            "Return only one JSON object with the requested id or the id STOP. "
            + json.dumps(dict(fee=cfg["fee"], stable_fraction=cfg["forecast_stable_fraction"], budget_remaining=budget,
                              pairs=[r.describes() for r in rows], paid=history, available=ready), separators=(",", ":"))
        )
        slot = f"{name}/{len(history):02d}"
        if slot not in replies:
            if client is None:
                raise ValueError(f"Missing workload acquisition model response {slot}")
            replies[slot] = dict(prompt=prompt, response=client.complete(prompt, f"vintage-fork-reuse-value/{slot}", limit=120))
            files.save(RESPONSES, replies)
            print(f"Archived workload acquisition {slot}", flush=True)
        row = replies[slot]
        if row["prompt"] != prompt:
            raise ValueError("The archived model response used a different request forecast or paid history")
        result = study.model_choice(row["response"]["text"], {"STOP", *(p.name for p in options)})
        return (None if result in (None, "STOP") else result), result is None
    return choose


def freeze(cfg, client=None):
    replies = files.load(RESPONSES) if RESPONSES.exists() else {}
    tests = probe.catalog(cfg["fee"]["joint_probe"])
    belief = probe.Belief(tests)
    cases = {}
    for name, case in cfg["cases"].items():
        world = study.registered_world(case)
        rows = tuple(value.PairDemand(*row) for row in cfg["public_profiles"][case["profile"]])
        forecast = value.Forecast(belief, tests, rows, cfg["forecast_stable_fraction"], cfg["fee"]["quote"], cfg["fee"]["stamp"])
        budget = cfg["partial_budget"]
        tests_and_caps = {
            "no_purchase": (value.fixed_selector(()), budget),
            "fixed_pair": (value.fixed_selector(("N34",)), budget),
            "public_entropy": (value.entropy_selector(belief), budget),
            "myopic_value": (value.forecast_selector(forecast, 1), budget),
            "lookahead_value": (value.forecast_selector(forecast, 2), budget),
            "full_identification": (value.entropy_selector(belief), cfg["full_budget"]),
        }
        if name in cfg["model_cases"]:
            tests_and_caps["deepseek"] = (model_selector(client, replies, name, rows, cfg), budget)
        result = {}
        for label, (chooser, cap) in tests_and_caps.items():
            result[label] = value.acquire(world, tests, belief, cap, forecast, chooser, cap)
        paid = result["lookahead_value"]["cost"]
        result["spend_matched_entropy"] = value.acquire(world, tests, belief, paid, forecast, value.entropy_selector(belief), paid)
        if result["full_identification"]["remaining_patches"] != 1:
            raise ValueError("The registered full-budget reference did not identify the policy")
        result["oracle_policy"] = dict(cost=0, patch=world.deployment(), trace=[])
        result["unsafe_reuse_control"] = dict(cost=0, patch=probe.World((0, 0), (0, 0)).deployment(), trace=[])
        cases[name] = result
    done = dict(registration=registration(), acquisition=cases, transcript=files.sha(RESPONSES.read_bytes()))
    record(FIT, done)
    return done


def download(cfg):
    if files.load(FIT)["registration"] != registration():
        raise ValueError("Freeze the acquisition policies before downloading the held archives")
    with ThreadPoolExecutor(max_workers=2) as workers:
        assets = dict(workers.map(study.first.study.philly.acquire, cfg["receiver_workbooks"].items()))
    record(MANIFEST, dict(fit=files.sha(FIT.read_bytes()), assets=assets))
    print(f"Pinned {len(assets)} held nominal-consumption workbooks", flush=True)


@dataclass(frozen=True)
class QuoteVisit(policy.Visit):
    registered_scope: tuple = ()

    def scope(self):
        return self.registered_scope


def segments(code, editions, limit):
    for earlier, later in pairwise(editions):
        left, right = earlier.series[code], later.series[code]
        for period in sorted(left.keys() & right.keys())[-limit:]:
            yield earlier.release, later.release, period, left[period], right[period]


def demand_rows(cfg, case, layout):
    rows = tuple(value.PairDemand(*row) for row in cfg["public_profiles"][case["profile"]])
    if layout == "half_volume":
        return tuple(replace(row, count=row.count // 2) for row in rows)
    if layout == "rotated_notice":
        return tuple(replace(row, notice=1 - row.notice, channel=1 - row.channel) for row in rows)
    return rows


def client_pair(code, i, demand, segment, world, materiality):
    earlier, later, period, before, after = segment
    notice = probe.KINDS[demand.notice]
    channel = probe.DELIVERIES[demand.channel]
    first = (code, earlier, 0, f"{period}/original", f"client/{i}/original")
    second = tuple(new if demand.changed & (1 << j) else old for j, (old, new) in enumerate(zip(
        first, (f"{code}/alternate", later, 1, f"{period}/later", f"client/{i}/later"), strict=True)))
    scope_mask = world.scopes[demand.notice]
    a, b = [tuple(v for j, v in enumerate(fields) if scope_mask & (1 << j)) for fields in (first, second)]
    revised = int(abs(after.value - before.value) > materiality)
    observed = revised if world.delays[demand.channel] == 0 else 0
    initial = QuoteVisit(notice, *first, channel, 0, 0, 1, 12, (notice, *a))
    successor = QuoteVisit(notice, *second, channel, observed, revised,
                           int(after.value >= before.value) if revised else 1, 12, (notice, *b))
    example = dict(period=period, releases=[earlier, later], workbook_cells=[before.location, after.location],
                   growth_points=[str(before.value), str(after.value)], demand=asdict(demand), revised=bool(revised))
    return (initial, successor), example


def replay(cfg, fit):
    from collections import Counter

    sources = files.load(MANIFEST)
    if sources["fit"] != files.sha(FIT.read_bytes()) or set(sources["assets"]) != set(cfg["receiver_workbooks"]):
        raise ValueError("Held archives are detached from the frozen workload acquisition")
    books = study.first.study.editions(sources["assets"], cfg["receiver_vintages"])
    gross, archive_log = {}, {}
    for code, editions in books.items():
        quotes = tuple(segments(code, editions, cfg["retained_periods_per_edition_pair"]))
        if len(quotes) < max(sum(row[3] for row in profile) for profile in cfg["public_profiles"].values()):
            raise ValueError("The source cannot supply distinct archived revisions for the planned demand")
        for (name, case), seed, layout in product(cfg["cases"].items(), cfg["receiver_seeds"], cfg["layouts"]):
            world = study.registered_world(case)
            threshold = Decimal(cfg["strict_revision_threshold_points"] if layout == "strict_revision"
                                else cfg["revision_threshold_points"])
            demands = [d for d in demand_rows(cfg, case, layout) for _ in range(d.count)]
            selected = Random(f"{code}/{seed}").sample(quotes, len(quotes))
            pairs = [client_pair(code, i, d, selected[i], world, threshold) for i, d in enumerate(demands)]
            methods = fit["acquisition"][name]
            key = f"{name}/{layout}/{code}/{seed}"
            gross[key] = {}
            archive_log[key] = [description for _, description in pairs]
            for label, arm in methods.items():
                tally = Counter()
                for visits, _ in pairs:
                    summary, _ = policy.apply(visits, arm["patch"], cfg["fee"]["quote"], cfg["fee"]["stamp"])
                    tally.update(summary)
                if label != "unsafe_reuse_control" and any(tally[x] for x in ("wrong_scope", "stale", "wrong_bit", "harm_vs_fresh")):
                    raise ValueError(f"Unsafe action in a conservatively certified policy {key}/{label}")
                gross[key][label] = dict(tally) | dict(diagnosis_cost=arm["cost"], net=tally["saved_vs_fresh"] - arm["cost"],
                                                       pairs=len(pairs), revised_pairs=sum(int(v[1].revision) for v, _ in pairs))
    fees = {key: cost(row["response"]["usage"]["prompt_tokens"], row["response"]["usage"]["completion_tokens"], FLASH)
            for key, row in files.load(RESPONSES).items()}
    return dict(deployment=gross, acquisition=fit["acquisition"], api_rmb=fees), archive_log


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    for mode in ("live", "fit", "download", "record"):
        modes.add_argument(f"--{mode}", action="store_true")
    args = parser.parse_args()
    cfg = files.load(PROTOCOL)
    if args.live or args.fit:
        freeze(cfg, Campus(FLASH) if args.live else None)
        print("Workload-aware acquisitions frozen", flush=True)
    elif args.download:
        download(cfg)
    else:
        summary, archive_log = replay(cfg, freeze(cfg))
        record(SUMMARY, summary)
        record(OUT, archive_log)
        assets = tuple(study.first.study.philly.archive.RAW / d["file"] for d in files.load(MANIFEST)["assets"].values())
        paths = (SUMMARY, OUT, FIT, RESPONSES, MANIFEST, *assets, *(ROOT / k for k in registration()))
        signature = {str(p.relative_to(ROOT)): files.sha(p.read_bytes()) for p in paths}
        if args.record:
            record(SEAL, signature)
        elif signature != files.load(SEAL):
            raise ValueError("The workload experiment did not reproduce its frozen result")
        print(f"Replayed {len(summary['deployment'])} receiver deployments", flush=True)
