"""Freeze policy edits and replay them as supplier rules drift on a continuous cache."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import json
from decimal import Decimal
from itertools import product
from random import Random

from campus_api import Campus, FLASH, cost
import vintage_fork_reuse_value_experiment as prior
import vintage_fork_receipt_epochs as sim


ROOT, files = prior.ROOT, prior.files
PROTOCOL = prior.PROTOCOL.with_name("vintage_fork_receipt_epochs_protocol.json")
FIT = prior.FIT.with_name("vintage_fork_receipt_epochs_fit.json")
MANIFEST = prior.MANIFEST.with_name("vintage_fork_receipt_epochs_sources.json")
RESPONSES = prior.RESPONSES.with_name("vintage_fork_receipt_epochs_responses.json")
SUMMARY = prior.SUMMARY.with_name("vintage_fork_receipt_epochs_summary.json")
TRACE = prior.OUT.with_name("vintage_fork_receipt_epochs_traces.json.gz")
SEAL = prior.SEAL.with_name("vintage_fork_receipt_epochs_sha256.json")
PREREGISTERED_RUNNER = FIT.with_name("vintage_fork_receipt_epochs_preregistered_runner.py")


def registration():
    paths = (PROTOCOL, prior.SEAL, *(ROOT / name for name in ("vintage_fork_receipt_epochs.py",
             "vintage_fork_receipt_epochs_experiment.py", "vintage_fork_receipt_policy.py")))
    return {str(p.relative_to(ROOT)): files.sha(p.read_bytes()) for p in paths}


def verified_fit():
    frozen = files.load(FIT)
    initial_sources = registration()
    if PREREGISTERED_RUNNER.exists():
        initial_sources["vintage_fork_receipt_epochs_experiment.py"] = files.sha(PREREGISTERED_RUNNER.read_bytes())
    if frozen["registration"] != initial_sources or frozen["transcript"] != files.sha(RESPONSES.read_bytes()):
        raise ValueError("Frozen policy provenance does not match the registered source and transcript")
    return frozen


def constants(reset, hits, audit_every=0):
    return dict.fromkeys(sim.VISIBILITY, sim.Rule(reset, hits, audit_every))


def baselines():
    return {
        "unscoped_push": constants("none", "learned_push"),
        "periodic_validation": constants("factored", "learned_push", 5),
        "scope_generation_only": constants("scope_only", "learned_push"),
        "trust_announced_generation": constants("factored", "learned_push"),
        "atomic_validation": constants("factored", "conditional"),
        "global_reset": constants("global", "conditional") | {"current": sim.Rule("global", "learned_push")},
        "factored_reset": constants("factored", "conditional") | {"current": sim.Rule("factored", "learned_push")},
    }


def observations(books, code, count):
    periods = sorted(set.intersection(*(set(s.series[code]) for s in books)))[-count:]
    if len(periods) != count:
        raise ValueError("The archive does not cover all registered recurring clients")
    return periods, [tuple(edition.series[code][period].value for period in periods) for edition in books]


def contract_tape(cfg, changes, releases):
    epoch = sim.Signals(0, (0, 0), (0, 0))
    initial = cfg["initial"]
    current = sim.Contract(tuple(initial["scopes"]), tuple(initial["late"]), epoch)
    schedule = {edition: (scopes, late) for edition, scopes, late in changes}
    for edition in range(releases):
        if edition in schedule:
            current = current.evolve(*schedule[edition])
        yield current


def generator(cfg, code, periods, values, changes, visibility, seed):
    tape = tuple(contract_tape(cfg, changes, len(values)))
    effective = list(values[0])
    revisions = [0] * len(periods)
    minimum = Decimal(cfg["materiality_growth_points"])
    # The same deterministic ordering is shared by all methods and announcement interfaces.
    rng = Random(seed)
    shapes = tuple(product(range(len(sim.KINDS)), range(len(periods)), cfg["positions"], range(len(sim.DELIVERIES))))
    for edition, (snapshot, contract) in enumerate(zip(values, tape, strict=True)):
        previous = revisions.copy()
        for i, datum in enumerate(snapshot):
            if abs(datum - effective[i]) > minimum:
                effective[i], revisions[i] = datum, edition
        announced = contract.signals
        if visibility == "late":
            announced = tape[max(0, edition - 1)].signals
        elif visibility == "purchase_only":
            announced = None
        consistent_receipts = {}
        for notice, slot, variants, channel in rng.sample(shapes, len(shapes)):
            fields = (code, periods[slot], *variants)
            mask = contract.fields[notice]
            # A contract that drops the successor field quotes the same announced default period for every request.
            data_slot = slot if mask & 2 else 0
            shown = previous[data_slot] if contract.late[channel] else revisions[data_slot]
            request = sim.Request(notice, channel, edition, fields, shown, announced)
            # The archive determines the base direction. Each relevant permission field changes the simulated tariff offer.
            parity = sum(v for i, v in enumerate(variants, 2) if mask & (1 << i)) % 2
            outcome = int(effective[data_slot] >= values[0][data_slot]) ^ parity
            receipt = sim.Receipt(sim.projection(fields, mask), contract.signals.scope_epochs[notice],
                                  revisions[data_slot], outcome)
            key = notice, receipt.scope_token, receipt.scope_epoch
            if receipt != consistent_receipts.setdefault(key, receipt):
                raise ValueError("A supplier scope yielded two distinct quotes in the same release")
            yield sim.Order(request, receipt, contract.signals, cfg["operating_fee"])


def model_json(row):
    content = (row["text"] or "").strip()
    if content.startswith("```json\n") and content.endswith("```"):
        content = content[8:-3].strip()
    try:
        return sim.parse(json.loads(content))
    except (ValueError, TypeError, AttributeError):
        return None


def policy_json(program):
    return {source: asdict(rule) for source, rule in program.items()}


def ask(replies, prompt, stage, client):
    if stage not in replies:
        if client is None:
            raise ValueError(f"Missing archived policy response {stage}")
        replies[stage] = dict(prompt=prompt, response=client.complete(prompt, f"vintage-fork-receipt-epochs/{stage}", limit=350))
        files.save(RESPONSES, replies)
        print(f"Archived supplier-epoch model experiment {stage}", flush=True)
    if replies[stage]["prompt"] != prompt:
        raise ValueError("The archived model workflow differs from the policy freeze")
    return model_json(replies[stage]["response"])


def development(cfg, policy):
    rows = {}
    for label, changes in cfg["contract_paths"].items():
        for source in sim.VISIBILITY:
            values = [(Decimal(i) / 3, Decimal(-i) / 3) for i in range(20)]
            data = tuple(generator(cfg, "developer", (1, 2), values, changes, source, 330))
            measure, _ = sim.run_stream(data, policy[source], cfg["fees"], cfg["cache_capacity_per_notice"])
            rows[f"{label}/{source}"] = {m: measure[m] for m in ("cost_saving", "wrong_scope", "broken_epoch",
                                                                 "stale", "wrong_action", "invalidated")}
    return rows


def freeze(cfg, client):
    replies = files.load(RESPONSES) if RESPONSES.exists() else {}
    prompt = (
        "Write an executable cache repair policy for a financial tool undergoing supplier rule changes. "
        "Goal in priority order: preserve exact scope, generation, quote revision and action, then minimize fees. "
        "Each ordinary purchase costs 4 and returns canonical scope identity, scope generation, and actual quote revision. "
        "A conditional checkout validates the complete receipt at one authority, paying 1 for a hit or 4 for a replacement. "
        "Learned push skips checkout on a cache hit if the delivery channel has previously proved synchronous. A fresh receipt can report new epochs. "
        "Changes to the scope dependency fields and to notification delivery lag are independent. Learned inequalities and saved receipts can be invalidated. "
        "The current interface publishes authoritative scope and clock epochs before every action. "
        "The late interface announces them one release late. The purchase_only interface only shows current epochs after a paid quote. "
        "Reset choices none (ignore epochs), global (new global epoch clears everything), scope_only (only scope evidence and cache change), "
        "or factored (scope changes clear only that notice; clock changes clear only the relevant channel's timing evidence). "
        "Hit policies conditional or learned_push. audit_every is a periodic checkout interval 0 to 20, where 0 disables extra checks. "
        "Return only a JSON object with three keys current, late, purchase_only, each mapping to reset, hits, audit_every."
    )
    initial = ask(replies, prompt, "initial", client)
    current = initial or baselines()["atomic_validation"]
    dev = development(cfg, current)
    revision = ask(replies, prompt + " The incumbent and its synthetic developer replay follow. Repair any remaining problems. "
                   + json.dumps(dict(current=policy_json(current), developer=dev), separators=(",", ":")), "repair", client)
    rules = baselines() | {"deepseek_initial": current, "deepseek_repaired": revision or current}
    frozen = dict(registration=registration(), programs={m: policy_json(p) for m, p in rules.items()}, developer=dev,
                  parsed={"initial": initial is not None, "repair": revision is not None}, transcript=files.sha(RESPONSES.read_bytes()))
    prior.record(FIT, frozen)
    return frozen


def download(cfg):
    verified_fit()
    with ThreadPoolExecutor(max_workers=2) as workers:
        assets = dict(workers.map(prior.study.first.study.philly.acquire, cfg["receiver_workbooks"].items()))
    prior.record(MANIFEST, dict(fit=files.sha(FIT.read_bytes()), assets=assets))
    print(f"Pinned {len(assets)} held contract-generation workbooks", flush=True)


def replay(cfg, frozen):
    sources = files.load(MANIFEST)
    if set(sources["assets"]) != set(cfg["receiver_workbooks"]) or sources["fit"] != files.sha(FIT.read_bytes()):
        raise ValueError("Held workbooks are detached from the frozen policy")
    books = prior.study.first.study.editions(sources["assets"], cfg["receiver_vintages"])
    methods = {name: sim.parse(p) for name, p in frozen["programs"].items()}
    summary, ledger, columns = {}, {}, None
    for code, editions in books.items():
        periods, samples = observations(editions, code, cfg["periods_per_series"])
        for (scenario, changes), source, seed in product(cfg["contract_paths"].items(), sim.VISIBILITY, cfg["seeded_days"]):
            orders = tuple(generator(cfg, code, periods, samples, changes, source, seed))
            key = f"{scenario}/{source}/{code}/{seed}"
            summary[key], ledger[key] = {}, {}
            for name, policy in methods.items():
                result, trace = sim.run_stream(orders, policy[source], cfg["fees"], cfg["cache_capacity_per_notice"])
                if name in ("factored_reset", "global_reset", "atomic_validation") and any(
                    result[k] for k in ("wrong_scope", "broken_epoch", "stale", "wrong_action")
                ):
                    raise ValueError(f"Certified baseline violated the authority on {key}/{name}")
                summary[key][name] = result
                if columns is None:
                    columns = tuple(trace[0])
                ledger[key][name] = [[row[k] for k in columns] for row in trace]
    api_fees = {stage: cost(data["response"]["usage"]["prompt_tokens"], data["response"]["usage"]["completion_tokens"], FLASH)
                for stage, data in files.load(RESPONSES).items()}
    return dict(deployment=summary, models=frozen["programs"], parsed=frozen["parsed"], api_rmb=api_fees), {
        "columns": list(columns), "deployments": ledger,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    exclusive = parser.add_mutually_exclusive_group()
    for mode in ("live", "fit", "download", "record"):
        exclusive.add_argument(f"--{mode}", action="store_true")
    args = parser.parse_args()
    cfg = files.load(PROTOCOL)
    if args.live or args.fit:
        if FIT.exists():
            verified_fit()
        else:
            freeze(cfg, Campus(FLASH) if args.live else None)
        print("Frozen validation and cache-learning policies", flush=True)
    elif args.download:
        download(cfg)
    else:
        frozen = verified_fit()
        summary, log = replay(cfg, frozen)
        prior.record(SUMMARY, summary)
        prior.record(TRACE, log)
        assets = tuple(prior.study.first.study.philly.archive.RAW / row["file"] for row in files.load(MANIFEST)["assets"].values())
        original = (PREREGISTERED_RUNNER,) if PREREGISTERED_RUNNER.exists() else ()
        paths = (FIT, RESPONSES, SUMMARY, TRACE, MANIFEST, *original, *assets, *(ROOT / k for k in registration()))
        signature = {str(p.relative_to(ROOT)): files.sha(p.read_bytes()) for p in paths}
        if args.record:
            prior.record(SEAL, signature)
        elif signature != files.load(SEAL):
            raise ValueError("Epoch replay does not match the preregistered archive proof")
        print(f"Verified {len(summary['deployment'])} continuous-cache deployments", flush=True)
