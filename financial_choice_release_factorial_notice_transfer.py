"""Cross the scheduled-disclosure policies with both frozen seeds and receipt prices."""

import argparse
from collections import Counter, defaultdict

from financial_choice_release_factorial_anticipation import (
    ARM, AT, CROSS_OUT as ORIGINAL_CROSS_FORECAST, OUT as ORIGINAL_FILING_FORECAST, check_blindness,
)
from financial_choice_release_factorial_bench import (
    BALANCED_OUT, LIMIT, PRICES, ROOT, TRANSFER, TRANSFER_JOINT, TRANSFER_MANIFEST, TRANSFER_SEEDS, WINDOW,
    billing, commitment, encode, hindsight, save_or_check, transfer_fixtures,
)
from financial_choice_release_factorial_notice import (
    CROSS_FAMILY as ORIGINAL_CROSS_TIMING, EARLY, OUT as ORIGINAL_FILING_TIMING, acquisition,
    cross_family_reference, simulate,
)

OUT = ROOT / "financial_choice_release_factorial_transfer_notice_matrix.json"
PARTS = ROOT / "financial_choice_release_factorial_transfer_notice_matrix_parts"
NEUTRAL = f"notice-{AT}-neutral"
WAIT = f"notice-{AT}-wait"
ARMS = (EARLY, NEUTRAL, WAIT, ARM)
INTERVENTIONS = ((EARLY, 0, "neutral"), (NEUTRAL, AT, "neutral"), (WAIT, AT, "wait"), (ARM, AT, "anticipate"))
DESCRIPTORS = ("id", "layout", "family", "scope", "seed", "fee", "rule", "depth", "reuse", "response_calendar")
ORIGINAL = (TRANSFER_SEEDS[-1], PRICES[-1])


def domain(row):
    return "filing" if row["family"].startswith("filing-") else row["family"]


def cached_baselines(cases, cards):
    joint = billing.load(TRANSFER_JOINT)
    if commitment(cards) != joint["notes"]:
        raise ValueError("The frozen outcomes used a different note extraction")
    combined = {}
    for timing_file, forecast_file, source in (
        (ORIGINAL_FILING_TIMING, ORIGINAL_FILING_FORECAST, joint),
        (ORIGINAL_CROSS_TIMING, ORIGINAL_CROSS_FORECAST, cross_family_reference(cases)),
    ):
        timing, forecast = billing.load(timing_file), billing.load(forecast_file)
        if timing["joint"] != commitment(source) or forecast["notice"] != commitment(timing):
            raise ValueError("The frozen transfer outcomes are not from the same tasks")
        predictions = {row["id"]: row for row in forecast["rows"]}
        if set(predictions) != {row["id"] for row in timing["rows"]}:
            raise ValueError("The frozen arms lack a matched timing outcome")
        for row in timing["rows"]:
            fields = {key: row[key] | predictions[row["id"]][key] for key in ("summary", "receipts", "decisions")}
            combined[row["id"]] = {**row, **fields}
    return combined


def bounded_wait(case, task, replay):
    allowed = tuple(step for step in WINDOW if step >= AT)
    bound = hindsight(case, task, replay["entry_credit"], ("shared",), purchase_turns=allowed)["shared"]["net"]
    if (not task["hindsight"]["no-audit"]["net"] <= bound <= task["hindsight"]["shared"]["net"]
            or replay["summary"][WAIT]["net"] > bound or any(step < AT for step, _, _ in replay["receipts"][WAIT])):
        raise ValueError("The waiting arm escaped its allowed procurement window")
    return bound


def compact(task, replay, bound):
    labels = (*ARMS, *(f"{arm}-passive" for arm in ARMS))
    if any(key in replay and replay[key] != task[key] for key in DESCRIPTORS if key != "response_calendar"):
        raise ValueError("A matched arm belongs to a different task")
    if replay["entry_credit"] != task["entry_credit"]:
        raise ValueError("The transfer replay changed starting certified coverage")
    return {**{key: task[key] for key in DESCRIPTORS}, "entry_credit": task["entry_credit"],
            "hindsight": task["hindsight"], "wait_bound": bound,
            **{key: {arm: replay[key][arm] for arm in labels} for key in ("summary", "receipts", "decisions")}}


def summarize(rows):
    totals = defaultdict(Counter)
    for row in rows:
        cell = f"seed-{row['seed']}/fee-{row['fee']}"
        for key in (cell, f"{cell}/{domain(row)}", f"{cell}/depth-{row['depth']}"):
            totals[f"{key}/hindsight"].update(scopes=1, wait_loss=row["hindsight"]["shared"]["net"] - row["wait_bound"])
            for arm in ARMS:
                paid = row["receipts"][arm]
                actual = row["summary"][arm]
                before = sum(step < AT for step, _, _ in paid)
                totals[f"{key}/{arm}"].update(scopes=1, net=actual["net"], audits=len(paid),
                                               before_round_3=before, pairs=len(paid) == LIMIT,
                                               across_release=0 < before < len(paid), pairs_before_release=before == LIMIT,
                                               acquisition=acquisition(row, arm),
                                               net_vs_wait=actual["net"] - row["summary"][WAIT]["net"])
    return totals


def panel(cases, manifest, reference, cards, *, layout=None, seed=None, price=None, assemble=False, record=False):
    if reference["manifest"] != commitment(manifest):
        raise ValueError("The transfer reference belongs to a different benchmark manifest")
    frozen = {row["id"]: row for row in manifest["rows"]}
    indexed = {row["id"]: row for row in reference["rows"]}
    if set(indexed) != set(frozen) or any(any(frozen[uid][key] != task[key] for key in DESCRIPTORS)
                                           for uid, task in indexed.items()):
        raise ValueError("The transfer reference does not reconstruct the declared factorial")
    originals = cached_baselines(cases, cards)
    protocol = {"manifest": reference["manifest"], "notes": commitment(cards), "arms": list(ARMS), "arrival": AT}
    rows = []
    names = [layout] if layout else sorted(cases)
    seeds = [seed] if seed is not None else TRANSFER_SEEDS
    for name in names:
        for start in seeds:
            tasks = sorted((task for task in indexed.values() if task["layout"] == name and task["seed"] == start),
                           key=lambda task: (task["fee"], task["scope"], task["reuse"], task["rule"]))
            if not tasks:
                raise ValueError("The requested layout and seed are absent from the frozen matrix")
            if price is not None:
                tasks = [task for task in tasks if task["fee"] == price]
            ids = [task["id"] for task in tasks]
            part = f"{name}-{start}"
            path = PARTS / f"{part}.json"
            if price is not None:
                path = PARTS / f"{part}-fee-{price}.json"
            metadata = {**protocol, "selection": commitment(ids)}
            if path.exists() and (assemble or record):
                shard = billing.load(path)
            elif assemble:
                shard = {**metadata, "rows": []}
                for fee in PRICES:
                    shard_file = PARTS / f"{part}-fee-{fee}.json"
                    if not shard_file.exists() and (start, fee) == ORIGINAL:
                        original = [originals[task["id"]] for task in tasks if task["fee"] == fee]
                        shard["rows"].extend(compact(indexed[row["id"]], row, row["wait_bounds"][str(AT)]) for row in original)
                        continue
                    piece = billing.load(shard_file)
                    price_ids = [task["id"] for task in tasks if task["fee"] == fee]
                    if (any(piece.get(k) != v for k, v in protocol.items())
                            or piece["selection"] != commitment(price_ids)
                            or [row["id"] for row in piece["rows"]] != price_ids):
                        raise ValueError("The price checkpoint is incomplete or belongs to a different protocol")
                    shard["rows"].extend(piece["rows"])
            else:
                shard = {**metadata, "rows": []}
                for fee in PRICES:
                    bank = {}
                    for task in (row for row in tasks if row["fee"] == fee):
                        if (task["seed"], fee) == ORIGINAL:
                            replay = originals[task["id"]]
                            bound = replay["wait_bounds"][str(AT)]
                        else:
                            replay = simulate(cases[name], task, task, cards, bank, interventions=INTERVENTIONS)
                            bound = bounded_wait(cases[name], task, replay)
                        shard["rows"].append(compact(task, replay, bound))
                if record:
                    PARTS.mkdir(exist_ok=True)
                save_or_check(path, shard, record)
            if [row["id"] for row in shard["rows"]] != ids or any(shard.get(k) != v for k, v in metadata.items()):
                raise ValueError("A transfer checkpoint is incomplete or belongs to a different protocol")
            check_blindness(shard["rows"])
            rows.extend(shard["rows"])
    return {**protocol, "selection": commitment([row["id"] for row in rows]), "scopes": len(rows),
            "summary": summarize(rows), "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--layout")
    modes.add_argument("--assemble", action="store_true")
    parser.add_argument("--seed", type=int, choices=TRANSFER_SEEDS)
    parser.add_argument("--fee", type=int, choices=PRICES)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    if args.assemble and (args.seed is not None or args.fee is not None):
        parser.error("Assembly covers both frozen seeds and prices")
    result = panel(transfer_fixtures(), billing.load(TRANSFER_MANIFEST), billing.load(TRANSFER),
                   billing.load(BALANCED_OUT)["cards"], layout=args.layout, seed=args.seed, price=args.fee,
                   assemble=args.assemble, record=args.record)
    if args.assemble:
        save_or_check(OUT, result, args.record)
    print(encode({"scopes": result["scopes"], "selection": result["selection"]}))
