"""A non-anticipating decision tree for unknown notice delivery on matched quote paths."""

import argparse
from collections import Counter, defaultdict

from financial_choice_release_factorial_bench import PRICES, ROOT, TRANSFER_SEEDS, billing, commitment, encode, save_or_check, transfer_fixtures
from financial_choice_release_factorial_notice_oracle import GROUP, solve
from financial_choice_release_factorial_notice_transfer import OUT as MATRIX, domain
from financial_choice_release_factorial_release_gate import EVAL_SEED
from financial_choice_release_factorial_uncertain_arrival import BALANCED_ARRIVAL, OUT as ONLINE, POLICIES, WAIT

OUT = ROOT / "financial_choice_release_factorial_transfer_uncertain_arrival_bound.json"
PARTS = ROOT / "financial_choice_release_factorial_transfer_uncertain_arrival_bound_parts"
DECOMPOSITION = ROOT / "financial_choice_release_factorial_transfer_uncertain_arrival_bound_decomposition.json"


def solve_arrivals(case, worlds, limit, prior=BALANCED_ARRIVAL, *, fixed_timing=False, public_wallets=False,
                   first_open_timing=False):
    paired_worlds = tuple(row for _, weight in prior for _ in range(weight) for row in worlds)
    arrivals = tuple(date for date, weight in prior for _ in range(weight) for _ in worlds)
    return solve(case, paired_worlds, arrivals=arrivals, pre_release_limit=limit, fixed_timing=fixed_timing,
                 public_wallets=public_wallets, first_open_timing=first_open_timing)


def score_group(case, worlds):
    values = solve_arrivals(case, worlds, 1)
    for key in ("wait", "adapt", "known_delivery"):
        if type(values[key]) is not int:
            raise ValueError("The outcome tree must preserve the integer ledger")
    if not values["wait"] <= values["adapt"] <= values["known_delivery"]:
        raise ValueError("Receipt options or exact delivery information reduced the optimal value")
    return {
        **{key: worlds[0][key] for key in GROUP}, "domain": domain(worlds[0]),
        "worlds": [row["id"] for row in worlds], **values,
    }


def audit_online(groups, online):
    """All executable policies obey the same information partitions as the tree."""
    rows = {row["id"]: row for row in online["rows"]}
    for group in groups:
        totals = {
            arm: sum(weight * rows[uid]["outcomes"][str(at)]["summary"][arm]["net"]
                     for at, weight in BALANCED_ARRIVAL for uid in group["worlds"])
            for arm in POLICIES
        }
        if totals[WAIT] > group["wait"] or max(totals.values()) > group["adapt"]:
            raise ValueError("An executable policy escaped the timing or coverage bound")
        group["online"] = totals


def decompose(cases, matrix, report):
    """Measure the value of knowing the date when early procurement is disabled."""
    if report["matrix"] != commitment(matrix) or report["prior"] != [list(item) for item in BALANCED_ARRIVAL]:
        raise ValueError("Timing decomposition requires the same paired notice worlds")
    tasks = {row["id"]: row for row in matrix["rows"]}
    rows, totals = [], defaultdict(Counter)
    for row in report["rows"]:
        worlds = tuple(tasks[uid] for uid in row["worlds"])
        no_early = solve_arrivals(cases[row["layout"]], worlds, 0)
        known_wait = no_early["known_delivery"]
        if not no_early["adapt"] == no_early["wait"] == row["wait"] <= known_wait <= row["known_delivery"]:
            raise ValueError("The waiting bounds disagree on the accounting or information order")
        with_purchase = row["known_delivery"] - row["adapt"]
        while_waiting = known_wait - row["wait"]
        interaction = with_purchase - while_waiting
        rows.append({"worlds": row["worlds"], "known_wait": known_wait, "timing_with_purchase": with_purchase,
                     "timing_while_waiting": while_waiting, "timing_purchase_interaction": interaction})
        for group in ("all", row["domain"], f"fee-{row['fee']}"):
            totals[group].update(groups=1, timing_with_purchase=with_purchase, timing_while_waiting=while_waiting,
                                 timing_purchase_interaction=interaction, positive_while_waiting=int(while_waiting > 0),
                                 positive_interaction=int(interaction > 0), negative_interaction=int(interaction < 0))
    return {"matrix": report["matrix"], "seed": report["seed"], "summary": totals, "rows": rows}


def panel(cases, matrix, *, layout=None, price=None, seed=EVAL_SEED, assemble=False, record=False, online=None):
    source = commitment(matrix)
    selected = [row for row in matrix["rows"] if row["seed"] == seed]
    grouped = defaultdict(list)
    for row in selected:
        grouped[tuple(row[key] for key in GROUP)].append(row)
    rows = []
    for name in ([layout] if layout else sorted(cases)):
        for fee in ([price] if price is not None else PRICES):
            groups = [worlds for key, worlds in grouped.items() if key[0] == name and key[2] == fee]
            if not groups:
                raise ValueError("Layout and price do not exist in this transfer cell")
            selection = [[world["id"] for world in worlds] for worlds in groups]
            meta = {"matrix": source, "seed": seed, "selection": commitment(selection),
                    "prior": [list(item) for item in BALANCED_ARRIVAL]}
            path = PARTS / f"{name}-seed-{seed}-fee-{fee}.json"
            if assemble or (record and path.exists()):
                shard = billing.load(path)
            else:
                shard = {**meta, "rows": [score_group(cases[name], worlds) for worlds in groups]}
                if record:
                    PARTS.mkdir(exist_ok=True)
                save_or_check(path, shard, record)
            if any(shard.get(key) != item for key, item in meta.items()) or [r["worlds"] for r in shard["rows"]] != selection:
                raise ValueError("The exact timing checkpoint belongs to another cohort")
            rows.extend(shard["rows"])
    if online is not None:
        if online["matrix"] != source or online["seed"] != seed or online["prior"] != [list(r) for r in BALANCED_ARRIVAL]:
            raise ValueError("The online timing controls belong to another experiment")
        audit_online(rows, online)
    totals = defaultdict(Counter)
    for row in rows:
        loss = row["known_delivery"] - row["adapt"]
        for key in ("all", row["domain"], f"fee-{row['fee']}"):
            totals[key].update(groups=1, wait=row["wait"], adapt=row["adapt"], known_delivery=row["known_delivery"],
                               arrival_information=loss, arrival_sensitive=loss > 0,
                               early_purchase_value=row["adapt"] - row["wait"], paid=row["pre_release_purchases"])
            totals[key].update(row.get("online", {}))
    return {"matrix": source, "seed": seed, "prior": [list(r) for r in BALANCED_ARRIVAL], "summary": totals, "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--layout")
    modes.add_argument("--assemble", action="store_true")
    modes.add_argument("--decompose", action="store_true")
    parser.add_argument("--seed", type=int, choices=TRANSFER_SEEDS, default=EVAL_SEED)
    parser.add_argument("--fee", type=int, choices=PRICES)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    if args.fee is not None and not args.layout:
        parser.error("A fee partition requires a layout")
    output, online_path, decomposition = OUT, ONLINE, DECOMPOSITION
    if args.seed != EVAL_SEED:
        output = OUT.with_name(f"{OUT.stem}_seed_{args.seed}.json")
        online_path = ONLINE.with_name(f"{ONLINE.stem}_seed_{args.seed}.json")
        decomposition = DECOMPOSITION.with_name(f"{DECOMPOSITION.stem}_seed_{args.seed}.json")
    cases, matrix = transfer_fixtures(), billing.load(MATRIX)
    if args.decompose:
        result = decompose(cases, matrix, billing.load(output))
        save_or_check(decomposition, result, args.record)
    else:
        observation = billing.load(online_path) if args.assemble else None
        result = panel(cases, matrix, layout=args.layout, seed=args.seed, price=args.fee,
                       assemble=args.assemble, record=args.record, online=observation)
        if args.assemble:
            save_or_check(output, result, args.record)
    print(encode(result["summary"]["all"]))
