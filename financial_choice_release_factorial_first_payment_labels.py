"""Compare legal first paid probes with waiting for one more round at the same state."""

import argparse
from collections import Counter, defaultdict

from financial_choice_release_factorial_bench import LIMIT, ROOT, billing, commitment, encode, save_or_check, transfer_fixtures
from financial_choice_release_factorial_notice_oracle import solve
from financial_choice_release_factorial_notice_transfer import ARM, AT, NEUTRAL, OUT as MATRIX, WAIT, domain

OUT = ROOT / "financial_choice_release_factorial_transfer_first_payment_labels.json"
PARTS = ROOT / "financial_choice_release_factorial_transfer_first_payment_labels_parts"
BRIDGE = ROOT / "financial_choice_release_factorial_transfer_bridge_payment_labels.json"
BRIDGE_PARTS = ROOT / "financial_choice_release_factorial_transfer_bridge_payment_labels_parts"
KEYS = ("layout", "seed", "fee", "scope", "reuse", "entry_credit")


def label(case, worlds, *, bridge=False):
    prefix = worlds[0]["decisions"][WAIT][:AT]
    if any(row["decisions"][WAIT][:AT] != prefix for row in worlds):
        raise ValueError("The first-payment labels require an indistinguishable waiting prefix")
    exact = solve(case, worlds, waiting_prefix=prefix, pre_release_limit=1 if bridge else LIMIT)
    independent = sum(row["hindsight"]["shared"]["net"] for row in worlds)
    separate_wait = sum(row["wait_bound"] for row in worlds)
    paid_wait = sum(row["summary"][WAIT]["net"] for row in worlds)
    anticipate = sum(row["summary"][ARM]["net"] for row in worlds)
    if (not paid_wait <= exact["wait"] <= separate_wait <= independent
            or not exact["wait"] <= exact["adapt"] <= independent or (not bridge and anticipate > exact["adapt"])):
        raise ValueError("The training labels escaped their executable or clairvoyant bound")
    for choice in exact["first_actions"]:
        values = choice["values"]
        probes = [value for name, value in values.items() if name != "wait"]
        choice["buy_now_gain"] = max(probes) - values["wait"] if probes else None
    opens = {arm: sum(bool(row["receipts"][arm]) and row["receipts"][arm][0][0] == 0 for row in worlds)
             for arm in (NEUTRAL, ARM)}
    return {**dict(zip(KEYS, (worlds[0][key] for key in KEYS), strict=True)), "domain": domain(worlds[0]),
            "worlds": [row["id"] for row in worlds], "opened": opens, **exact}


def run(cases, matrix, *, layout=None, assemble=False, record=False, bridge=False):
    groups = defaultdict(list)
    for row in matrix["rows"]:
        groups[tuple(row[key] for key in KEYS)].append(row)
    names = sorted({key[0] for key in groups})
    if layout:
        if layout not in names:
            raise ValueError("Layout is absent from the frozen timing matrix")
        names = [layout]
    source = commitment(matrix)
    directory = BRIDGE_PARTS if bridge else PARTS
    output = []
    for name in names:
        contexts = [worlds for key, worlds in groups.items() if key[0] == name]
        ids = [[row["id"] for row in worlds] for worlds in contexts]
        path = directory / f"{name}.json"
        metadata = {"matrix": source, "selection": commitment(ids)}
        if bridge:
            metadata["pre_release_limit"] = 1
        if assemble or (record and path.exists()):
            saved = billing.load(path)
        else:
            saved = {**metadata, "rows": [label(cases[name], worlds, bridge=bridge) for worlds in contexts]}
            if record:
                directory.mkdir(exist_ok=True)
            save_or_check(path, saved, record)
        if [row["worlds"] for row in saved["rows"]] != ids or any(saved.get(k) != v for k, v in metadata.items()):
            raise ValueError("The label checkpoint does not match the frozen contexts")
        output.extend(saved["rows"])
    totals = defaultdict(Counter)
    for row in output:
        gain = row["first_actions"][0]["buy_now_gain"] or 0
        for key in ("all", row["domain"], f"seed-{row['seed']}", f"fee-{row['fee']}"):
            totals[key].update(groups=1, worlds=len(row["worlds"]), positive_at_open=gain > 0,
                               both_missed_at_open=gain > 0 and not any(row["opened"].values()),
                               value_at_open=max(0, gain), value_of_early_purchase=row["adapt"] - row["wait"])
            for turn in row["first_actions"]:
                totals[key].update({f"positive_round_{turn['round']}": (turn["buy_now_gain"] or 0) > 0})
    result = {"matrix": source, "summary": totals, "scopes": sum(len(row["worlds"]) for row in output), "rows": output}
    if bridge:
        result["pre_release_limit"] = 1
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--layout")
    modes.add_argument("--assemble", action="store_true")
    parser.add_argument("--bridge", action="store_true")
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    result = run(transfer_fixtures(), billing.load(MATRIX), layout=args.layout, assemble=args.assemble, record=args.record,
                 bridge=args.bridge)
    if args.assemble:
        save_or_check(BRIDGE if args.bridge else OUT, result, args.record)
    print(encode(result["summary"]["all"]))
