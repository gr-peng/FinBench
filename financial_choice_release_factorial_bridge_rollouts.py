"""Price early receipts using the continuation policy that will actually deploy."""

import argparse
from collections import Counter, defaultdict

from financial_choice_release_factorial_bench import BALANCED_OUT, ROOT, billing, commitment, encode, save_or_check, transfer_fixtures
from financial_choice_release_factorial_first_payment_labels import BRIDGE
from financial_choice_release_factorial_notice import simulate
from financial_choice_release_factorial_notice_transfer import AT, OUT as MATRIX, WAIT

OUT = ROOT / "financial_choice_release_factorial_transfer_bridge_rollouts.json"
PARTS = ROOT / "financial_choice_release_factorial_transfer_bridge_rollout_parts"
COMPARISON = ROOT / "financial_choice_release_factorial_transfer_bridge_teacher_comparison.json"


def forced_at(step, probe):
    def choose(state, legal):
        if state.round == step:
            if not any(history == probe for history, _, _ in legal):
                raise ValueError("The scheduled probe no longer belongs to the safe menu")
            return probe
        return None

    return choose


def collect(case, label, worlds, cards, bank):
    options = {
        (row["round"], key): int(key.removeprefix("probe-"))
        for row in label["first_actions"] for key in row["values"] if key != "wait"
    }
    names = {(step, key): f"forced-{step}-{key}" for step, key in options}
    scheduled = {names[(step, key)]: forced_at(step, probe) for (step, key), probe in options.items()}
    strategies = tuple((arm, AT, "wait") for arm in scheduled)
    values = Counter()
    base = sum(task["summary"][WAIT]["net"] for task in worlds)
    if strategies:
        for task in worlds:
            observed = simulate(case, task, task, cards, bank, interventions=strategies, paired=False,
                                first_receipt_selectors=scheduled)
            for (step, key), arm in names.items():
                receipts = observed["receipts"][arm]
                if (not receipts or receipts[0][:2] != [step, options[(step, key)]]
                        or any(t < AT for t, *_ in receipts[1:])
                        or observed["decisions"][arm][:step] != task["decisions"][WAIT][:step]):
                    raise ValueError("The counterfactual diverged before its scheduled first receipt")
                values[(step, key)] += observed["summary"][arm]["net"]

    delayed = base
    choices = []
    for row in reversed(label["first_actions"]):
        now = {key: values[row["round"], key] for key in row["values"] if key != "wait"}
        best = max(now.values(), default=None)
        choices.append({**row, "buy_now_gain": best - delayed if best is not None else None,
                        "values": {"wait": delayed, **now}})
        if best is not None:
            delayed = max(delayed, best)
    if not base <= delayed <= label["adapt"]:
        raise ValueError("The harness continuation escaped its clairvoyant bound")
    fields = ("layout", "seed", "fee", "scope", "reuse", "entry_credit", "domain", "worlds")
    return {**{key: label[key] for key in fields}, "wait": base, "adapt": delayed, "first_actions": choices[::-1]}


def panel(cases, matrix, labels, cards, *, layout=None, assemble=False, record=False):
    matrix_id, source = commitment(matrix), commitment(labels)
    if labels["matrix"] != matrix_id or labels.get("pre_release_limit") != 1 or matrix["notes"] != commitment(cards):
        raise ValueError("The executable labels must replay the original single-receipt protocol")
    tasks = {row["id"]: row for row in matrix["rows"]}
    names = [layout] if layout else sorted(cases)
    output, totals = [], Counter()
    for name in names:
        selected = [label for label in labels["rows"] if label["layout"] == name]
        if not selected:
            raise ValueError("Layout is absent from the receipt matrix")
        groups = [label["worlds"] for label in selected]
        metadata = {"matrix": matrix_id, "oracle": source, "selection": commitment(groups)}
        path = PARTS / f"{name}.json"
        if assemble or (record and path.exists()):
            batch = billing.load(path)
        else:
            bank = {}
            batch = {**metadata, "rows": [collect(cases[name], label, [tasks[uid] for uid in label["worlds"]], cards, bank)
                                           for label in selected]}
            if record:
                PARTS.mkdir(exist_ok=True)
            save_or_check(path, batch, record)
        if [row["worlds"] for row in batch["rows"]] != groups or any(batch.get(k) != v for k, v in metadata.items()):
            raise ValueError("The rollout checkpoint is incomplete or belongs to different labels")
        output.extend(batch["rows"])
        for group in batch["rows"]:
            totals.update(groups=1, worlds=len(group["worlds"]), early_value=group["adapt"] - group["wait"],
                          buy_at_open=(group["first_actions"][0]["buy_now_gain"] or 0) > 0,
                          paired_actions=sum(len(row["values"]) - 1 for row in group["first_actions"]))
    return {"matrix": matrix_id, "oracle": source, "pre_release_limit": 1, "summary": totals, "rows": output}


def compare_teachers(exact, executable):
    """Use both teachers to time a first purchase, and score both with the same continuation."""
    if executable["oracle"] != commitment(exact) or executable["matrix"] != exact["matrix"]:
        raise ValueError("Teacher comparison requires the same exact-label protocol")
    result = defaultdict(Counter)
    for oracle, realized in zip(exact["rows"], executable["rows"], strict=True):
        if oracle["worlds"] != realized["worlds"]:
            raise ValueError("The teachers assessed different public contexts")
        buckets = ("all", oracle["domain"], f"seed-{oracle['seed']}", f"fee-{oracle['fee']}")
        for first, second in zip(oracle["first_actions"], realized["first_actions"], strict=True):
            if first["round"] != second["round"] or first["values"].keys() != second["values"].keys():
                raise ValueError("The teacher actions do not match")
            for key in first["values"].keys() - {"wait"}:
                a = first["values"][key] > first["values"]["wait"]
                b = second["values"][key] > second["values"]["wait"]
                for bucket in buckets:
                    result[bucket].update(actions=1, exact_positive=a, executable_positive=b, both_positive=a and b,
                                          exact_only=a and not b, executable_only=b and not a)
        for name, teacher in (("exact", oracle), ("executable", realized)):
            net = realized["wait"]
            for step in teacher["first_actions"]:
                positive = {key: value for key, value in step["values"].items()
                            if key != "wait" and value > step["values"]["wait"]}
                if positive:
                    best = max(positive, key=lambda key: (positive[key], -int(key.removeprefix("probe-"))))
                    net = realized["first_actions"][step["round"]]["values"][best]
                    break
            for bucket in buckets:
                result[bucket].update({f"{name}_selection_gain": net - realized["wait"]})
    return {"matrix": exact["matrix"], "oracle": commitment(exact), "executed_labels": commitment(executable), "summary": result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--layout")
    modes.add_argument("--assemble", action="store_true")
    modes.add_argument("--compare-labels", action="store_true")
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    exact = billing.load(BRIDGE)
    if args.compare_labels:
        result = compare_teachers(exact, billing.load(OUT))
        save_or_check(COMPARISON, result, args.record)
        print(encode(result["summary"]["all"]))
    else:
        result = panel(transfer_fixtures(), billing.load(MATRIX), exact, billing.load(BALANCED_OUT)["cards"],
                       layout=args.layout, assemble=args.assemble, record=args.record)
        if args.assemble:
            save_or_check(OUT, result, args.record)
        print(encode(result["summary"]))
