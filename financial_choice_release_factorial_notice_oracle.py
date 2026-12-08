"""Solve the shared decision tree before a scheduled rule disclosure."""

import argparse
from collections import Counter, defaultdict
from dataclasses import replace
from functools import cache

from financial_choice_release_belief import action_relations, forecasts, shifted
from financial_choice_release_coverage import suite
from financial_choice_release_factorial_anticipation import ARM, AT, OUT as ANTICIPATION
from financial_choice_release_factorial_bench import (
    LIMIT, PREFIX, ROOT, RULES, TRANSFER_JOINT, WINDOW, billing, commitment, encode, menu, receipt_sale_rounds, save_or_check, scope,
    tape, transfer_fixtures,
)
from financial_choice_release_factorial_notice import OUT as NOTICE
from financial_choice_release_information_oracle import P, advance, margin, releases_for
from financial_choice_release_reactive import footprint
from financial_choice_release_value import partition_queries

OUT = ROOT / "financial_choice_release_factorial_transfer_notice_oracle.json"
PARTS = ROOT / "financial_choice_release_factorial_transfer_notice_oracle_parts"
GROUP = ("layout", "seed", "fee", "scope", "reuse", "entry_credit")


def wallet_observation(release):
    return release.wallet, release.baseline, release.reference_history


def solve(case, worlds, at=AT, *, waiting_prefix=None, pre_release_limit=LIMIT, arrivals=None, fixed_timing=False,
          public_wallets=False, first_open_timing=False):
    first = worlds[0]
    length, fee = len(first["response_calendar"]), first["fee"]
    credit = first["entry_credit"]
    listing, evidence, reference, _ = suite(case, ())
    ranking = forecasts(listing, evidence)
    rules = tuple((*PREFIX, RULES[row["rule"]]) for row in worlds)
    truths = tuple(rule[-1] for rule in rules)
    support = scope(first["scope"])
    delivery = tuple(arrivals) if arrivals is not None else (at,) * len(worlds)
    if (len(delivery) != len(worlds) or any(type(step) is not int or not 0 <= step <= len(WINDOW) for step in delivery)
            or (waiting_prefix is not None and (public_wallets or any(step != at for step in delivery)))):
        raise ValueError("The arrival tree must assign a valid date to each possible world")
    latest = max(delivery)
    windows = tuple(frozenset(receipt_sale_rounds(row)) for row in worlds)
    opening = tuple(min(window, default=len(WINDOW)) for window in windows)
    varied_sales = any(window != windows[0] for window in windows[1:])
    if varied_sales and waiting_prefix is not None:
        raise ValueError("Waiting-prefix labels require the same verification market in every world")
    streams = tuple(tuple(releases_for(case, evidence, listing, reference, law, row["seed"],
                                       length, stream_source=tape(row)))[-length:]
                    for law, row in zip(rules, worlds, strict=True))
    if (not 0 <= at <= len(WINDOW) or not 0 <= pre_release_limit <= LIMIT or any(truth not in support for truth in truths)
            or any(any(row[field] != first[field] for field in GROUP) for row in worlds)
            or any(row["response_calendar"] != first["response_calendar"] for row in worlds)
            or any(release.reactive for stream in streams for release in stream[:latest])
            or (not public_wallets and any(stream[:latest] != streams[0][:latest] for stream in streams[1:]))):
        raise ValueError("The early ledger must be indistinguishable across these candidate rules")
    if public_wallets:
        for step in range(latest):
            observations = {}
            for stream in streams:
                release = stream[step]
                key = wallet_observation(release)
                if (release.tag != streams[0][step].tag or release != observations.setdefault(key, release)):
                    raise ValueError("Wallet branches must share the quote tape and reveal their observable differences")

    @cache
    def charge(tag, wallet, action):
        outcome, price = evidence.charge(listing[tag][2], wallet, action)
        return outcome.settled, price

    @cache
    def tail(world, own, candidates, bought, balance):
        active = {(own, candidates, bought): {balance: (0, 0, 0, ())}}
        frontier = advance(streams[world], rules[world], ranking, charge, fee, "shared", active, start=delivery[world],
                           family=support, purchase_turns=windows[world], audit_limit=LIMIT)
        return max(score[0] for credits in frontier.values() for score in credits.values())

    @cache
    def choose(step, possible, own, candidates, bought, balance, allowance, fixed_round):
        arrived = sum(tail(world, own, candidates, bought, balance) for world in possible if delivery[world] == step)
        pending = tuple(world for world in possible if delivery[world] > step)
        if not pending:
            return arrived, 0
        groups = {None: pending}
        if public_wallets or varied_sales:
            groups = defaultdict(list)
            for world in pending:
                observation = wallet_observation(streams[world][step]) if public_wallets else None
                groups[(observation, step in windows[world])].append(world)
        neg_paid = 0
        for group in groups.values():
            net, paid = max(action_values(step, tuple(group), own, candidates, bought, balance, allowance,
                                          fixed_round).values())
            arrived += net
            neg_paid += paid
        return arrived, neg_paid

    def action_values(step, possible, own, candidates, bought, balance, allowance, fixed_round):
        release = streams[possible[0]][step]

        def options(updated, debit):
            pairs = action_relations(updated, ranking, own, release.reference_history, release.baseline,
                                     release.wallet, debit)
            return [(action, outcome) for action, outcome in pairs if balance + margin(outcome) >= 0]

        def settle(group, updated, available, purchase):
            debit = fee if purchase else 0
            adjusted = replace(release.wallet, cash=release.wallet.cash - debit)
            best = []
            for action, pairs in available:
                outcome, price = charge(release.tag, adjusted, action)
                if (outcome, release.shadow) not in pairs:
                    raise ValueError("A common early action did not satisfy its certified outcomes")
                observed = margin(pairs, outcome, release.shadow if release.paired else None)
                carry = min(balance + observed, P * (length - step - 1))
                history = shifted(own, footprint(action))
                tail_net, tail_purchases = choose(step + 1, group, history, updated, bought + purchase, carry, allowance, fixed_round)
                best.append((len(group) * (release.wallet.value * outcome - price - debit) + tail_net,
                             tail_purchases - len(group) * purchase))
            return max(best)

        values = {"wait": settle(possible, candidates, options(candidates, 0), False)}
        sale = step in windows[possible[0]]
        scheduled = (step == opening[possible[0]]) if fixed_round == "first-open" else fixed_round in (None, step)
        if bought < allowance and sale and scheduled and release.wallet.cash >= fee:
            for history, no, yes in partition_queries(candidates, menu()):
                opts = (options(no, fee), options(yes, fee))
                if not all(opts):
                    continue
                branch_values = []
                for updated, available in zip((no, yes), opts, strict=True):
                    branch = tuple(world for world in possible if truths[world] in updated)
                    if branch:
                        branch_values.append(settle(branch, updated, available, True))
                values[f"probe-{history}"] = (sum(net for net, _ in branch_values),
                                             sum(paid for _, paid in branch_values))
        return values

    args = 0, tuple(range(len(worlds))), 0, support, 0, min(credit, P * length)
    wait, _ = choose(*args, 0, None)
    adapt, neg_count = choose(*args, pre_release_limit, None)
    result = {"wait": wait, "adapt": adapt, "pre_release_purchases": -neg_count}
    if arrivals is not None:
        separate = [tuple(i for i, actual in enumerate(delivery) if actual == date) for date in sorted(set(delivery))]
        result["known_delivery"] = sum(choose(0, group, *args[2:], pre_release_limit, None)[0] for group in separate)
        if result["known_delivery"] < adapt:
            raise ValueError("Knowing the date cannot reduce the optimum")
    if fixed_timing:
        fixed = {str(step): choose(*args, pre_release_limit, step)[0] for step in WINDOW}
        if any(not wait <= value <= adapt for value in fixed.values()):
            raise ValueError("Fixing a purchase round escaped the wait and adaptive bounds")
        result["fixed_timing"] = fixed
    if first_open_timing:
        early = choose(*args, pre_release_limit, "first-open")[0]
        if not wait <= early <= adapt:
            raise ValueError("The first-open schedule escaped the wait and adaptive bounds")
        result["first_open"] = early
    if waiting_prefix is not None:
        if len(waiting_prefix) != at:
            raise ValueError("The recorded wait prefix must reach the first known release")
        labels, own = [], 0
        for step, (action, fee_paid, balance, candidates) in enumerate(waiting_prefix):
            if fee_paid or candidates != len(support):
                raise ValueError("The labeling state must have no earlier rule receipt")
            release = streams[0][step]
            available = dict(action_relations(support, ranking, own, release.reference_history, release.baseline,
                                              release.wallet, 0))
            if action not in available or balance + margin(available[action]) < 0:
                raise ValueError("A recorded waiting action did not preserve coverage")
            capped = min(balance, P * (length - step))
            scores = action_values(step, args[1], own, support, 0, capped, pre_release_limit, None)
            if step == 0 and max(scores.values())[0] != adapt:
                raise ValueError("The action diagnostics must recover the original adaptive value")
            labels.append({"round": step, "credit": balance, "history": own, "cash": release.wallet.cash,
                           "baseline": release.baseline, "values": {key: value[0] for key, value in scores.items()}})
            own = shifted(own, footprint(action))
        result["first_actions"] = labels
    return result


def panel(layouts, joint, timing, forecast, *, layout=None, assemble=False, record=False):
    refs = {row["id"]: row for row in timing["rows"]}
    online = {row["id"]: row for row in forecast["rows"]}
    if commitment(joint) != timing["joint"] or commitment(timing) != forecast["notice"]:
        raise ValueError("The exact timing diagnostic requires matching online and source snapshots")
    groups = defaultdict(list)
    for row in joint["rows"]:
        groups[tuple(row[key] for key in GROUP)].append(row)
    names = sorted({key[0] for key in groups})
    if layout:
        if layout not in names:
            raise ValueError("Layout is absent from the frozen notice study")
        names = [layout]
    rows = []
    source = commitment(timing)
    for name in names:
        tasks = [(key, worlds) for key, worlds in groups.items() if key[0] == name]
        path = PARTS / f"{name}.json"
        selection = commitment([[row["id"] for row in worlds] for _, worlds in tasks])
        metadata = {"notice": source, "selection": selection, "arrival": AT}
        if assemble or (record and path.exists()):
            shard = billing.load(path)
        else:
            shard = {**metadata, "rows": []}
            for desc, worlds in tasks:
                exact = solve(layouts[name], worlds)
                unlimited = sum(row["hindsight"]["shared"]["net"] for row in worlds)
                independent_wait = sum(refs[row["id"]]["wait_bounds"][str(AT)] for row in worlds)
                online_wait = sum(refs[row["id"]]["summary"][f"notice-{AT}-wait"]["net"] for row in worlds)
                online_forecast = sum(online[row["id"]]["summary"][ARM]["net"] for row in worlds)
                if (not online_wait <= exact["wait"] <= independent_wait <= unlimited
                        or not max(online_forecast, exact["wait"]) <= exact["adapt"] <= unlimited):
                    raise ValueError("A timing value fell outside its independent upper or executable lower bound")
                shard["rows"].append(dict(zip(GROUP, desc, strict=True)) |
                                     {"worlds": [row["id"] for row in worlds], "early": unlimited,
                                      "independent_wait": independent_wait, "online_wait": online_wait,
                                      "online_forecast": online_forecast, **exact})
            if record:
                PARTS.mkdir(exist_ok=True)
            save_or_check(path, shard, record)
        worlds = [[row["id"] for row in group] for _, group in tasks]
        if [row["worlds"] for row in shard["rows"]] != worlds or any(shard.get(key) != value for key, value in metadata.items()):
            raise ValueError("The delayed-information oracle has an incomplete or mismatched checkpoint")
        rows.extend(shard["rows"])
    totals = Counter()
    for row in rows:
        totals.update(worlds=len(row["worlds"]), groups=1, late_gap=row["early"] - row["adapt"],
                      early_purchase_value=row["adapt"] - row["wait"], wait_leakage=row["independent_wait"] - row["wait"],
                      pre_release_purchases=row["pre_release_purchases"], helpful_groups=row["adapt"] > row["wait"])
    return {"notice": source, "arrival": AT, "summary": totals, "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--layout")
    modes.add_argument("--assemble", action="store_true")
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    result = panel(transfer_fixtures(), billing.load(TRANSFER_JOINT), billing.load(NOTICE), billing.load(ANTICIPATION),
                   layout=args.layout, assemble=args.assemble, record=args.record)
    if args.assemble:
        save_or_check(OUT, result, args.record)
    print(encode(result["summary"]))
