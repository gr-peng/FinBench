"""Separate state change, evidence identity, and observable ambiguity on SQLite."""

import argparse
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
import json

import sqlite_financial_contract_transfer as sqlite


OUT = sqlite.OUT.with_name("sqlite_contract_identifiability.json")
TYPES = ("stable", "local_revision", "unrelated_peer", "peer_revision", "reconnect_after_revision", "after_prepare")
VIEWS = {
    "numeric": ("money_before", "money_now"),
    "native_counter": ("money_before", "money_now", "old_counter", "latest_counter"),
    "native_scoped": ("money_before", "money_now", "old_counter", "latest_counter", "identity_same"),
    "covered_counter": ("money_before", "money_now", "old_counter", "latest_counter", "identity_same", "local_delta"),
    "precommit_native": ("money_before", "money_at_prepare", "old_counter", "prepare_counter", "identity_at_prepare", "local_at_prepare"),
    "source_identity": ("source_before", "source_now"),
}


def published(cells, mode):
    return tuple(cell.payload if mode == "source" else cell.amount for cell in cells)


def observe(path, case, offer, scenario):
    with closing(sqlite.Provider(path, case, offer)) as service:
        service.reader.execute("BEGIN")
        before = service.values()
        service.release()
        delayed = scenario == "after_prepare"
        if not delayed:
            service.mutate(scenario)
        service.atomic()
        prepare = service.values()
        stamp = service.stamp()
        initial = service.initial
        if delayed:
            service.release()
            service.mutate(scenario)
            service.atomic()
        latest = service.values()
        final = service.stamp()
        service.release()
        truth = tuple(a == b for a, b in zip(before, latest))
        return dict(
            money_before=published(before, "monetary"), money_now=published(latest, "monetary"),
            money_at_prepare=published(prepare, "monetary"), source_before=published(before, "source"),
            source_now=published(latest, "source"), old_counter=initial.peer, latest_counter=final.peer,
            prepare_counter=stamp.peer, identity_same=initial.connection == final.connection,
            identity_at_prepare=initial.connection == stamp.connection,
            local_delta=final.local - initial.local, local_at_prepare=stamp.local - initial.local,
            preferred=sqlite.decide(offer, truth),
        )


def partition(episodes, fields):
    group = defaultdict(list)
    for scenario, row in episodes.items():
        grouping = tuple(row[key] for key in fields)
        group[grouping].append((scenario, row["preferred"]))
    wrong, forced, clashes = 0, 0, 0
    for members in group.values():
        endings = Counter(action for _, action in members)
        if len(endings) > 1:
            wrong += min(endings.values())
            forced += sum(endings.values())
            clashes += 1
    return dict(expected_wrong_for_best_forced_deterministic=wrong, must_defer_for_zero_error=forced,
                observationally_confused_groups=clashes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    arguments = parser.parse_args()
    data, _ = sqlite.panel()
    spec, _, groups, _ = sqlite.billing.inputs()
    sellers = [x for rows in groups.values() for x in rows if x[1]["saving"] > 0]
    offers = sqlite.billing.offers(sellers, [sqlite.ROWS], spec["invoice_ticks_per_unit"])
    metrics = {view: Counter() for view in VIEWS}
    witnesses = {}
    with TemporaryDirectory(prefix="sqlite-weak-contract-") as tmp:
        for n, example in enumerate(data):
            offer = offers[n % len(offers)]
            cases = {scenario: observe(Path(tmp) / f"{n}-{scenario}.sqlite", example, offer, scenario) for scenario in TYPES}
            for view, fields in VIEWS.items():
                metrics[view].update(partition(cases, fields))
            for name, first, second, view in (
                ("own_connection_write", "stable", "local_revision", "native_scoped"),
                ("different_scope_same_counter", "stable", "reconnect_after_revision", "native_counter"),
                ("same_money_different_source", "unrelated_peer", "peer_revision", "covered_counter"),
                ("after_unpinned_proof", "stable", "after_prepare", "precommit_native"),
            ):
                a, b = cases[first], cases[second]
                if a["preferred"] != b["preferred"] and all(a[f] == b[f] for f in VIEWS[view]):
                    w = witnesses.setdefault(name, dict(pairs=0, tool_view=view, first_issuer=example.issuer,
                                                         period=example.period, first_case=first, second_case=second,
                                                         first=a, second=b))
                    w["pairs"] += 1
    result = json.loads(sqlite.billing.engine.r.encoding(dict(samples=len(data), states_per_case=len(TYPES),
                        estimand="Within-case observational aliases under all identical projected evidence.",
                        observability=metrics, examples=witnesses)))
    if arguments.record:
        sqlite.billing.save(OUT, result)
    elif sqlite.billing.load(OUT) != result:
        raise ValueError("The exact partial-observation transfer changed")
    print(json.dumps(dict(result["observability"], **{k: w["pairs"] for k, w in result["examples"].items()})))


if __name__ == "__main__":
    main()
