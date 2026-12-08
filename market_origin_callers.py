"""Branch two downstream callers from a single real, paid order record."""

from collections import Counter
from contextlib import closing
import json
import sqlite3

import market_itch_execution as itch
import market_origin_memory as mem

PROTOCOL = mem.data.origin.data.BASE / "origin_caller_pair_protocol.json"
OUT = mem.RESULTS / "origin_caller_pair_benchmark.json"
CUTOFFS = ("quarter", "one_second", "thirty_seconds")


def first_fills(rows):
    found = {}
    for r in rows:
        found.setdefault(r.order, r)
    return tuple(found.values())


def cutoffs(row):
    return zip(CUTOFFS, (row.cutoff, row.time - mem.NS, row.time - 30 * mem.NS))


def panel(rows, write, choose, legacy=False, both=False):
    counts = {}
    for row in rows:
        if row.root is None or row.birth is None:
            raise ValueError(
                "The controlled caller intervention requires both admission dates"
            )
        state = mem.retain(
            "bit" if legacy else write, row.birth, row.root, 0, row.cutoff, row.time
        )
        for name, q in cutoffs(row):
            for k, role in ((0, "physical"), (1, "lineage")):
                cell = counts.setdefault(role + "/" + name, Counter())
                f = mem.public(row.time, q, k, row.time, state)
                label = int((row.root if k else row.birth) >= q)
                proof = label if both and not legacy else mem.certificate(f)
                act = proof if both else choose(f)
                if type(act) is not int or act not in (0, 1, 2):
                    act = 2
                    cell["invalid"] += 1
                if proof != 2 and proof != label:
                    raise ValueError(
                        "Caller intervention contradicts retained evidence"
                    )
                cell["orders"] += 1
                cell["fresh"] += label
                cell["different_labels"] += (row.root >= q) != (row.birth >= q)
                cell["reads"] += act == 2
                cell["wrong"] += act not in (label, 2)
                cell["certified_direct"] += act != 2 and act == proof
                cell["unsupported_direct"] += act != 2 and act != proof
    return counts


def groups_score(groups, write, choose, both=False):
    initials = {}
    for ini in ("cold", "legacy"):
        stocks = {
            k: panel(rows, write, choose, ini == "legacy", both)
            for k, rows in groups.items()
        }
        venues = {}
        for k, cells in stocks.items():
            venue = k.split("/")[0]
            for name, tab in cells.items():
                venues.setdefault(venue, {}).setdefault(name, Counter()).update(tab)
        initials[ini] = dict(by_group=stocks, by_venue=venues)
    return initials


def examples(groups):
    witnesses = {}
    for key, rows in groups.items():
        for row in rows:
            for name, q in cutoffs(row):
                if (row.root >= q) != (row.birth >= q) and (key, name) not in witnesses:
                    witnesses[key, name] = dict(
                        physical_id=row.order,
                        raw_frame=row.row,
                        fill_ns=row.time,
                        physical_ns=row.birth,
                        lineage_ns=row.root,
                        cutoff_ns=q,
                        reported_price=row.price,
                        shares=row.shares,
                    )
    return {f"{key}/{name}": v for (key, name), v in witnesses.items()}


def run():
    groups = {k: first_fills(v) for k, v in itch.held().items()}
    frozen = mem.data.files.load(mem.FROZEN)
    programs = mem.submissions(frozen)
    results = {}
    executions = {}
    for name, prog in programs.items():
        key = json.dumps(prog, sort_keys=True)
        if key not in executions:
            with closing(sqlite3.connect(":memory:")) as db:
                write, choose, error = mem.compile_program(db, prog)
                executions[key] = dict(
                    error=error, initials=groups_score(groups, write, choose)
                )
        results[name] = executions[key]
    for write in ("bit", "physical", "root", "caller", "two_timestamps"):
        results["proof/" + write] = dict(
            initials=groups_score(
                groups,
                "physical" if write == "two_timestamps" else write,
                mem.certificate,
                write == "two_timestamps",
            )
        )
    mem.data.files.save(
        OUT,
        dict(
            methods=results,
            witnesses=examples(groups),
            protocol_sha256=mem.data.files.sha(PROTOCOL.read_bytes()),
        ),
    )
    print(
        "Completed controlled caller branches",
        sum(map(len, groups.values())),
        "unique within-stream physical IDs",
        flush=True,
    )


if __name__ == "__main__":
    run()
