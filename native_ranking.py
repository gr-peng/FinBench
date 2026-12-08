"""Assess how a registry's result projection changes the information available for repair."""

import argparse
import itertools
import json
import sqlite3
from collections import Counter, defaultdict
from dataclasses import dataclass

from benchmark import stable
from native_route_bench import COLUMNS, OUT, PROBE_ISSUERS, current_form, pool, source

ROUTES = ("incident", "archive", "dashboard")


@dataclass(frozen=True)
class Window:
    issuer: str
    current: bool
    cutoff: str
    expected: tuple

    @property
    def public(self):
        return {"issuer": self.issuer, "is_current": self.current, "cutoff": self.cutoff}


def catalog(probing):
    dates = ("2018", "2023") if probing else ("2023", "2026-11")
    eligible = pool(
        source(), span=dates, keep=lambda row: (row["firm"] in PROBE_ISSUERS) == probing
    )
    groups = defaultdict(list)
    for row in eligible:
        groups[(row["firm"], current_form(row))].append(row)
    result = []
    for (issuer, current), rows in sorted(groups.items()):
        cutoffs = {r[col] for r in rows for col in COLUMNS}
        for cutoff in sorted(cutoffs):
            labels = []
            for column in COLUMNS:
                choices = [r for r in rows if r[column] <= cutoff]
                found = max(choices, key=lambda r: (r[column], r["accession"]), default=None)
                labels.append(found["accession"] if found else None)
            result.append(Window(issuer, current, cutoff, tuple(labels)))
    return eligible, result


def selected(windows):
    return [
        w
        for count in (1, 2, 3)
        for w in sorted(
            (x for x in windows if len(set(x.expected)) == count),
            key=lambda x: stable(x.issuer, str(x.current), x.cutoff),
        )[:6]
    ]


def projection_capacity(data, windows):
    """Count distinct policy responses at each maximum returned list length."""
    groups = defaultdict(list)
    for row in data:
        groups[row["firm"], current_form(row)].append(row)
    totals = defaultdict(Counter)
    size = Counter()
    depths = (1, 2, 4, 8)
    for w in windows:
        rows = groups[w.issuer, w.current]
        full = [
            tuple(
                r["accession"]
                for r in sorted(
                    (r for r in rows if r[col] <= w.cutoff),
                    key=lambda r: (r[col], r["accession"]),
                    reverse=True,
                )[: depths[-1]]
            )
            for col in COLUMNS
        ]
        for k in depths:
            view = [items[:k] for items in full]
            totals[k][len(set(view))] += 1
            size[k] += sum(len(json.dumps(v).encode()) for v in view)
    return {
        k: {
            "distinct_answers": dict(totals[k]),
            "average_payload_bytes": size[k] / (len(windows) * len(COLUMNS)),
        }
        for k in depths
    }


def possibilities(witness, projection):
    values = list(witness.expected)
    if projection == "presence":
        return [tuple(int(v is not None) for v in values)]
    if projection == "one_bit":
        return [tuple(int(v == label) for v in values) for label in values]
    if projection == "accession":
        return [tuple(values)]
    raise ValueError(projection)


def learn(witness, world, budget, projection):
    states = [{0, 1, 2}, {0, 1, 2}]
    log = []
    for _ in range(budget):
        options = []
        for side, options_for_side in enumerate(states):
            for signature in possibilities(witness, projection):
                largest = max(Counter(signature[x] for x in options_for_side).values())
                options.append((len(options_for_side) - largest, side, signature))
        value, side, signature = max(options, key=lambda option: option[0])
        if not value:
            break
        actual = signature[world[side]]
        states[side] = {i for i in states[side] if signature[i] == actual}
        log.append({"route": ROUTES[side + 1], "prediction_vector": signature, "observed": actual})
    return (1, *(2 if 2 in options else min(options) for options in states)), log


def rewrite(columns):
    clock = (
        "CASE :route "
        + " ".join(
            f"WHEN '{route}' THEN {COLUMNS[column]}"
            for route, column in zip(ROUTES, columns, strict=True)
        )
        + " END"
    )
    return f"""SELECT accession FROM filings
    WHERE firm=:issuer AND current=:is_current AND ({clock}) <= :cutoff
    ORDER BY ({clock}) DESC, accession DESC LIMIT 1"""


def exact(world, sql, conn, evaluation):
    outcomes = []
    for route, column in itertools.product(ROUTES, range(len(evaluation))):
        window = evaluation[column]
        expected = window.expected[world[ROUTES.index(route)]]
        observed = conn.execute(sql, {"route": route, **window.public}).fetchone()
        outcomes.append((observed[0] if observed else None) == expected)
    return sum(outcomes), int(all(outcomes))


def run():
    probe_data, probe_candidates = catalog(True)
    data, evaluation_candidates = catalog(False)
    calibration = [
        w for w in probe_candidates if len(set(w.expected)) == 3 and None not in w.expected
    ]
    evaluation = selected(evaluation_candidates)
    if len(calibration) < 2 or not any(len(set(w.expected)) == 3 for w in evaluation):
        raise RuntimeError("Native data do not contain enough three-way date windows")
    counts = {}
    outcomes = []
    with sqlite3.connect(":memory:") as conn:
        conn.execute(
            "CREATE TABLE filings(accession TEXT PRIMARY KEY,firm TEXT,current INTEGER,report_date TEXT,accepted_local_date TEXT,filing_date TEXT)"
        )
        conn.executemany(
            "INSERT INTO filings VALUES (?,?,?,?,?,?)",
            ((r["accession"], r["firm"], current_form(r), *(r[c] for c in COLUMNS)) for r in data),
        )
        for projection, budget in itertools.product(("presence", "one_bit", "accession"), range(5)):
            section = []
            for witness, world in itertools.product(
                calibration, itertools.product(range(3), repeat=2)
            ):
                end, log = learn(witness, world, budget, projection)
                sql = rewrite(end)
                total, solved = exact((1, *world), sql, conn, evaluation)
                section.append(
                    {
                        "calibration": witness.public,
                        "true_columns": (1, *world),
                        "predicted_columns": end,
                        "budget": budget,
                        "projection": projection,
                        "receipts": log,
                        "correct_queries": total,
                        "exact": solved,
                        "sql": sql,
                    }
                )
            outcomes.extend(section)
            counts[f"{projection}/{budget}"] = {
                "worlds": len(section),
                "exact": sum(r["exact"] for r in section),
                "replays": sum(len(r["receipts"]) for r in section),
            }
    report = {
        "native_triple_probe_windows": len(calibration),
        "all_probe_windows": len(probe_candidates),
        "probe_return_classes": dict(Counter(len(set(x.expected)) for x in probe_candidates)),
        "evaluation_windows": len(evaluation),
        "complete_eval_queries_per_world": len(evaluation) * 3,
        "probe_top_k_capacity": projection_capacity(probe_data, probe_candidates),
        "eval_top_k_capacity": projection_capacity(data, evaluation_candidates),
        "runs": counts,
    }
    (OUT / "ranking_results.json").write_text(json.dumps(report, sort_keys=True, indent=2) + "\n")
    (OUT / "ranking_trials.jsonl").write_text(
        "".join(json.dumps(r, sort_keys=True) + "\n" for r in outcomes)
    )
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    OUT.mkdir(exist_ok=True)
    run()
