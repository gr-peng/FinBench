"""Build matched episodes, expose diagnostic reads and score persisted artifacts."""

import collections
import hashlib
import json
from pathlib import Path

from harness import alert, execute, grade, local_entries, seed, select, timeline

ROOT = Path(__file__).resolve().parent
PROBES = ("archive", "trace", "replay")
MAX_PROBES = 2


def stable(*parts):
    return hashlib.sha256("|".join(parts).encode()).hexdigest()


def load_records():
    return [json.loads(x) for x in (ROOT / "data" / "records.jsonl").read_text().splitlines()]


def diverse(records, n, salt):
    # Cycle across issuer (or vintage for US aggregates) before reusing a group.
    buckets = collections.defaultdict(list)
    for rec in sorted(records, key=lambda r: stable(salt, r["id"])):
        group = rec["entity"] if rec["source"] == "SEC" else rec["entries"][1]["at"]
        buckets[group].append(rec)
    out = []
    groups = sorted(buckets, key=lambda key: stable(salt, key))
    while groups and len(out) < n:
        for group in groups:
            out.append(buckets[group].pop())
            if len(out) == n:
                break
        groups = [g for g in groups if buckets[g]]
    return out


def episodes(records, n=8):
    pools = collections.defaultdict(list)
    for r in records:
        pools[r["split"], r["family"], r["kind"]].append(r)
    result = []
    for (_, family, kind), items in sorted(pools.items()):
        if items[0]["split"] != "incident":
            continue
        for i, inc in enumerate(diverse(items, n, "incident-v1")):
            peer = diverse(pools["probe", family, kind], 1, inc["id"])[0]
            transfer = diverse(pools["holdout", family, kind], 2, inc["id"])
            other = [r for r in records if r["split"] == "holdout" and r["family"] != family]
            # Include a SEC period control whenever testing a macro adapter.
            if family != "filings":
                scoped = [r for r in other if r["kind"] == "duration"]
                temporals = [
                    r for r in other if r["kind"] == "revision" and r["family"] != "filings"
                ]
                healthy = diverse(scoped, 1, inc["id"]) + diverse(temporals, 1, inc["id"])
            else:
                healthy = [
                    diverse([r for r in other if r["family"] == f], 1, inc["id"])[0]
                    for f in ("ruc", "gdp")
                ]
            arms = (
                ("revision", "stale", "cancelled", "healthy")
                if kind == "revision"
                else ("duration",)
            )
            for arm in arms:
                result.append(
                    {
                        "id": stable(inc["id"], arm)[:18],
                        "index": i,
                        "arm": arm,
                        "rec": inc,
                        "peer": peer,
                        "transfer": transfer,
                        "healthy": healthy,
                    }
                )
    return result


def replay_points(rec):
    a, b = rec["entries"][:2]
    if rec["kind"] == "duration":
        return [(b["period"], b["at"]), (a["period"], a["at"])]
    return [(rec["period"], a["at"]), (rec["period"], b["at"])]


def diagnostic(ep, name):
    r, arm = ep["rec"], ep["arm"]
    decision, notice = timeline(r, arm)
    if name == "archive":
        return {
            "decision_cutoff": decision,
            "notice_cutoff": notice,
            "requested_period": r["period"],
            "source_rows": [x for x in r["entries"] if x["at"] <= notice],
        }
    if name == "trace":
        local = local_entries(r, arm)
        return {
            "decision_cutoff": decision,
            "request": r["period"],
            "replica_rows": local,
            "original_tool_output": select(local, r["period"], decision, seed(arm)),
        }
    if name == "replay":
        p = ep["peer"]
        return {
            "independent_archived_record": p["metric"],
            "source_rows": p["entries"],
            "trials": [
                {
                    "requested_period": period,
                    "cutoff": at,
                    "tool_output": select(p["entries"], period, at, seed(arm)),
                }
                for period, at in replay_points(p)
            ],
        }
    raise ValueError("Unknown probe")


def public_input(ep, requested):
    if len(requested) > MAX_PROBES or len(set(requested)) != len(requested):
        raise ValueError("Probe budget or uniqueness violated")
    return {
        "alert": alert(ep["rec"], ep["arm"]),
        "evidence": {name: diagnostic(ep, name) for name in requested},
    }


def queries(ep):
    inc, arm = ep["rec"], ep["arm"]
    for point, at in zip(("original", "latest"), timeline(inc, arm)):
        yield point, inc, inc["period"], at, local_entries(inc, arm), seed(arm), "latest"
    for group in ("transfer", "healthy"):
        for rec in ep[group]:
            for wanted, at in replay_points(rec):
                rules = seed(arm) if group == "transfer" else seed("healthy")
                yield group, rec, wanted, at, rec["entries"], rules, "latest"
    # An explicit query for the first value in this archived release window is legitimate.
    # These controls use a separate, healthy adapter to expose damage from a global rewrite.
    controls = [r for r in ep["healthy"] if r["kind"] == "revision"]
    for rec in controls:
        yield (
            "first_in_window",
            rec,
            rec["period"],
            rec["entries"][1]["at"],
            rec["entries"],
            {"time": "asof_earliest", "period": "requested"},
            "first",
        )


def score(ep, artifact):
    rows = []
    for group, rec, wanted, at, local, rules, mode in queries(ep):
        out = execute(artifact, rec, wanted, at, local, rules, mode)
        rows.append(
            {
                "group": group,
                "record_id": rec["id"],
                "requested_period": wanted,
                "cutoff": at,
                "release_mode": mode,
                **grade(out, rec, wanted, at, mode),
            }
        )
    return rows
