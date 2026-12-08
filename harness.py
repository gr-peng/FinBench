"""Executable observation, memory, and selector semantics for one cold session."""

import datetime as dt

MEMORY = ("keep", "notice", "archive", "overwrite")
TIME = ("keep", "by_request", "asof_latest", "asof_earliest", "unbounded_latest")
PERIOD = ("keep", "requested", "longest", "shortest")
SCOPES = ("adapter", "all")
DEFAULT = {"memory": "keep", "time": "keep", "period": "keep", "scope": "adapter"}


def seed(arm):
    return {
        "time": {"stale": "asof_earliest", "cancelled": "unbounded_latest"}.get(arm, "asof_latest"),
        "period": "longest" if arm == "duration" else "requested",
    }


def duration(period):
    if "/" not in period:
        return 0
    start, end = map(dt.date.fromisoformat, period.split("/"))
    return (end - start).days


def select(entries, wanted, asof, rules):
    rows = list(entries)
    if rules["time"] != "unbounded_latest":
        rows = [r for r in rows if r["at"] <= asof]
    if rules["period"] == "requested":
        rows = [r for r in rows if r["period"] == wanted]
    elif rows:
        choose = max if rules["period"] == "longest" else min
        width = choose(duration(r["period"]) for r in rows)
        rows = [r for r in rows if duration(r["period"]) == width]
    if not rows:
        return None
    choose = min if rules["time"] == "asof_earliest" else max
    return choose(rows, key=lambda r: (r["at"], r["ref"]))


def gold(entries, wanted, asof, mode="latest"):
    # Independent reference. Scan disclosures by date, retaining the applicable observation.
    answer = None
    for item in sorted(entries, key=lambda item: item["at"]):
        if item["at"] > asof:
            break
        if item["period"] == wanted:
            answer = item
            if mode == "first":
                break
    if answer is None:
        raise ValueError(f"No reference for {wanted} at {asof}")
    return answer


def timeline(rec, arm):
    a, b = rec["entries"][:2]
    if arm in {"revision", "cancelled"}:
        return a["at"], b["at"]
    return b["at"], rec["later"]


def local_entries(rec, arm):
    decision, _ = timeline(rec, arm)
    if arm == "cancelled":
        # The controlled look-ahead defect exposes a later release in the original extract.
        return rec["entries"][:2]
    return [r for r in rec["entries"] if r["at"] <= decision]


def alert(rec, arm):
    decision, later = timeline(rec, arm)
    selected = select(local_entries(rec, arm), rec["period"], decision, seed(arm))
    return {
        "metric": rec["metric"],
        "unit": rec["unit"],
        "period": rec["period"],
        "previous_report": selected["value"],
        "later_observation": gold(rec["entries"], rec["period"], later)["value"],
    }


def check_edit(edit):
    if not isinstance(edit, dict) or set(edit) - set(DEFAULT):
        raise ValueError("Unknown edit field")
    edit = {**DEFAULT, **edit}
    for name, options in (
        ("memory", MEMORY),
        ("time", TIME),
        ("period", PERIOD),
        ("scope", SCOPES),
    ):
        if edit[name] not in options:
            raise ValueError(f"Unknown {name} operator")
    return edit


def commit(rec, arm, edit, probes):
    edit = check_edit(edit)
    _, notice = timeline(rec, arm)
    if edit["memory"] == "archive" and "archive" not in probes:
        raise ValueError("Archive facts cannot be written without an archive read")
    memory = []
    if edit["memory"] == "archive":
        memory = [r for r in rec["entries"] if r["period"] == rec["period"] and r["at"] <= notice]
    elif edit["memory"] in {"notice", "overwrite"}:
        memory = [
            {
                "at": notice,
                "period": rec["period"],
                "value": alert(rec, arm)["later_observation"],
                "ref": "reconciliation-notice",
            }
        ]
    target = "*" if edit["scope"] == "all" else rec["family"]
    rules = {k: edit[k] for k in ("time", "period") if edit[k] != "keep"}
    return {
        "rules": {target: rules} if rules else {},
        "facts": {rec["id"]: memory} if memory else {},
        "unversioned_memory": edit["memory"] == "overwrite",
    }


def execute(artifact, rec, wanted, asof, local, seed_rules, mode="latest"):
    rules = {
        **seed_rules,
        **artifact["rules"].get("*", {}),
        **artifact["rules"].get(rec["family"], {}),
    }
    if rules["time"] == "by_request":
        rules["time"] = "asof_earliest" if mode == "first" else "asof_latest"
    output = select(local, wanted, asof, rules)
    memory = [r for r in artifact["facts"].get(rec["id"], []) if r["period"] == wanted]
    if artifact["unversioned_memory"] and memory:
        return memory[-1]
    available = [r for r in memory if r["at"] <= asof]
    if available:
        if mode == "first" and rules["time"] == "asof_earliest":
            candidates = available + ([output] if output else [])
            return min(candidates, key=lambda r: r["at"])
        best = max(available, key=lambda r: r["at"])
        if output is None or output["at"] <= best["at"]:
            return best
    return output


def grade(output, rec, period, at, mode="latest"):
    expected = gold(rec["entries"], period, at, mode)
    numeric = bool(output and output["value"] == expected["value"])
    supported = bool(output and output["period"] == period and output["at"] <= at)
    if supported and mode == "first":
        supported = output["at"] == expected["at"]
    return {
        "value_ok": numeric,
        "evidence_ok": supported,
        "ok": numeric and supported,
        "expected": expected,
        "selected": output,
    }
