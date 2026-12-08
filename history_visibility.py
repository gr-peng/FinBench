"""Measure which cache actions are identifiable from the literal current request across environments."""

import hashlib
from collections import defaultdict

import notice_scope_evolution as evo
import notice_scope_memory as memory
import paired_observer_search as native

OUT = native.RESULTS / "history_visibility.json"


def summarize(rows):
    by_key = defaultdict(list)
    for r in rows:
        by_key[r["key"]].append(r)
    pairs = []
    ceiling = 0
    for key, group in sorted(by_key.items()):
        keep = sorted((r for r in group if not r["changed"]), key=lambda r: r["history"])
        refresh = sorted((r for r in group if r["changed"]), key=lambda r: r["history"])
        ceiling += max(len(keep), len(refresh))
        for a, b in zip(keep, refresh):
            pairs.append({"key": key, "keep_history": a["history"], "refresh_history": b["history"],
                          "methods_both_correct": {k: a["predictions"][k] is False and b["predictions"][k] is True
                                                   for k in a["predictions"]}})
    methods = {}
    for name in rows[0]["predictions"]:
        decisions = [(r["predictions"][name], r["changed"]) for r in rows]
        methods[name] = {"correct": sum(got is want for got, want in decisions),
                         "defer": sum(got is None for got, want in decisions),
                         "unsafe_reuse": sum(got is False and want for got, want in decisions),
                         "unnecessary_refresh": sum(got is True and not want for got, want in decisions),
                         "paired_both_correct": sum(p["methods_both_correct"][name] for p in pairs)}
    return {"n": len(rows), "keys": len(by_key), "mixed_keys": len({p["key"] for p in pairs}),
            "always_keep_correct": sum(not r["changed"] for r in rows), "current_only_max_correct": ceiling,
            "balanced_pairs": len(pairs), "methods": methods, "pairs": pairs}


def apply(plan, row, training):
    if plan is None:
        return True
    layout = native.field_layout(row.tool, row.version)
    bound = native.rebind_observer(native.Observer(**plan), training, layout)
    return True if bound is None else bound.infer(native.observed(row, layout)) is not False


def run():
    archived = evo.read(native.OUT)
    material = list(native.native_rows())
    panel = defaultdict(list)
    for tool, request, _, _, heldout in native.build_tasks(material):
        policies = next(t["policies"] for t in archived["tasks"] if (t["tool"], t["request"]) == (tool, request))
        plans = {}
        for mode in ("active_control", "ordered_control", "semantic_model_acquired"):
            chosen = next(p for p in policies if p["mode"] == mode and p["condition"] == "paired"
                          and p.get("control_budget", p["budget"]) == 4)
            plans[mode] = chosen["plan"]
        training = native.field_layout(tool, native.TRAIN_RELEASE[tool])
        for row in heldout:
            if not row.public_request_sha256:
                raise ValueError("Native input fingerprint missing")
            panel[tool].append({"key": row.public_request_sha256, "history": row.regime, "changed": row.changed,
                                "predictions": {k: apply(p, row, training) for k, p in plans.items()}})
    saved = evo.read(memory.OUT)
    for r in saved["rows"]:
        panel["SEC"].append({"key": r["current_input_sha256"], "history": r["earlier"],
                             "changed": r["desired"] == "refresh",
                             "predictions": {k: {"refresh": True, "keep": False, "defer": None}[v["action"]]
                                             for k, v in r["variants"].items()}})
    report = {tool: summarize(rows) for tool, rows in panel.items()}
    evo.save(OUT, {"environments": report, "native_selections_sha256": hashlib.sha256(native.OUT.read_bytes()).hexdigest(),
                   "disclosure_history_sha256": hashlib.sha256(memory.OUT.read_bytes()).hexdigest()})
    print({k: (v["n"], v["mixed_keys"], v["current_only_max_correct"], v["balanced_pairs"])
           for k, v in report.items()}, flush=True)
    return report


if __name__ == "__main__":
    run()
