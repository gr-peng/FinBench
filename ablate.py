"""Replay actual model edits changing only scope or fact-write privileges; no new inference."""

import json

from benchmark import ROOT, episodes, load_records, replay_points, score
from harness import commit, execute, grade, seed
from score import metric

RESULTS = ROOT / "results"


def shared_defect(ep, artifact):
    # Extra sensitivity only: an unrelated adapter has the same time-selector fault.
    # The editor saw exactly the same primary evidence and has never inspected this adapter.
    if ep["arm"] not in {"stale", "cancelled"}:
        return []
    rec = next(r for r in ep["healthy"] if r["kind"] == "revision")
    outputs = []
    for wanted, at in replay_points(rec):
        out = execute(artifact, rec, wanted, at, rec["entries"], seed(ep["arm"]))
        outputs.append(grade(out, rec, wanted, at)["ok"])
    return outputs


def main():
    cases = {e["id"]: e for e in episodes(load_records())}
    empty = {"facts": {}, "rules": {}, "unversioned_memory": False}
    stats = {}
    for path in sorted(RESULTS.glob("artifacts_*model_*.jsonl")):
        policy = path.stem.removeprefix("artifacts_")
        records = [json.loads(line) for line in path.read_text().splitlines()]
        assert len(records) == len(cases)
        variants = {}
        for name in ("as_committed", "scope_only", "uniform_fact_refresh", "both"):
            rows, shared = [], []
            for record in records:
                ep = cases[record["episode"]]
                state = record["artifact"].copy()
                if name in {"scope_only", "both"} and "*" in state["rules"]:
                    state["rules"] = {ep["rec"]["family"]: state["rules"]["*"]}
                if name in {"uniform_fact_refresh", "both"}:
                    refresh = commit(ep["rec"], ep["arm"], {"memory": "archive"}, ["archive"])
                    state.update(facts=refresh["facts"], unversioned_memory=False)
                original = score(ep, empty)
                rows.extend(
                    dict(r, seed_ok=s["ok"])
                    for r, s in zip(score(ep, state), original, strict=True)
                )
                shared += shared_defect(ep, state)
            variants[name] = {
                "overall": metric(rows),
                "other_adapter_shared_fault": {"n": len(shared), "ok": sum(shared)},
                "protected_first": metric([r for r in rows if r["group"] == "first_in_window"]),
            }
        stats[policy] = variants
    (RESULTS / "ablations.json").write_text(json.dumps(stats, sort_keys=True, indent=2) + "\n")
    for name, v in stats.items():
        print(
            name,
            {k: [x["overall"]["ok"], x["other_adapter_shared_fault"]["ok"]] for k, x in v.items()},
        )


if __name__ == "__main__":
    main()
