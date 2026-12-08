"""Transfer a probe-derived native CAGR description without transferring its errors."""

import ast
import json
from collections import Counter
from functools import cache
from hashlib import sha256

import edgartools_history as history
import edgartools_replay as edgar
import sec_growth_invariance as native
import sec_growth_invariant_agent as agent
from native_route_bench import OUT as RESULTS
from scope_range_receipts import ProofError, wire

OUT = RESULTS / "sec_cagr_semantic_cache.json"


@cache
def kernel(revision):
    _, filename = history.REVISIONS[revision]
    source = ast.parse((edgar.SOURCE / filename).read_text())
    matches = [
        node
        for node in ast.walk(source)
        if isinstance(node, ast.If)
        and ast.unparse(node.test) == "period == 'annual' and len(values) >= 3"
    ]
    if len(matches) != 1:
        raise ProofError("Cannot isolate the original annual compounding operator")
    return sha256(ast.dump(matches[0], include_attributes=False).encode()).hexdigest()


def attest(rows, archived, revision, fold):
    menu, _ = agent.context(rows, revision, fold)
    key, replay = next(iter(menu.items()))
    observed = [
        agent.public_result(key, replay[name], True) for name in ("full", "sparse")
    ]
    chosen = next(
        item["methods"]["span_only"]
        for item in archived
        if item["revision"] == revision
        and item["fold"] == fold
        and item["presentation"] == "trace"
    )
    if chosen["observed"] != observed:
        raise ProofError("The archived model rule is not linked to this calibration")
    expression = chosen["proposal"]["replica"]
    if not agent.lawful(expression) or any(
        agent.output(expression, replay[name]) != replay[name]["cagr"]
        for name in ("full", "sparse")
    ):
        raise ProofError("The observed native results reject the proposed description")
    return {"scope": kernel(revision), "expression": expression, "evidence": observed}


def describe(certificate, revision, record):
    if certificate["scope"] != kernel(revision):
        raise ProofError("The archived description belongs to another calculator")
    return agent.output(certificate["expression"], record)


def deployment(rows, archived, policy):
    certificates = {}
    checkpoints = []
    totals = Counter(replays=0, native_match=0, native_wrong=0, scoped_defects=0)
    for revision in native.REVISIONS:
        for fold in range(3):
            key = (fold, revision if policy == "by_revision" else kernel(revision))
            reads = 0
            if key not in certificates:
                certificates[key] = json.loads(
                    wire(attest(rows, archived, revision, fold))
                )
                reads = 2
            certificate = certificates[key]
            _, test = agent.context(rows, revision, fold)
            results = Counter(
                replays=reads, native_match=0, native_wrong=0, scoped_defects=0
            )
            for window in test:
                for name in ("full", "sparse"):
                    record = window[name]
                    prediction = describe(certificate, revision, record)
                    results["native_match"] += prediction == record["cagr"]
                    results["native_wrong"] += prediction != record["cagr"]
                    results["scoped_defects"] += prediction != native.correct_cagr(
                        record
                    )
            totals.update(results)
            checkpoints.append(
                {
                    "revision": revision,
                    "fold": fold,
                    "reads": reads,
                    "scope": certificate["scope"],
                    "metrics": dict(results),
                }
            )
    return dict(totals), checkpoints


def run():
    native.panel.verify_inputs()
    rows = json.loads(native.OUT.read_text())["rows"]
    archived = json.loads(agent.OUT.read_text())["tracks"]
    result = {}
    for policy in ("by_revision", "by_kernel"):
        totals, checkpoints = deployment(rows, archived, policy)
        result[policy] = {"totals": totals, "checkpoints": checkpoints}
    OUT.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n")
    print(f"{len(result)} native CAGR description-transfer policies", flush=True)
    return result


if __name__ == "__main__":
    run()
