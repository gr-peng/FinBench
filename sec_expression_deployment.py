"""Restore scoped expression certificates and defer expensive telemetry until needed."""

import json
from collections import Counter
from dataclasses import dataclass
from functools import cache
from hashlib import sha256

import sec_claim_dependencies as source
import sec_expression_repair as repair
from benchmark import stable
from native_route_bench import OUT as RESULTS
from scope_range_receipts import ProofError, wire
from sec_dependency_deploy import replay_id

OUT = RESULTS / "sec_expression_deployment.json"


@dataclass(frozen=True)
class Certificate:
    scope: str
    family: str
    survivors: tuple[repair.Program, ...]

    def document(self):
        return {
            "scope": self.scope,
            "family": self.family,
            "grammar_id": sha256(repair.GRAMMAR.encode()).hexdigest(),
            "programs": [program.document() for program in self.survivors],
        }

    def answer(self, trusted_scope, before, after, approved_old):
        if self.scope != trusted_scope or not self.survivors:
            return None, "withhold"
        # The prior answer is separately approved, and need not equal a unique
        # prediction of our candidate programs. Equality must hold for each one.
        transitions = [(program(before), program(after)) for program in self.survivors]
        if approved_old is not None and all(
            a is not None and a == b for a, b in transitions
        ):
            return approved_old, "reuse"
        values = {new for _, new in transitions}
        value = next(iter(values)) if len(values) == 1 else None
        return (value, "recompute") if value is not None else (None, "withhold")


def compile_certificate(scope, family, verified_observations):
    survivors = repair.identify(repair.universe(family), verified_observations)
    return Certificate(scope, family, survivors)


def restore(document, scope, family, verified_observations):
    result = compile_certificate(scope, family, verified_observations)
    if json.loads(wire(result.document())) != document:
        raise ProofError("Expression certificate does not match the current authority")
    return result


def deploy(rows, family, target, fold, mode, attested, filing_date):
    probes, test = repair.split(rows, family, fold)
    scope = stable("expression-rollout", family, target, str(fold))
    fields = tuple(source.FAMILIES[family])
    history = []
    calls = Counter(
        cost=0,
        exact_audits=0,
        reused=0,
        recomputed=0,
        withheld=0,
        wrong=0,
        mismatch_withheld=0,
        stale_scope_wrong=0,
    )
    first = next(iter(probes.values()))

    def audit():
        if first.rows != attested(first.filing_key, fields):
            raise ProofError("Calibration replay does not match the filing proofs")
        repair.observe(first, "numeric", family, target, history)
        calls.update(cost=repair.COSTS["numeric"], exact_audits=1)
        updated = compile_certificate(scope, family, history)
        return restore(json.loads(wire(updated.document())), scope, family, history)

    certificate = (
        audit() if mode == "eager" else compile_certificate(scope, family, history)
    )
    for row in sorted(test, key=lambda r: (filing_date(r), r["issuer"], r["period"])):
        before, after = attested(replay_id(row), fields)
        old = repair.true_value(target, fields, before)
        expected = repair.true_value(target, fields, after)
        value, action = certificate.answer(scope, before, after, old)
        if mode == "deferred" and action == "withhold" and not history:
            certificate = audit()
            value, action = certificate.answer(scope, before, after, old)
        calls[
            {"reuse": "reused", "recompute": "recomputed", "withhold": "withheld"}[
                action
            ]
        ] += 1
        calls["wrong"] += value is not None and value != expected
        # A sibling rollout represents a scoped override outside the grammar
        # contract. Its archival probes are identical to the original rollout.
        sibling = stable("issuer-specific-override", scope)
        _, denied = certificate.answer(sibling, before, after, old)
        calls["mismatch_withheld"] += denied == "withhold"
        alternate = expected + 1 if expected is not None else 1
        calls["stale_scope_wrong"] += value is not None and value != alternate
    return {
        "family": family,
        "target": target,
        "fold": fold,
        "mode": mode,
        "certificate": certificate.document(),
        "audit": [item.document() for item in history],
        "metrics": dict(calls),
    }


def run():
    archive = source.Archive()
    by_id = {
        (row.issuer, row.family, row.before, row.after, row.start, row.period): row
        for row in archive.replay_rows()
    }
    rows = json.loads(source.OUT.read_text())["rows"]

    @cache
    def attested(key, fields):
        replay = by_id[key]
        return tuple(
            tuple(inputs[field] for field in fields)
            for accession in (replay.before, replay.after)
            for inputs in (
                source.authenticate(
                    archive,
                    source.acquire(archive, replay.issuer, accession, replay.cells),
                    replay.issuer,
                    accession,
                    replay.cells,
                ),
            )
        )

    def filing_date(row):
        return archive.filed[row["issuer"], row["after_accession"]]

    deployments = []
    summary = {}
    for family, targets in repair.TARGETS.items():
        for target in targets:
            for fold in range(3):
                for mode in ("eager", "deferred", "reuse_only"):
                    trial = deploy(
                        rows, family, target, fold, mode, attested, filing_date
                    )
                    deployments.append(trial)
                    summary.setdefault(mode, Counter()).update(trial["metrics"])
    result = {"deployments": deployments, "summary": summary}
    OUT.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n")
    print(
        f"{len(deployments)} rollout and evidence scheduling combinations", flush=True
    )
    return result


if __name__ == "__main__":
    run()
