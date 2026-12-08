"""Reload evidence-backed dependency guards and execute them against SEC proofs."""

import json
from collections import Counter
from dataclasses import dataclass
from functools import cache
from hashlib import sha256

import sec_claim_dependencies as source
import sec_dependency_discovery as discovery
from benchmark import stable
from native_route_bench import OUT as RESULTS
from scope_range_receipts import ProofError, wire

OUT = RESULTS / "sec_dependency_deploy.json"
METHODS = (
    "static_two",
    "optimal_isolation_two",
    "reuse_isolation_one",
    "model_roles",
    "model_isolation",
)


@dataclass(frozen=True)
class Guard:
    rollout: str
    family: str
    surviving_programs: tuple[str, ...]

    @property
    def roles(self):
        return frozenset().union(
            *(
                source.leaves(
                    source.FORMULAS[self.family][name], source.FAMILIES[self.family]
                )
                for name in self.surviving_programs
            )
        )

    def document(self):
        catalog = source.FORMULAS[self.family]
        return {
            "rollout": self.rollout,
            "family": self.family,
            "catalog_hash": sha256(wire(catalog)).hexdigest(),
            "programs": list(self.surviving_programs),
            "roles": sorted(self.roles),
        }

    def permits(self, before, after):
        if not self.roles.issubset(before) or not self.roles.issubset(after):
            raise ProofError("Missing proof of an unresolved operand")
        catalog = source.FORMULAS[self.family]
        return all(
            source.compute(catalog[name], before)
            == source.compute(catalog[name], after)
            for name in self.surviving_programs
        )


def compile_guard(rollout, family, menu, verified_feedback):
    candidates = discovery.infer(family, menu, verified_feedback)
    if not candidates:
        raise ProofError("No report program fits the verified feedback")
    return Guard(rollout, family, candidates)


def restore(document, rollout, family, menu, verified_feedback):
    guard = compile_guard(rollout, family, menu, verified_feedback)
    if guard.document() != document:
        raise ProofError("Saved guard differs from the independently compiled rule")
    return guard


def replay_id(row):
    return (
        row["issuer"],
        row["family"],
        row["before_accession"],
        row["after_accession"],
        row["period_start"],
        row["period"],
    )


def run():
    archive = source.Archive()
    base = json.loads(source.OUT.read_text())["rows"]
    discovered = json.loads(discovery.OUT.read_text())["tracks"]
    by_id = {
        (row.issuer, row.family, row.before, row.after, row.start, row.period): row
        for row in archive.replay_rows()
    }

    @cache
    def proofed_inputs(identity, roles):
        row = by_id[identity]
        cells = {role: row.cells[role] for role in roles}
        attested = []
        for accession in (row.before, row.after):
            proof = source.acquire(archive, row.issuer, accession, cells)
            attested.append(
                source.authenticate(archive, proof, row.issuer, accession, cells)
            )
        return tuple(attested)

    @cache
    def partition(family, fold, isolated):
        return discovery.split_rows(base, family, fold, can_isolate=isolated)

    record = []
    summary = {}
    for trial in discovered:
        family, fold, target = (trial[k] for k in ("family", "fold", "target"))
        rollout = stable(family, str(fold), target)
        for method in METHODS:
            if method not in trial["methods"]:
                continue
            method_result = trial["methods"][method]
            menu, test, _ = partition(family, fold, "isolation" in method)
            feedback = []
            for observation in method_result["observation"]:
                key = observation["replay"]
                row = menu[key]
                before, after = proofed_inputs(
                    replay_id(row), tuple(source.FAMILIES[family])
                )
                if row.get("isolated"):
                    (role,) = row["changed_roles"]
                    after = {**before, role: after[role]}
                actual = source.reference(target, before) != source.reference(
                    target, after
                )
                if actual != observation["changed"]:
                    raise ProofError(
                        "Recorded replay feedback differs from fresh proof replay"
                    )
                feedback.append((key, actual))
            gate = compile_guard(rollout, family, menu, feedback)
            document = json.loads(wire(gate.document()))
            gate = restore(document, rollout, family, menu, feedback)
            roles = tuple(sorted(gate.roles))
            metrics = discovery.grade(
                test,
                target,
                lambda row: gate.permits(*proofed_inputs(replay_id(row), roles)),
            )
            if metrics != method_result["numeric_guard"]:
                raise ProofError("Deployed rule disagrees with the original scoring")
            summary.setdefault(method, Counter()).update(metrics)
            record.append(
                {
                    "method": method,
                    "guard": document,
                    "verified_feedback": [list(item) for item in feedback],
                    "metrics": metrics,
                }
            )
    result = {"guards": record, "summary": summary}
    OUT.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n")
    print(
        f"{len(record)} compiled guards replayed using verified filing inputs",
        flush=True,
    )
    return result


if __name__ == "__main__":
    run()
