"""Carry verified component contracts through real releases and a rollback."""

import ast
import json
from collections import Counter
from functools import cache
from hashlib import sha256

import edgartools_history as history
import edgartools_release_panel as panel
import edgartools_replay as native
import sec_growth_delivery as delivery
import sec_growth_maintenance as maintenance
from native_route_bench import OUT as RESULTS
from scope_range_receipts import ProofError, wire

OUT = RESULTS / "sec_growth_scope_cache.json"


def assigned(body, name):
    return next(
        (
            node.value
            for node in body
            if isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id == name
        ),
        None,
    )


def unexecuted_consolidation(body):
    expression = assigned(body, "_CONSOLIDATED_TOTAL_CONCEPTS")
    return (
        isinstance(expression, ast.Call)
        and isinstance(expression.func, ast.Name)
        and expression.func.id == "frozenset"
        and len(expression.args) == 1
        and isinstance(expression.args[0], (ast.Set, ast.Tuple, ast.List))
        and all(
            isinstance(n, ast.Constant) and isinstance(n.value, str)
            for n in expression.args[0].elts
        )
        and "net_income" not in {node.value for node in expression.args[0].elts}
    )


class SkipUntakenBranch(ast.NodeTransformer):
    def visit_If(self, node):
        if (
            ast.unparse(node.test) == "concept_name in _CONSOLIDATED_TOTAL_CONCEPTS"
            and not node.orelse
        ):
            return None
        return self.generic_visit(node)


@cache
def source_scope(revision):
    helper, filename = history.REVISIONS[revision]
    path = native.SOURCE / filename
    body = ast.parse(path.read_text()).body
    functions = {
        node.name: node
        for node in body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    entry = functions["edgar_trends"]
    (loop,) = [
        node
        for node in ast.walk(entry)
        if isinstance(node, ast.For)
        and ast.unparse(node.target) == "concept_name"
        and ast.unparse(node.iter) == "concepts"
    ]
    (provider_block,) = [
        node for node in entry.body if isinstance(node, ast.Try) and loop in node.body
    ]
    (attempt,) = [node for node in loop.body if isinstance(node, ast.Try)]
    selector = []
    for node in attempt.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(x, ast.Name) and x.id == "trend_data" for x in node.targets
        ):
            break
        selector.append(node)
    else:
        raise ProofError("Cannot bind the input-selection and rendering region")
    tree = ast.Module(body=selector, type_ignores=[])
    branch_excluded = unexecuted_consolidation(body)
    if branch_excluded:
        tree = SkipUntakenBranch().visit(tree)
    mapping = ast.literal_eval(assigned(body, "CONCEPT_MAP"))["net_income"]
    essentials = [
        ast.dump(assigned(body, name), include_attributes=False)
        for name in ("_ANNUAL_DAYS", "_QUARTERLY_DAYS", "_FACT_ROW_CAP")
        if assigned(body, name) is not None
    ]
    helpers = [
        ast.dump(functions[name], include_attributes=False)
        for name in ("_of_period_type", "_concept_series")
        if name in functions
    ]
    if "_prefer_consolidated_totals" in ast.unparse(tree):
        helpers.extend(
            [
                ast.dump(
                    functions["_prefer_consolidated_totals"], include_attributes=False
                ),
                (native.SOURCE / f"entity_utils_{helper}.py").read_text(),
                ast.dump(
                    assigned(body, "_CONSOLIDATED_TOTAL_CONCEPTS"),
                    include_attributes=False,
                ),
            ]
        )
    # Valid for the same explicitly bound NetIncomeLoss fixture API and its
    # pinned manifest. Neither source rows nor up-to-date data are implied.
    material = [
        "net_income",
        "quarterly",
        "pinned_net_income_facts",
        mapping,
        ast.dump(entry.args, include_attributes=False),
        [
            ast.dump(node, include_attributes=False)
            for node in provider_block.body[: provider_block.body.index(loop)]
            + loop.body[: loop.body.index(attempt)]
        ],
        ast.dump(tree, include_attributes=False),
        essentials,
        helpers,
    ]
    return sha256(wire(material)).hexdigest()


def replay(rows, fold, schedule, policy):
    cache = {}
    events = []
    held = maintenance.held_issuers(rows, fold)
    for revision in schedule:
        key = (
            delivery.formula_scope(revision),
            source_scope(revision) if policy == "scoped" else revision,
        )
        count = 0
        if key not in cache:
            menu = maintenance.catalog(rows, revision, held, "trace")
            evidence = maintenance.diagnose(menu, "trace")
            cache[key] = maintenance.candidates(menu, evidence, "trace")
            count = len(evidence)
        test = [r for r in rows if r["revision"] == revision and r["issuer"] in held]
        choices = cache[key]
        events.append(
            {
                "revision": revision,
                "probe_count": count,
                "retained": count == 0,
                "native_emulation": maintenance.execute(test, choices, repair=False),
                "verified_qoq": maintenance.execute(test, choices, repair=True),
            }
        )
    return events


def run():
    panel.verify_inputs()
    rows = json.loads(delivery.OUT.read_text())["rows"]
    schedule = (*delivery.REVISIONS, delivery.REVISIONS[0], delivery.REVISIONS[-1])
    traces, summary = [], {}
    for fold in range(3):
        for policy in ("revision", "scoped"):
            events = replay(rows, fold, schedule, policy)
            traces.append({"fold": fold, "policy": policy, "events": events})
            counts = summary.setdefault(policy, Counter())
            for event in events:
                counts.update(
                    probes=event["probe_count"],
                    retained=event["retained"],
                    native_match=event["native_emulation"]["native_match"],
                    safe_qoq=event["verified_qoq"]["published"]
                    - event["verified_qoq"]["wrong"],
                    wrong_qoq=event["verified_qoq"]["wrong"],
                )
    report = {
        "source_scopes": {
            revision: source_scope(revision) for revision in delivery.REVISIONS
        },
        "summary": summary,
        "traces": traces,
    }
    OUT.write_text(json.dumps(report, sort_keys=True, indent=2) + "\n")
    print(f"{len(traces)} growth rollout and rollback schedules", flush=True)
    return report


if __name__ == "__main__":
    run()
