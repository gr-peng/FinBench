"""Expand a cash-flow edit surface only when a verified replay contradicts its projection."""

import argparse
import datetime as dt
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from functools import cache

import edgartools_cashflow as cash
from benchmark import stable
from campus_api import Campus, FLASH
from edgartools_alias_audit import public_views
from edgartools_cashflow_render import compile_plan
from edgartools_patch_space import CASH_DISCOVERABLE, CASH_FIELDS, InvalidEdit
from native_route_bench import OUT as RESULTS
from scope_experiment import FlashBank
from surface_refinement import conflicts, smallest_extensions

OUT = RESULTS / "edgartools_surface_refinement.json"
ARCHIVE = RESULTS / "edgartools_surface_responses.jsonl"
BASE = CASH_FIELDS | {"numeric_value"}
ANSWER_BUDGET = 2
CONDITIONS = (
    "natural_minimum",
    "natural_union",
    "independent_minimum",
    "independent_full",
    "independent_frozen",
)


@dataclass(frozen=True, eq=False)
class CashView:
    ticker: str
    accession: str
    end: str
    period: str
    fact: dict
    components: tuple
    changes: tuple = ()
    provenance: str = "SEC Companyfacts"
    donor: str | None = None

    @property
    def key(self):
        return stable(
            "surface/edgar",
            self.ticker,
            self.accession,
            self.end,
            json.dumps(self.changes, default=str),
        )[:16]

    @property
    def fields(self):
        # Comparable SDK metadata is the capability envelope. The fiscal-window
        # coordinates have no privileged status inside the discovery algorithm.
        known = self.fact.keys() & (CASH_FIELDS | CASH_DISCOVERABLE)
        for row in self.components:
            known &= row.keys()
        return known | {"numeric_value"}

    def project(self, fields):
        roles = []
        for name in sorted(fields):
            fact_value = None if name == "numeric_value" else self.fact[name]
            roles.append(
                (name, fact_value, tuple(row[name] for row in self.components))
            )
        return tuple(roles)

    def difference(self, other):
        return {
            name
            for name in self.fields & other.fields
            if self.project({name}) != other.project({name})
        }

    @cache
    def execute(self, patch=None, version="before"):
        tool = cash.compile_lookup(version, patch)()
        indexed = cash.populate(tool, self.ticker, self.accession, self.end)
        for index, key, value in self.changes:
            if index == -1:
                tool._suppress_warnings = True
                target = tool.get_fact(cash.CONTINUING, self.period)
            else:
                target = indexed[cash.DISCONTINUED][index]
            setattr(target, key, value)
        result = tool.get_concept(cash.GROUP, self.period, "USD", return_metadata=True)
        return result["value"] if result is not None else None

    def modify(self, index, key, value, source, donor=None):
        if index == -1:
            return replace(
                self,
                fact={**self.fact, key: value},
                changes=((-1, key, value),),
                provenance=source,
                donor=donor,
            )
        rows = list(self.components)
        rows[index] = {**rows[index], key: value}
        return replace(
            self,
            components=tuple(rows),
            changes=((index, key, value),),
            provenance=source,
            donor=donor,
        )


@dataclass(frozen=True)
class Receipt:
    view: CashView
    amount: int | None

    @property
    def action(self):
        return "missing" if self.amount is None else "retain"

    def visible(self, fields):
        base = {k: self.view.fact[k] for k in sorted(fields - {"numeric_value"})}
        rows = [{k: row[k] for k in sorted(fields)} for row in self.view.components]
        return {
            "call_id": self.view.key,
            "candidate_fact": base,
            "discontinued_facts": rows,
            "deployed_amount": self.view.fact["numeric_value"],
            "verified_action": self.action,
            "verified_amount": self.amount,
        }


def certify(view):
    amount = view.execute(version="after")
    if amount is not None and amount != view.fact["numeric_value"]:
        raise ValueError(
            "A guard replay must either retain or reject the candidate fact"
        )
    return Receipt(view, amount)


def load_views():
    return tuple(
        CashView(
            r["ticker"],
            r["accession"],
            r["end"],
            r["label"],
            vars(r["selected"]).copy(),
            tuple(vars(f).copy() for f in r["discontinued"]),
        )
        for r in public_views()
    )


def natural_probes(anchor, views):
    menu = [
        view
        for view in views
        if view.ticker == anchor.ticker and view.key != anchor.key
    ]
    return sorted(
        menu,
        key=lambda row: (
            row.project(BASE) != anchor.project(BASE),
            len(anchor.difference(row)),
            row.key,
        ),
    )


def coordinate_probes(anchor, natural_menu):
    """Construct one-field interventions using value donors from public aliases."""
    aliases = [v for v in natural_menu if v.project(BASE) == anchor.project(BASE)]
    probes = []
    for field in sorted(anchor.fields - BASE):
        donor = next((v for v in aliases if v.fact[field] != anchor.fact[field]), None)
        if donor is not None:
            probes.append(
                anchor.modify(
                    -1,
                    field,
                    donor.fact[field],
                    "single-field controlled replay",
                    donor.key,
                )
            )
    return probes


def choose_probes(anchor, views, independent):
    natural = natural_probes(anchor, views)
    if independent:
        selected = coordinate_probes(anchor, natural)
        return [*selected, *natural][:ANSWER_BUDGET]
    return natural[:ANSWER_BUDGET]


def query_model(bank, observations, exposed, previous=None):
    matchable = exposed - {"concept", "is_dimensioned", "numeric_value"}
    receipt = [r.visible(exposed) for r in observations]
    prompt = (
        "Repair a data lookup that returns a candidate operating cash flow amount. "
        "A verified action 'missing' requires returning no amount; 'retain' requires keeping the candidate. "
        "Use the verified replays to form a rule that transfers to other reports. The target selects which "
        "candidate facts are subject to the rule. 'continuing' selects continuing operations, 'total' selects the "
        "reported total, and 'all' selects both. when='matching' means reject the candidate when at least one "
        "discontinued fact meets the condition; 'always' and 'never' require no such fact. match is a list of fields "
        "whose values must equal the corresponding candidate fact. The available match fields are "
        + ", ".join(sorted(matchable))
        + ". value is 'nonzero', 'known', or 'any', applied to a discontinued "
        "fact's numeric_value. exclude_dimensioned is a Boolean row filter. If the rule does not reject the "
        "candidate, keep its amount. Return a JSON array of up to two alternative rule objects in preference order, "
        "with keys target, when, match, value, exclude_dimensioned. Include no prose.\nVerified replays:\n"
        + json.dumps(receipt, sort_keys=True, default=str)
    )
    if previous is not None:
        prompt += (
            "\nReview this earlier rule against the verified replays and propose a general revision. "
            + json.dumps(previous, sort_keys=True)
        )
    response = bank.get(prompt)
    text = (response.get("text") or "").strip()
    if text.startswith("```") and text.endswith("```"):
        text = text.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        payload = None
    candidates = []
    if isinstance(payload, list):
        for plan in payload[:2]:
            try:
                guard = compile_plan(plan, matchable=matchable)
            except InvalidEdit:
                continue
            candidates.append({"plan": plan, "guard": guard})
    return candidates, {
        "billing_id": response["billing_id"],
        "usage": response["usage"],
        "finish_reason": response["finish_reason"],
    }


def heldout_stress(anchor):
    pos = next(
        i
        for i, row in enumerate(anchor.components)
        if row["period_start"] == anchor.fact["period_start"]
        and row["period_end"] == anchor.fact["period_end"]
        and row["unit"] == anchor.fact["unit"]
        and row["numeric_value"] not in (0, None)
    )
    original = anchor.components[pos]
    return [
        anchor.modify(pos, key, value, "held-out controlled replay")
        for key, value in (
            ("period_start", original["period_start"] + dt.timedelta(days=1)),
            ("period_end", original["period_end"] + dt.timedelta(days=1)),
            ("unit", "EUR"),
            ("is_dimensioned", True),
            ("numeric_value", 0),
            ("numeric_value", None),
        )
    ]


def scores(patch, heldout):
    correct = total = regressions = 0
    for item in heldout:
        try:
            observed = item.view.execute(patch)
        except (AttributeError, IndexError, TypeError, ValueError):
            observed = "invalid execution"
        total += 1
        correct += observed == item.amount
        regressions += item.view.fact["numeric_value"] == item.amount != observed
    return {"correct": correct, "total": total, "regressions": regressions}


def evaluate(bank, incident, pool, heldout, stress, condition):
    independent = condition.startswith("independent")
    menu = choose_probes(incident.view, pool, independent)
    exposures = [incident]
    history = []
    for view in menu:
        item = certify(view)
        exposures.append(item)
        history.append(
            {
                "call": view.key,
                "provenance": view.provenance,
                "donor": view.donor,
                "changed_fields": sorted(incident.view.difference(view)),
                "action": item.action,
            }
        )
    witnessed = conflicts(exposures, BASE)
    extensions = smallest_extensions(witnessed)
    if condition == "independent_full":
        fields = set(incident.view.fields)
    elif condition == "independent_frozen" or not extensions:
        fields = set(BASE)
    elif condition == "natural_union":
        fields = BASE | {f for option in extensions for f in option}
    else:
        fields = BASE | set(extensions[0])
    chosen = response = None
    candidates = []
    if not conflicts(exposures, fields):
        candidates, response = query_model(bank, exposures, fields)
        for candidate in candidates:
            try:
                compatible = all(
                    item.view.execute(candidate["guard"]) == item.amount
                    for item in exposures
                )
            except (AttributeError, IndexError, TypeError, ValueError):
                compatible = False
            if compatible:
                chosen = candidate
                break
    patch = chosen["guard"] if chosen else None
    empirical = scores(patch, heldout)
    controlled = scores(patch, stress)
    return {
        "incident": incident.view.key,
        "accession": incident.view.accession,
        "issuer": incident.view.ticker,
        "condition": condition,
        "replays": history,
        "added_fields": sorted(fields - BASE),
        "certificates": [
            {"left": left, "right": right, "differences": sorted(keys)}
            for left, right, keys in witnessed
        ],
        "minimum_extensions": extensions,
        "candidates": candidates,
        "chosen": chosen,
        "response": response,
        "authentic_holdout": empirical,
        "controlled_holdout": controlled,
        "exact": chosen is not None
        and empirical["correct"] == empirical["total"]
        and controlled["correct"] == controlled["total"],
    }


def benchmark():
    views = load_views()
    audited = [certify(view) for view in views]
    for receipt in audited:
        if receipt.amount is not None:
            continue
        other_issuer = [
            item for item in audited if item.view.ticker != receipt.view.ticker
        ]
        stress_anchor = next(
            item.view for item in other_issuer if item.action == "missing"
        )
        yield receipt, views, other_issuer, [
            certify(view) for view in heldout_stress(stress_anchor)
        ]


def run(live=False, workers=1):
    cash.verify_sources()
    tasks = [(*row, condition) for row in benchmark() for condition in CONDITIONS]
    bank = FlashBank(
        Campus(FLASH) if live else None,
        cache_path=ARCHIVE,
        label="edgartools_surface_refinement",
        ordinary_limit=512,
    )
    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(lambda args: evaluate(bank, *args), tasks))
    summary = {}
    for condition in CONDITIONS:
        trials = [row for row in rows if row["condition"] == condition]
        summary[condition] = {
            "episodes": len(trials),
            "deployments": sum(row["chosen"] is not None for row in trials),
            "certified_conflicts": sum(bool(row["certificates"]) for row in trials),
            "exact": sum(row["exact"] for row in trials),
            "surface_choices": {
                "+".join(keys): n
                for keys, n in Counter(
                    tuple(row["added_fields"]) for row in trials
                ).items()
            },
            **{
                kind: {
                    field: sum(row[kind][field] for row in trials)
                    for field in ("correct", "total", "regressions")
                }
                for kind in ("authentic_holdout", "controlled_holdout")
            },
        }
    OUT.write_text(
        json.dumps(
            {
                "summary": summary,
                "natural_catalog_minimum": smallest_extensions(
                    conflicts([certify(view) for view in load_views()], BASE)
                ),
                "rows": rows,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    print(json.dumps(summary, sort_keys=True), flush=True)
    return summary


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--live", action="store_true")
    cli.add_argument("--workers", type=int, default=1)
    args = cli.parse_args()
    run(live=args.live, workers=args.workers)
