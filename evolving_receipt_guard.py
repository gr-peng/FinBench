"""Infer executable receipt checks from bounded, version-local counterexamples."""

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import cache
from itertools import product

from benchmark import stable
from campus_api import Campus, FLASH
from filing_stale_model import neighboring_receipts
from filing_verification_scheduler import issuer_panels
from native_route_bench import OUT as RESULTS
from scope_experiment import FlashBank
from scope_gate import ScopeGate

OUT = RESULTS / "evolving_receipt_guard.json"
ARCHIVE = RESULTS / "evolving_receipt_guard_responses.jsonl"
FIELDS = (
    "filing",
    "period",
    "metric",
    "frequency",
    "support",
    "transport",
    "representation",
)
GATE = ScopeGate(FIELDS)
OPTIONS = GATE.rules
REPLAYS = {
    "natural": None,
    "cached_feedback": "group",
    "single_field": "single",
    "group": "group",
    "bounded_natural": None,
    "bounded_single": "single",
    "bounded_group": "group",
    "raw_with_prior": "group",
    "differences_with_prior": "group",
}
MATCHED = {"raw_with_prior", "differences_with_prior"}
BOUNDED = {"bounded_natural", "bounded_single", "bounded_group", *MATCHED}
DEVELOPMENT = {"IBM", "INTC", "JNJ"}


def mask(names):
    return GATE.mask(names)


def bindings(code, names=FIELDS):
    return tuple(name for i, name in enumerate(names) if code & (1 << i))


@dataclass(frozen=True)
class Edition:
    name: str
    required: int
    incident: tuple[int, ...]
    edit_bound: int


EDITIONS = (
    Edition(
        "filing_binding",
        mask(("filing",)),
        (mask(("filing", "support", "transport", "representation")), 0),
        1,
    ),
    Edition(
        "period_binding",
        mask(("filing", "period")),
        (mask(("period", "metric", "frequency", "representation")), 0),
        1,
    ),
    Edition(
        "statement_binding",
        mask(("filing", "period", "metric", "frequency")),
        (mask(("metric", "frequency", "support", "transport")), 0),
        2,
    ),
    Edition(
        "portable_receipt",
        mask(("period", "metric", "frequency", "support")),
        (mask(("filing", "transport")), mask(("support", "representation")), 0),
        2,
    ),
)


def accept(guard, changed):
    return GATE.accepts(guard, changed)


def candidates(receipts, options=OPTIONS):
    return GATE.fit(receipts, options)


@cache
def distinguishing_probe(possible, allowed):
    """Maximize eliminated hypotheses in the worse branch, with a size tie-break."""
    choice = None
    score = (0, 0)
    for change in allowed:
        yes = sum(accept(guard, change) for guard in possible)
        balance = min(yes, len(possible) - yes)
        ranked = (balance, -change.bit_count())
        if balance and ranked > score:
            choice, score = change, ranked
    return choice


@cache
def worst_case_reads(possible, allowed):
    """Exact decision-tree depth for a small fixed set of candidate guards."""
    if len(possible) <= 1:
        return 0
    partitions = set()
    for change in allowed:
        left = tuple(guard for guard in possible if accept(guard, change))
        right = tuple(guard for guard in possible if not accept(guard, change))
        if left and right:
            partitions.add(tuple(sorted((left, right))))
    depths = []
    for left, right in partitions:
        branches = [worst_case_reads(branch, allowed) for branch in (left, right)]
        if None not in branches:
            depths.append(1 + max(branches))
    return min(depths, default=None)


@cache
def edit_neighborhood(previous, distance):
    return tuple(
        guard
        for guard in OPTIONS
        if any((guard ^ old).bit_count() <= distance for old in previous)
    )


@cache
def bound_challenge(tight, expanded):
    """Seek a current replay that can contradict every guard within the bound."""
    best, gain = None, 0
    for probe in sorted(OPTIONS[1:], key=lambda choice: (choice.bit_count(), choice)):
        predictions = {accept(guard, probe) for guard in tight}
        if len(predictions) == 1:
            alternatives = sum(
                accept(guard, probe) not in predictions for guard in expanded
            )
            if alternatives > gain:
                best, gain = probe, alternatives
    return best


def replay(edition, seen, options, allowed, budget):
    selected = []
    for _ in range(budget):
        possible = candidates(seen, options)
        if len(possible) <= 1:
            break
        probe = distinguishing_probe(possible, allowed)
        if probe is None:
            break
        receipt = probe, accept(edition.required, probe)
        selected.append(receipt)
        seen.append(receipt)
    return tuple(selected)


def acquire(edition, history, method, budget, options=OPTIONS):
    seen = [(diff, accept(edition.required, diff)) for diff in edition.incident]
    if method == "cached_feedback":
        seen = [*history, *seen]
    selected = ()
    style = REPLAYS[method]
    if style is not None:
        allowed = tuple(
            m for m in OPTIONS[1:] if style == "group" or m.bit_count() == 1
        )
        selected = replay(edition, seen, options, allowed, budget)
    return tuple(seen), selected


def audit_bound(edition, feedback, probes, options, expanded, remaining):
    seen = list(feedback)
    if remaining:
        tight = candidates(seen, options)
        challenge = (
            bound_challenge(tight, candidates(seen, expanded)) if tight else None
        )
        if challenge is not None:
            receipt = challenge, accept(edition.required, challenge)
            probes = (*probes, receipt)
            seen.append(receipt)
            remaining -= 1
        probes = (*probes, *replay(edition, seen, expanded, OPTIONS[1:], remaining))
    return tuple(seen), probes, not candidates(seen, options)


def data():
    anchors = tuple(
        panel[0] for _, pattern, panel in issuer_panels() if pattern == "one_notice"
    )
    return tuple(neighboring_receipts(anchors))


def aliases(label, vocabulary):
    if vocabulary == "named":
        return FIELDS
    return tuple(
        "field_" + stable("receipt-binding", label, field)[:6] for field in FIELDS
    )


def receipt_values(base, neighbor, changed):
    anchor = (
        base["accession"],
        base["period"],
        base["metric"],
        base["frequency"],
        stable(
            base["issuer"],
            base["fresh_support"]["tag"],
            str(base["fresh_support"]["ordinal"]),
        )[:12],
        "primary",
        "decimal_text",
    )
    other = (
        base["prior_support"]["accession"],
        neighbor["period"],
        "Revenue" if base["metric"] != "Revenue" else "Operating Cash Flow",
        "quarterly" if base["frequency"] == "annual" else "annual",
        stable(
            base["issuer"],
            base["prior_support"]["tag"],
            str(base["prior_support"]["ordinal"]),
        )[:12],
        "retry_alias",
        "decimal_json",
    )
    return anchor, tuple(
        other[i] if changed & (1 << i) else value for i, value in enumerate(anchor)
    )


def request(
    issuer,
    receipt_pair,
    vocabulary,
    initial_guard,
    feedback,
    bank,
    edit_bound,
    method,
    previous_space,
):
    names = aliases(issuer, vocabulary)
    examples = []
    for changed, valid in feedback:
        target, received = receipt_values(*receipt_pair, changed)
        examples.append(
            {
                "expected": dict(zip(names, target, strict=True)),
                "receipt": dict(zip(names, received, strict=True)),
                "accept": valid,
            }
        )
    visible = {
        "previous_required_equal": bindings(initial_guard, names),
        "available_fields": names,
        "examples_for_this_release": examples,
    }
    if edit_bound is not None:
        visible["release_note"] = (
            f"At most {edit_bound} equality requirements changed since the previous release. "
            "The prior deployed patch may have been imperfect."
        )
    logic_note = ""
    if method in MATCHED:
        visible["feasible_previous_rules"] = [
            bindings(guard, names) for guard in previous_space
        ]
        logic_note = (
            "The true preceding rule was one of feasible_previous_rules. Your patch must differ "
            "from at least one of those rules by no more than the stated number of additions plus removals. "
            "A rejected example requires selecting at least one differing field. An accepted example "
            "requires selecting none of its differing fields. The current deployed patch is only a suggestion. "
        )
    if method == "differences_with_prior":
        visible["examples_for_this_release"] = [
            {"different_fields": bindings(changed, names), "accept": valid}
            for changed, valid in feedback
        ]
    # Edition truth and probe selection mode are never included in the prompt.
    response = bank.get(
        "Patch a verifier used by a financial agent. A patch is a list of fields that must all match between "
        "the expected target and the received evidence. Fields outside the list may vary. Some changes are "
        "benign and some break evidence validity. Reconcile the examples and preserve checks that remain "
        "supported. Remove a previous check if a valid example now differs only on admissible fields. "
        + logic_note
        + 'Return only JSON of the form {"required_equal": ["field_name"]}. '
        "Use no fields outside available_fields. Use an empty list if no comparison is necessary.\n"
        + json.dumps(visible, sort_keys=True, separators=(",", ":"))
    )
    raw = (response["text"] or "").strip()
    if raw.startswith("```") and raw.endswith("```"):
        raw = raw.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return None, response["billing_id"]
    fields = (
        parsed.get("required_equal")
        if type(parsed) is dict and tuple(parsed) == ("required_equal",)
        else None
    )
    if not isinstance(fields, list) or any(
        type(name) is not str or name not in names for name in fields
    ):
        return None, response["billing_id"]
    chosen = mask(tuple(FIELDS[names.index(name)] for name in fields))
    return chosen, response["billing_id"]


def score(guard, edition, holdout):
    positive, false_accept, false_withhold = 0, 0, 0
    for pair in holdout:
        for changes in OPTIONS:
            expected = accept(edition.required, changes)
            request_fields, observed_fields = receipt_values(*pair, changes)
            accepted = guard is not None and all(
                request_fields[i] == observed_fields[i]
                for i in range(len(FIELDS))
                if guard & (1 << i)
            )
            positive += expected
            false_accept += accepted and not expected
            false_withhold += expected and not accepted
    return {
        "checks": len(holdout) * len(OPTIONS),
        "valid": positive,
        "false_accept": false_accept,
        "false_withhold": false_withhold,
        "exact_guard": false_accept == false_withhold == 0,
    }


def score_retained_receipts(guard, holdout):
    """Execute the gate on actual current, stale, and neighboring filing rows."""
    counts = Counter(holdout_queries=len(holdout))
    for current, neighbor in holdout:
        # Each row supplies the provenance of a real returned amount. The
        # controls present these three receipts for the very same request.
        for kind, receipt, provenance in (
            ("current", current, current["fresh_support"]),
            ("stale", current, current["prior_support"]),
            ("neighbor", neighbor, neighbor["fresh_support"]),
        ):
            fields = {
                name
                for name in ("period", "metric", "frequency")
                if receipt[name] != current[name]
            }
            if provenance["accession"] != current["fresh_support"]["accession"]:
                fields.add("filing")
            if provenance != current["fresh_support"]:
                fields.add("support")
            counts[f"{kind}_accepted"] += guard is not None and accept(
                guard, mask(fields)
            )
    return dict(counts)


def safe_rule(feasible):
    """Accept only receipts accepted by every guard still possible."""
    return GATE.compile(feasible)


def stream(pair, vocabulary, method, holdout, budget, bank):
    issuer = pair[0]["issuer"]
    accession = pair[0]["accession"]
    active = 0
    history = ()
    previous_space = (0,)
    for edition in EDITIONS:
        bound = edition.edit_bound if method in BOUNDED else None
        if method in ("incorrect_bound", "audited_bound"):
            bound = (
                min(1, edition.edit_bound)
                if edition.name == "portable_receipt"
                else edition.edit_bound
            )
        options = (
            edit_neighborhood(previous_space, bound) if bound is not None else OPTIONS
        )
        acquisition = (
            "bounded_group"
            if method in ("incorrect_bound", "audited_bound")
            else method
        )
        feedback, probes = acquire(edition, history, acquisition, budget, options)
        contradicted = False
        if method == "audited_bound" and edition.name == "portable_receipt":
            expanded = edit_neighborhood(previous_space, bound + 1)
            feedback, probes, contradicted = audit_bound(
                edition, feedback, probes, options, expanded, budget - len(probes)
            )
            options = expanded
        possible = candidates(feedback, options)
        previous = active
        if not possible:
            proposed, bill, outcome = None, None, "inconsistent_feedback"
        elif bank is None:
            proposed = min(
                possible,
                key=lambda option: (
                    (active ^ option).bit_count(),
                    option.bit_count(),
                    option,
                ),
            )
            bill, outcome = None, "accepted"
        else:
            proposed, bill = request(
                issuer,
                pair,
                vocabulary,
                previous,
                feedback,
                bank,
                bound,
                method,
                previous_space,
            )
            outcome = "accepted" if proposed in possible else "invalid_proposal"
        if outcome == "accepted":
            active = proposed
        history = feedback
        previous_space = possible
        certified = safe_rule(possible)
        yield {
            "issuer": issuer,
            "accession": accession,
            "vocabulary": vocabulary,
            "method": method,
            "edition": edition.name,
            "budget": budget,
            "billing_id": bill,
            "prior": bindings(previous),
            "deployed": bindings(active),
            "proposed": bindings(proposed) if proposed is not None else None,
            "decision": outcome,
            "ambiguity": len(possible),
            "edit_bound": bound,
            "bound_contradicted": contradicted,
            "safe_guard": bindings(certified) if certified is not None else None,
            "safe_outcome": score(certified, edition, holdout),
            "retained_receipts": score_retained_receipts(active, holdout),
            "safe_retained_receipts": score_retained_receipts(certified, holdout),
            "queries": [
                {"changed": bindings(diff), "valid": good} for diff, good in probes
            ],
            **score(active, edition, holdout),
        }


def summarize(rows, dimensions):
    groups = {}
    for row in rows:
        key = "/".join(str(row[d]) for d in dimensions)
        bucket = groups.setdefault(key, Counter())
        bucket.update(
            rounds=1,
            exact=int(row["exact_guard"]),
            calls=len(row["queries"]),
            false_accept=row["false_accept"],
            false_withhold=row["false_withhold"],
            checks=row["checks"],
            unique=int(row["ambiguity"] == 1),
            blocked=int(row["decision"] != "accepted"),
            bound_contradictions=int(row["bound_contradicted"]),
            safe_false_accept=row["safe_outcome"]["false_accept"],
            safe_false_withhold=row["safe_outcome"]["false_withhold"],
            safe_exact=int(row["safe_outcome"]["exact_guard"]),
            retained_current=row["retained_receipts"]["current_accepted"],
            retained_stale=row["retained_receipts"]["stale_accepted"],
            retained_neighbor=row["retained_receipts"]["neighbor_accepted"],
        )
    return {key: dict(value) for key, value in groups.items()}


def whole_streams(edits):
    grouped = {}
    for row in edits:
        key = row["accession"], row["vocabulary"], row["method"]
        grouped.setdefault(key, []).append(row)
    totals = {}
    for (_, vocabulary, method), trace in grouped.items():
        counts = totals.setdefault(f"{vocabulary}/{method}", Counter())
        counts.update(
            streams=1,
            all_editions_exact=int(all(r["exact_guard"] for r in trace)),
            final_exact=int(trace[-1]["exact_guard"]),
            safe_all_editions_exact=int(
                all(r["safe_outcome"]["exact_guard"] for r in trace)
            ),
        )
    return {name: dict(value) for name, value in totals.items()}


def paired_rendering(edits):
    grouped = {}
    for row in edits:
        if row["method"] in MATCHED:
            key = row["accession"], row["vocabulary"], row["edition"]
            grouped.setdefault(key, {})[row["method"]] = row
    totals = {}
    for (_, vocabulary, edition), pair in grouped.items():
        raw = pair["raw_with_prior"]
        difference = pair["differences_with_prior"]
        assert raw["queries"] == difference["queries"]
        assert raw["safe_guard"] == difference["safe_guard"]
        raw_exact = raw["exact_guard"]
        difference_exact = difference["exact_guard"]
        same_prior = raw["prior"] == difference["prior"]
        counts = totals.setdefault(f"{vocabulary}/{edition}", Counter())
        counts.update(
            paired=1,
            same_displayed_prior=int(same_prior),
            raw_exact=int(raw_exact),
            differences_exact=int(difference_exact),
            same_prior_raw_only=int(same_prior and raw_exact and not difference_exact),
            same_prior_differences_only=int(
                same_prior and difference_exact and not raw_exact
            ),
        )
    return {name: dict(value) for name, value in totals.items()}


def run(live=False, model=True, workers=1):
    fixtures = data()
    train = tuple(pair for pair in fixtures if pair[0]["issuer"] in DEVELOPMENT)
    holdout = tuple(pair for pair in fixtures if pair[0]["issuer"] not in DEVELOPMENT)
    if not train or not holdout:
        raise ValueError("Need disjoint issuer sets for editing and evaluation")
    procedural = [
        row
        for pair, method, budget in product(
            train[:1], (*REPLAYS, "incorrect_bound", "audited_bound"), range(7)
        )
        for row in stream(pair, "named", method, holdout, budget, None)
    ]
    first = EDITIONS[0]
    first_feedback, _ = acquire(first, (), "natural", 0)
    first_space = candidates(first_feedback, edit_neighborhood((0,), first.edit_bound))
    result = {
        "procedural": summarize(procedural, ("method", "budget", "edition")),
        "procedural_rows": procedural,
        "train": [p[0]["accession"] for p in train],
        "holdout": [p[0]["accession"] for p in holdout],
        "train_issuers": sorted({p[0]["issuer"] for p in train}),
        "holdout_issuers": sorted({p[0]["issuer"] for p in holdout}),
        "first_release_worst_case_reads": {
            "candidate_count": len(first_space),
            "single": worst_case_reads(
                first_space, tuple(m for m in OPTIONS if m.bit_count() == 1)
            ),
            "group": worst_case_reads(first_space, OPTIONS[1:]),
        },
        "fixed_guard_baselines": {
            name: {edition.name: score(guard, edition, holdout) for edition in EDITIONS}
            for name, guard in (
                ("accept_all", 0),
                ("filing_only", mask(("filing",))),
                ("exact_all_fields", OPTIONS[-1]),
            )
        },
    }
    if model:
        bank = FlashBank(
            Campus(FLASH) if live else None,
            cache_path=ARCHIVE,
            label="evolving_receipt_guard",
            ordinary_limit=160,
        )
        work = tuple(product(train, ("named", "opaque"), REPLAYS, (3,)))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            traces = list(
                pool.map(
                    lambda args: list(stream(*args[:3], holdout, args[3], bank)), work
                )
            )
        edits = [row for trace in traces for row in trace]
        result["model"] = summarize(edits, ("vocabulary", "method", "edition"))
        result["model_rows"] = edits
        result["whole_streams"] = whole_streams(edits)
        result["paired_rendering"] = paired_rendering(edits)
    OUT.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n")
    print(
        json.dumps(
            {"procedural": result["procedural"], "model": result.get("model")},
            sort_keys=True,
        ),
        flush=True,
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--protocol-only", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    run(live=args.live, model=not args.protocol_only, workers=args.workers)
