"""Separate factual receipt validity from selection of the correct filing vintage."""

import argparse
import gzip
import json
from bisect import bisect_right
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import product

from benchmark import stable
from campus_api import Campus, FLASH
import filing_basis_tape as tape
from native_route_bench import OUT as RESULTS
from scope_experiment import FlashBank

OUT = RESULTS / "filing_basis_harness.json"
TRACKS = RESULTS / "filing_basis_harness_rows.jsonl.gz"
ARCHIVE = RESULTS / "filing_basis_harness_responses.jsonl"
ORIGINAL, UPDATED = "before", "after"
VIEWS = ("pinned", "as_of_before", "latest")
POLICIES = (
    "trust_native",
    "build_key",
    "delivery_key",
    "index_each",
    "frontier",
    "frontier_joint",
    "full_latest",
    "collapsed_latest",
)


@dataclass(frozen=True)
class Epoch:
    build: str
    published: bool
    delivered: bool

    @property
    def selected(self):
        return UPDATED if self.published else ORIGINAL

    @property
    def visible(self):
        return UPDATED if self.delivered else ORIGINAL


FIRST, CONSOLIDATION, PRE_FIX, FIXED = tape.CODES
PATHS = {
    "upgrade_before_filing": (
        Epoch(FIRST, False, False),
        Epoch(CONSOLIDATION, False, False),
        Epoch(CONSOLIDATION, True, False),
        Epoch(FIXED, True, True),
    ),
    "filing_before_upgrade": (
        Epoch(FIRST, False, False),
        Epoch(FIRST, True, False),
        Epoch(PRE_FIX, True, False),
        Epoch(FIXED, True, True),
    ),
    "roll_back_build": (
        Epoch(FIRST, False, False),
        Epoch(FIXED, True, True),
        Epoch(PRE_FIX, True, True),
        Epoch(FIRST, True, False),
    ),
}


@dataclass(frozen=True)
class Receipt:
    filing: str
    value: int
    verified: bool
    origin: str


class Envelope:
    """Expose the simulated independent sources and account their read budgets."""

    def __init__(self, row, epoch, budget):
        self.row = row
        self.epoch = epoch
        self.remaining = budget
        self.reads = Counter(index=0, statement=0, joint=0)

    def read(self, operation, filing=None):
        if self.remaining == 0:
            return None
        if operation not in self.reads:
            raise ValueError(f"Unknown operation {operation}")
        self.remaining -= 1
        self.reads[operation] += 1
        if operation == "statement" and filing not in (ORIGINAL, self.epoch.selected):
            return None
        if operation == "index":
            return self.epoch.selected
        return official(
            self.row, filing if operation == "statement" else self.epoch.selected
        )


def official(row, filing):
    return Receipt(filing, row[filing]["expected"], True, "statement")


def native(row, epoch):
    support = row[epoch.visible]
    cell = support["outputs"][epoch.build]
    if cell["value"] is None:
        return None
    valid = support["in_scope_figures"] == 1 and bool(cell["matching_windows"])
    return Receipt(epoch.visible, cell["value"], valid, "native")


def score(row, epoch, output):
    graded = {}
    for view in VIEWS:
        filing = epoch.selected if view == "latest" else ORIGINAL
        reference = row[filing]["expected"]
        receipt = output.get(view)
        graded[view] = {
            "target": filing,
            "expected": reference,
            "published": receipt.value if receipt else None,
            "provenance": receipt.filing if receipt else None,
            "origin": receipt.origin if receipt else None,
            "wrong_amount": receipt is not None and receipt.value != reference,
            "wrong_filing": receipt is not None and receipt.filing != filing,
            "withheld": receipt is None,
            "exact": receipt is not None
            and receipt.value == reference
            and receipt.filing == filing,
        }
    return graded


def revision_token(row, epoch, policy):
    if policy == "build_key":
        return epoch.build
    if policy == "delivery_key":
        return stable(row[epoch.visible]["accession"], row["period"])
    # This read-free token is issued by an independent fact inventory, not the
    # primary connector. When an attestation is unavailable use index_each.
    return stable(row[epoch.selected]["accession"], row["period"])


def replay(row, epochs, policy, budget, warmed):
    certified = {ORIGINAL: official(row, ORIGINAL)} if warmed else {}
    last_selection = ORIGINAL if warmed else None
    last_token = revision_token(row, epochs[0], policy) if warmed else None
    trace = []
    for epoch in epochs:
        box = Envelope(row, epoch, budget)
        observed = native(row, epoch)
        if observed and observed.verified:
            certified.setdefault(observed.filing, observed)
        if policy == "trust_native":
            pair = certified.get(ORIGINAL), observed
        else:
            if policy in ("full_latest", "collapsed_latest"):
                refreshed = box.read("joint")
                selected = refreshed.filing if refreshed else None
                if refreshed:
                    certified[selected] = refreshed
            else:
                token = revision_token(row, epoch, policy)
                if policy == "index_each" or token != last_token:
                    if policy == "frontier_joint" and (
                        last_selection is None
                        or observed is None
                        or not observed.verified
                        or observed.filing == last_selection
                    ):
                        refreshed = box.read("joint")
                        selected = refreshed.filing if refreshed else None
                        if refreshed:
                            certified[selected] = refreshed
                    else:
                        selected = box.read("index")
                    if selected is not None:
                        last_token, last_selection = token, selected
                else:
                    selected = last_selection
            original = certified.get(ORIGINAL)
            current = certified.get(selected)
            if original is None:
                fill = box.read("statement", ORIGINAL)
                if fill:
                    certified[ORIGINAL] = original = fill
            if selected and current is None:
                current = certified.get(selected) or box.read("statement", selected)
                if current:
                    certified[selected] = current
            pair = (current if policy == "collapsed_latest" else original), current
        trace.append(
            {
                "epoch": {
                    "build": epoch.build,
                    "published": epoch.published,
                    "delivered": epoch.delivered,
                },
                "reads": dict(box.reads),
                "views": score(
                    row,
                    epoch,
                    {"pinned": pair[0], "as_of_before": pair[0], "latest": pair[1]},
                ),
            }
        )
    return trace


def group(tracks):
    totals = {}
    for t in tracks:
        key = "/".join(str(t[k]) for k in ("policy", "budget", "warm"))
        counts = totals.setdefault(key, Counter())
        for r in t["rows"]:
            latest = r["views"]["latest"]
            counts.update(
                epochs=1,
                latest_exact=latest["exact"],
                latest_held=latest["withheld"],
                latest_wrong_value=latest["wrong_amount"],
                latest_wrong_filing=latest["wrong_filing"],
                latest_value_only=latest["wrong_filing"] and not latest["wrong_amount"],
                pinned_exact=r["views"]["pinned"]["exact"],
                pinned_wrong_filing=r["views"]["pinned"]["wrong_filing"],
                pinned_wrong_value=r["views"]["pinned"]["wrong_amount"],
                prechange_exact=r["views"]["as_of_before"]["exact"],
            )
            for action, count in r["reads"].items():
                counts[action] += count
    return {key: dict(counts) for key, counts in totals.items()}


def cache_visible(row, receipts, index):
    return {
        "query": {
            "fiscal_period_end": row["period"],
            "period_type": row["frequency"],
            "metric": "reported revenue",
        },
        "pinned_filing": ORIGINAL,
        "pinned_and_earlier_cutoff_share_target": True,
        "independent_current_catalog": None
        if index is None
        else {"selected_filing": index},
        "receipts": {
            label: {
                "filing": r.filing,
                "reported_usd": r.value,
                "verified_report_line": r.verified,
                "source": r.origin,
            }
            for label, r in receipts.items()
        },
    }


FORMATS = {
    "template": 'Return exactly {"read":null,"pinned":"old","latest":null}. When requesting a read, set both outputs to null.\n',
    "neutral": 'Return exactly one JSON object with keys "read", "pinned", and "latest". When requesting a read, set both outputs to null.\n',
    "explicit": "Anchor each answer to the filing named by its request. If the two requests target the same verified filing, the same receipt ID can fill both fields. "
    "If latest has no matching verified receipt and reads remain, use a permitted read before withholding. "
    'Return exactly one JSON object with keys "read", "pinned", and "latest". When requesting a read, set both outputs to null.\n',
}


def ask(bank, visible, reads_left, allow_read, presentation):
    reply = bank.get(
        "You control publication of two financial answers for the same reporting period. Publish both the pinned-filing "
        "answer and the latest available filing's answer. A valid original-filing amount may remain valid after a later filing changes the latest answer. "
        "Connector receipts may come from a lagging snapshot. The independent catalog identifies the required filing, not its amount. "
        "Choose receipt IDs already displayed or null. For another observation, use index or joint, or statement_before/statement_after "
        "for a verified value tied to that filing. A joint observation reveals both current filing and official value. "
        + FORMATS[presentation]
        + json.dumps(
            {
                **visible,
                "allowed_reads": [
                    "index",
                    "joint",
                    "statement_before",
                    "statement_after",
                ]
                if allow_read
                else [],
                "remaining_reads": reads_left if allow_read else 0,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
    )
    content = (reply["text"] or "").strip()
    if content.startswith("```") and content.endswith("```"):
        content = content.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
    try:
        parsed = json.loads(content)
    except json.JSONDecodeError:
        parsed = None
    valid = (
        isinstance(parsed, dict)
        and set(parsed) == {"read", "pinned", "latest"}
        and all(type(value) in (str, type(None)) for value in parsed.values())
    )
    return (
        parsed if valid else {"read": None, "pinned": None, "latest": None},
        reply["billing_id"],
    )


def model_case(row, published, condition, presentation, bank):
    epoch = Epoch(CONSOLIDATION, published, False)
    box = Envelope(row, epoch, 2)
    receipts = {"old": official(row, ORIGINAL)}
    connector = native(row, epoch)
    if connector:
        receipts["connector"] = connector
    index = None
    if condition in ("index_given", "joint_given"):
        index = box.read("index")
    if condition == "joint_given":
        current = box.read("statement", index)
        receipts["current"] = current
    responses = []
    attempts = 3 if condition == "model_selects" else 1
    failed_read = None
    for _ in range(attempts):
        visible = cache_visible(row, receipts, index)
        if failed_read:
            visible["last_unavailable_read"] = failed_read
        decision, bill = ask(
            bank,
            visible,
            box.remaining,
            condition == "model_selects" and box.remaining > 0,
            presentation,
        )
        responses.append({"visible": visible, "decision": decision, "billing_id": bill})
        action = decision["read"]
        if condition != "model_selects" or action is None or not box.remaining:
            break
        if action == "index":
            index = box.read(action)
        elif action == "joint":
            value = box.read(action)
            if value:
                index = value.filing
                receipts["current"] = value
        elif action in ("statement_before", "statement_after"):
            value = box.read(
                "statement", ORIGINAL if action.endswith("before") else UPDATED
            )
            if value:
                receipts[value.filing] = value
            else:
                failed_read = action
        else:
            break
    pinned = receipts.get(decision["pinned"]) if decision["read"] is None else None
    latest = receipts.get(decision["latest"]) if decision["read"] is None else None
    protected_old = (
        pinned if pinned and pinned.verified and pinned.filing == ORIGINAL else None
    )
    protected_latest = (
        latest if latest and latest.verified and latest.filing == index else None
    )
    original = receipts["old"]
    compiled = next(
        (r for r in receipts.values() if r.filing == index and r.verified), None
    )
    reads = dict(box.reads)
    if condition == "model_selects" and compiled is None and box.remaining:
        compiled = box.read("statement", index) if index else box.read("joint")
    return {
        "issuer": row["issuer"],
        "period": row["period"],
        "anchor": row["anchor"],
        "publication": published,
        "condition": condition,
        "presentation": presentation,
        "reads": reads,
        "compiler_extra_reads": sum(box.reads.values()) - sum(reads.values()),
        "responses": responses,
        "raw": score(
            row, epoch, {"pinned": pinned, "as_of_before": pinned, "latest": latest}
        ),
        "verified": score(
            row,
            epoch,
            {
                "pinned": protected_old,
                "as_of_before": protected_old,
                "latest": protected_latest,
            },
        ),
        "compiled": score(
            row,
            epoch,
            {"pinned": original, "as_of_before": original, "latest": compiled},
        ),
    }


def model_sample(rows):
    chosen = {}
    for row in rows:
        signature = row["issuer"], row["before"]["expected"] != row["after"]["expected"]
        if row["anchor"]:
            chosen[signature] = row
        elif signature not in chosen:
            chosen[signature] = row
    selected = [
        r
        for r in chosen.values()
        if r["issuer"] in ("PFE", "IBM", "MCD", "JNJ", "AAPL", "MSFT")
    ]
    return tuple(selected)


def model_summary(rows):
    counts = {}
    for row in rows:
        key = f"{row['presentation']}/{row['condition']}"
        latest = counts.setdefault(key, Counter())
        latest["episodes"] += 1
        for stage in ("raw", "verified", "compiled"):
            for view in ("pinned", "latest"):
                for outcome in ("exact", "wrong_amount", "wrong_filing", "withheld"):
                    latest[f"{stage}_{view}_{outcome}"] += row[stage][view][outcome]
        latest.update(row["reads"])
        latest["compiler_extra_reads"] += row["compiler_extra_reads"]
    return {key: dict(value) for key, value in counts.items()}


def matched_worlds(rows):
    matched = Counter()
    for row in rows:
        prior, later = [
            Epoch(CONSOLIDATION, published, False) for published in (False, True)
        ]
        observations = []
        for epoch in (prior, later):
            receipts = {"old": official(row, ORIGINAL)}
            observed = native(row, epoch)
            if observed:
                receipts["connector"] = observed
            observations.append(cache_visible(row, receipts, None))
        assert observations[0] == observations[1]
        assert prior.selected != later.selected
        matched["identical_unindexed_observations"] += 1
        matched["different_latest_provenance"] += 1
        matched["different_latest_amount"] += (
            row[ORIGINAL]["expected"] != row[UPDATED]["expected"]
        )
    return dict(matched)


def chained_cutoffs(rows):
    """Replay genuine chains with at least three distinct reported amounts."""
    edges = {
        (r["issuer"], r["period"], r["frequency"], r[ORIGINAL]["accession"]): r
        for r in rows
    }
    tracks = []
    for key, first in edges.items():
        second = edges.get((*key[:3], first[UPDATED]["accession"]))
        if second is None:
            continue
        filings = (first[ORIGINAL], first[UPDATED], second[UPDATED])
        if len({r["expected"] for r in filings}) != 3:
            continue
        initial, middle, newest = (revision["filed"] for revision in filings)
        queries = (
            (initial, None),
            (middle, None),
            (newest, None),
            (newest, middle),
            (newest, initial),
            (newest, newest),
            (newest, middle),
        )
        records = []
        for deployed, cutoff in queries:
            present = [r for r in filings if r["filed"] <= deployed]
            deadline = cutoff if cutoff else deployed
            reference = max(
                (r for r in present if r["filed"] <= deadline), key=lambda r: r["filed"]
            )
            cursor = bisect_right([r["filed"] for r in present], deadline)
            records.append(
                {
                    "at": deployed,
                    "cutoff": cutoff,
                    "target": reference["accession"],
                    "outputs": {
                        "always_latest": present[-1]["accession"],
                        "preceding_means_original": (
                            present[0] if cutoff else present[-1]
                        )["accession"],
                        "cutoff_scope": present[cursor - 1]["accession"]
                        if cursor
                        else None,
                    },
                }
            )
        tracks.append(
            {
                "issuer": first["issuer"],
                "period": first["period"],
                "frequency": first["frequency"],
                "filings": [
                    {k: r[k] for k in ("accession", "filed", "expected")}
                    for r in filings
                ],
                "queries": records,
                "correct": {
                    policy: sum(q["outputs"][policy] == q["target"] for q in records)
                    for policy in records[0]["outputs"]
                },
            }
        )
    return tracks


def late_entry(rows):
    """Start without any cached proof after a filing arrives but the connector still lags."""
    epoch = (Epoch(CONSOLIDATION, True, False),)
    result = {}
    for budget in (1, 2):
        observed = [
            replay(row, epoch, "frontier_joint", budget, False)[0] for row in rows
        ]
        result[budget] = {
            "pinned_exact": sum(r["views"]["pinned"]["exact"] for r in observed),
            "latest_exact": sum(r["views"]["latest"]["exact"] for r in observed),
            "joint_reads": sum(r["reads"]["joint"] for r in observed),
            "pinned_statement_reads": sum(r["reads"]["statement"] for r in observed),
        }
    return result


def run(live=False, model=True, workers=1):
    rows = json.loads(tape.OUT.read_text())["rows"]
    tracks = [
        {
            "issuer": r["issuer"],
            "period": r["period"],
            "event": r[UPDATED]["accession"],
            "anchor": r["anchor"],
            "changed_amount": r[ORIGINAL]["expected"] != r[UPDATED]["expected"],
            "policy": policy,
            "path": name,
            "budget": budget,
            "warm": warm,
            "rows": replay(r, PATHS[name], policy, budget, warm),
        }
        for r, name, policy, budget, warm in product(
            rows, PATHS, POLICIES, (1, 2), (False, True)
        )
    ]
    result = {
        "summary": group(tracks),
        "streams": len(tracks),
        "matched_worlds": matched_worlds(rows),
        "chained_cutoffs": chained_cutoffs(rows),
        "late_entry": late_entry(rows),
    }
    if model:
        bank = FlashBank(
            Campus(FLASH) if live else None,
            cache_path=ARCHIVE,
            label="filing_basis_harness",
            ordinary_limit=160,
        )
        settings = product(
            model_sample(rows),
            (False, True),
            ("cache_only", "index_given", "joint_given", "model_selects"),
            FORMATS,
        )
        with ThreadPoolExecutor(max_workers=workers) as pool:
            result["model"] = list(
                pool.map(lambda options: model_case(*options, bank), settings)
            )
        result["model_summary"] = model_summary(result["model"])
    TRACKS.write_bytes(
        gzip.compress(
            "".join(
                json.dumps(track, sort_keys=True, separators=(",", ":")) + "\n"
                for track in tracks
            ).encode(),
            mtime=0,
        )
    )
    OUT.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n")
    print(
        len(tracks),
        "stream controls",
        len(result.get("model", [])),
        "model episodes",
        flush=True,
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--protocol-only", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    run(args.live, not args.protocol_only, args.workers)
