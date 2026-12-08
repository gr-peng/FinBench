"""Freeze executable source-selection edits on AAPL morning and evaluate them without future labels."""

import argparse
from collections import Counter
from contextlib import closing
import json
import sqlite3

import market_origin_data as data
import market_tick_policy as campus
from market_tick_transfer import lookup
from receipt_interface_repair import scalar

PROTOCOL = data.PROTOCOL
RESPONSES = data.origin.data.RESULTS / "origin_acquisition_responses.jsonl"
FROZEN = data.origin.data.RESULTS / "origin_acquisition_programs.json"
OUT = data.origin.data.RESULTS / "origin_acquisition_benchmark.json"
DIGESTS = data.origin.data.RESULTS / "origin_acquisition_replay_sha256.json"
PENALTIES = (100, 1000, 5000)
NAMES = (
    "elapsed",
    "shares",
    "side",
    "price",
    "penalty",
    "have_market",
    "have_history",
    "move",
    "history",
)
PARENT = {"action": "4"}
CERTIFY = {
    "action": "CASE WHEN :have_history=0 THEN 3 WHEN :history=1 THEN 0 ELSE 4 END"
}
ARMS = ("blind", "aggregate", "examples", "both")
BRIEFS = (
    "Edit the deployed program that chooses sources for a financial execution-verification agent.",
    "Maintain a reusable harness that decides what record to retrieve and when to answer for a newly reported market fill.",
)
CONTRACT = (
    ' Return one JSON object {"action":"one SQLite scalar expression returning integer 0..4"}. '
    "For this visible fill, was its exact resting order admitted at or after the latest quarter-hour checkpoint? "
    "0 emits old (admitted before); 1 emits fresh. A wrong answer costs :penalty (100, 1000 or 5000). "
    "2 pays 1 for the previous market execution price; after purchase :have_market=1 and :move is sign(previous minus current), -1/0/1, or 2 if unavailable. "
    "3 pays 3 for the earliest earlier visible execution of the same order ID; after purchase :have_history=1 and :history is 1 if that execution predates the checkpoint, 0 if it was at or after it, -1 if none is indexed. "
    "4 pays 20 to return the original admission's exact answer, or unresolved if unavailable. "
    "You can obtain each intermediate source at most once in either order; then this same expression runs again. Buying a duplicate or returning an invalid action triggers the charged archive fallback. "
    "All stages see :elapsed (whole seconds since quarter hour, 0..899), :shares (executed size), :side (+1 buyer-side resting, -1 seller-side resting), :price (dollars times 10000) and :penalty. "
    "Unpurchased stages have :have_market=0, :have_history=0 as applicable and unrevealed values are -2. There is no inter-request memory in this deployment. "
    "Minimize charged reads plus wrong-answer penalties on scored requests. For unmatched original records the judge separately records unresolved claims and expenses. "
    "Use integer arithmetic, comparisons, CASE, AND/OR, MIN/MAX. Current program always returns 4."
)


def public(fill, penalty):
    return dict(
        elapsed=fill.time % data.QUARTER // 1_000_000_000,
        shares=fill.shares,
        side=fill.side,
        price=fill.price,
        penalty=penalty,
        have_market=0,
        have_history=0,
        move=-2,
        history=-2,
    )


def training_feedback(rows):
    labelled = [r for r in rows if r.label is not None]
    aggregate = {}
    for name, sub in (
        ("all", labelled),
        ("first_minute", [r for r in labelled if r.time % data.QUARTER < data.MINUTE]),
    ):
        aggregate[name] = dict(
            n=len(sub),
            old=sum(r.label == 0 for r in sub),
            history_before=sum(r.history == 1 for r in sub),
            same_previous_price=sum(r.move == 0 for r in sub),
        )
    examples = []
    for hist, label in ((1, 0), (0, 0), (0, 1), (-1, 0), (-1, 1)):
        r = next((r for r in labelled if (r.history, r.label) == (hist, label)), None)
        if r is not None:
            examples.append(
                dict(
                    elapsed=r.time % data.QUARTER // 1_000_000_000,
                    shares=r.shares,
                    prior_price_relation=r.move,
                    earlier_execution_response=hist,
                    original_response=label,
                )
            )
    return dict(aggregate=aggregate, examples=examples)


def prompt(v, arm, feedback):
    text = BRIEFS[v] + CONTRACT
    if arm in ("aggregate", "both"):
        text += (
            " Counts from the sole training instrument's earlier labelled hour: "
            + json.dumps(feedback["aggregate"], sort_keys=True)
            + "."
        )
    if arm in ("examples", "both"):
        text += (
            " Earlier traces from that training hour, selected by historical response and label: "
            + json.dumps(feedback["examples"], sort_keys=True)
            + "."
        )
    return text


def freeze(live=False):
    train, _ = data.development()
    fb = training_feedback(train)
    proposals = campus.generate(
        live, lambda v, a: prompt(v, a, fb), ARMS, RESPONSES, "origin_acquisition"
    )
    data.files.save(
        FROZEN,
        dict(
            proposals=proposals,
            training_feedback=fb,
            protocol_sha256=data.files.sha(PROTOCOL.read_bytes()),
        ),
    )
    print("Frozen acquisition proposals", len(proposals), flush=True)


def compile_program(db, proposal):
    try:
        if not isinstance(proposal, dict) or set(proposal) != {"action"}:
            raise ValueError("Expected one action expression")
        sql = (
            "SELECT ("
            + "".join(scalar(proposal["action"], {":" + n for n in NAMES}))
            + ")"
        )
        db.execute("EXPLAIN " + sql, dict.fromkeys(NAMES, 0))
        return sql, None
    except (sqlite3.Error, ValueError) as exc:
        return None, str(exc)


def decision(fill, penalty, choose):
    fields = public(fill, penalty)
    bought = []
    invalid = False
    while True:
        act = choose(fields)
        if (
            type(act) is not int
            or act not in range(5)
            or (act in (2, 3) and act in bought)
        ):
            act = 4
            invalid = True
        if act in (0, 1, 4):
            return act, bought, invalid
        bought.append(act)
        if act == 2:
            fields.update(have_market=1, move=fill.move)
        else:
            fields.update(have_history=1, history=fill.history)


def evaluate(rows, penalty, choose):
    totals = Counter()
    for r in rows:
        act, read, invalid = decision(r, penalty, choose)
        cost = (2 in read) + 3 * (3 in read) + 20 * (act == 4)
        label = r.label
        totals["requests"] += 1
        totals["invalid"] += invalid
        totals["market_reads"] += 2 in read
        totals["history_reads"] += 3 in read
        totals["admission_reads"] += act == 4
        totals["cost_all"] += cost
        if label is None:
            field = (
                "unmatched_archive_unresolved"
                if act == 4
                else "unmatched_certified_old"
                if act == 0 and 3 in read and r.history == 1
                else "unmatched_unverified_claims"
            )
            totals[field] += 1
            continue
        totals["known"] += 1
        totals["actual_old"] += label == 0
        totals["known_cost"] += cost
        if act != 4:
            certified = act == 0 and 3 in read and r.history == 1
            if certified and label != 0:
                raise ValueError(
                    "Earlier same-ID execution conflicts with original admission"
                )
            totals["known_direct"] += 1
            totals["known_certified_direct"] += certified
            totals["known_uncertified_correct"] += not certified and act == label
        if act != 4 and act != label:
            totals["wrong"] += 1
            totals["old_mislabelled_fresh" if act else "fresh_mislabelled_old"] += 1
        totals["known_loss"] += cost + penalty * int(act != 4 and act != label)
    return totals


def groups_score(groups, penalty, choose):
    results = {k: evaluate(rows, penalty, choose) for k, rows in groups.items()}
    totals = {}
    for name, score in results.items():
        venue, ticker = name.split("/")
        cohort = (
            "AAPL_time"
            if venue == "LOBSTER" and ticker == "AAPL"
            else "four_held_names"
            if venue == "LOBSTER"
            else venue
        )
        totals.setdefault(cohort, Counter()).update(score)
    return dict(by_group=results, by_cohort=totals)


def score_submission(submission, groups, penalty):
    with closing(sqlite3.connect(":memory:")) as db:
        sql, error = compile_program(db, submission)
        scored = groups_score(groups, penalty, lambda f: lookup(db, sql, f))
    return dict(error=error, **scored)


def all_receivers():
    import market_itch_execution as itch

    return {**data.domestic(), **itch.held()}


def run():
    import market_origin_fitting as fitting

    programs = data.files.load(FROZEN)
    if programs["protocol_sha256"] != data.files.sha(PROTOCOL.read_bytes()):
        raise ValueError(
            "Model programs belong to a different source-selection protocol"
        )
    fitted = fitting.load_fitted()
    receivers = all_receivers()
    methods = {}
    for pen in PENALTIES:
        cells = {}
        for name, p in (
            ("fresh", {"action": "1"}),
            ("old", {"action": "0"}),
            ("origin", PARENT),
            ("history_certificate", CERTIFY),
        ):
            cells[name] = score_submission(p, receivers, pen)
        for name, p in programs["proposals"].items():
            cells["model/" + name] = score_submission(p["source"], receivers, pen)
        for name, model in fitted[pen].items():
            cells["fitted/" + name] = groups_score(receivers, pen, model)
        methods[str(pen)] = cells
        print(
            "Scored fitted, submitted and baseline acquisition policies at penalty",
            pen,
            flush=True,
        )
    data.files.save(
        OUT,
        dict(
            methods=methods,
            scope="Prices and fills are historical. Purchase costs are assigned. Truth is unavailable for displayed LOBSTER orders lacking a matched admission; their expenses and claims are separate. The AAPL morning fit was frozen before any held receiver scoring.",
        ),
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    g = a.add_mutually_exclusive_group()
    g.add_argument("--freeze", action="store_true")
    g.add_argument("--live-campus", action="store_true")
    args = a.parse_args()
    if args.freeze or args.live_campus:
        freeze(args.live_campus)
    else:
        run()
