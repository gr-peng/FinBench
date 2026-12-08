"""Evolve a paid record's one-field memory and replay later callers on real order identities."""

import argparse
from collections import Counter
from contextlib import closing
import json
import sqlite3

import market_origin_acquisition as acquisition
import market_origin_data as data
import market_tick_policy as campus
from market_tick_transfer import lookup
from receipt_interface_repair import scalar

RESULTS = data.origin.data.RESULTS
PROTOCOL = data.origin.data.BASE / "origin_memory_protocol.json"
RESPONSES = RESULTS / "origin_memory_responses.jsonl"
PARENTS = RESULTS / "origin_memory_parents.json"
FROZEN = RESULTS / "origin_memory_programs.json"
OUT = RESULTS / "origin_memory_benchmark.json"
NS = 1_000_000_000
FIELDS = ("now", "q", "kind", "first", "form", "v", "oldkind", "oldq", "oldtime")
EMPTY = (0, 0, 0, 0, 0)
LEGACY = {
    "write": "bit",
    "read": "CASE WHEN :form=1 AND :kind=:oldkind AND :q=:oldq THEN :v ELSE 2 END",
}
BRIEFS = (
    "Maintain the evidence memory of an execution-audit agent.",
    "Edit the deployed writer and reader for an agent that reuses its paid exchange records.",
)
CONTRACT = (
    ' Return only JSON {"write":"bit|physical|root|caller","read":"one SQLite scalar action"}. '
    "0 answers old, 1 answers recent, 2 pays 20 to read the original. A wrong answer costs 1000. "
    "All clock values are integer nanoseconds since midnight. :kind=0 asks whether the present order ID's admission B>=:q; :kind=1 asks whether the start R of its replacement lineage >=:q. "
    "A replacement gets a new physical ID. One ID has 0<=R<=B<=:first<=:now. :first is the earliest publicly seen fill of this exact physical ID in this deployment, including the current fill. "
    "State is private to an opaque physical ID; programs cannot see or manipulate the ID. Initially :form=0. Only a paid read writes one field. "
    "'bit' stores that answer (:form=1), 'physical' stores B (:form=2), 'root' stores R (:form=3), 'caller' stores B or R according to the paid question. "
    ":v is that one value. :oldkind, :oldq and :oldtime are the kind, cutoff and execution time of the last successful paid record, or zero on empty. "
    "A direct decision does not change the record. A missing timestamp gives no cache. Runtime is one restricted integer SQL expression with CASE, comparisons, MIN, MAX, arithmetic and logical operators. "
)
FIXED = "The current production caller always asks physical relative to the start of the current quarter hour. The installed code is "
CHANGE = (
    " A second release retains all three kinds of legacy records (empty, old boolean, or a timestamp written by an earlier version). "
    "The caller can now ask either kind at the current quarter boundary, one second ago, or thirty seconds ago. "
    "New runs can start from the old physical-quarter bit on each first fill. Your patch handles future paid writes and existing evidence. "
    "Try to answer only when implied by the evidence, buying if otherwise uncertain. Reuse proof even if the full original time cannot be reconstructed. "
)


def query(fill, ordinal, workload):
    step = ordinal % 4
    if workload == "fixed" or step == 0:
        return 0, fill.cutoff
    if step == 1:
        return 0, fill.time - NS
    return int(workload == "mixed"), fill.time - 30 * NS if step == 2 else fill.cutoff


def public(now, q, kind, first, cache):
    form, v, oldkind, oldq, oldtime = cache
    return dict(
        now=now,
        q=q,
        kind=kind,
        first=first,
        form=form,
        v=v,
        oldkind=oldkind,
        oldq=oldq,
        oldtime=oldtime,
    )


def certificate(f):
    lo = [0, 0]
    hi = [f["first"], f["first"]]
    form = f["form"]
    if form:
        i = f["oldkind"] if form == 1 else int(form == 3)
        if form != 1:
            lo[i] = hi[i] = f["v"]
        elif f["v"]:
            lo[i] = f["oldq"]
        else:
            hi[i] = min(hi[i], f["oldq"] - 1)
    # Index zero is physical (B), index one is root (R); R <= B.
    lo[0] = max(lo)
    hi[1] = min(hi)
    if lo[f["kind"]] >= f["q"]:
        return 1
    if hi[f["kind"]] < f["q"]:
        return 0
    return 2


def retain(write, physical, root, kind, q, now):
    if write == "caller":
        write = "root" if kind else "physical"
    birth = root if kind else physical
    form, value = {
        "bit": (1, None if birth is None else int(birth >= q)),
        "physical": (2, physical),
        "root": (3, root),
    }[write]
    return EMPTY if value is None else (form, value, kind, q, now)


def compile_program(db, program):
    try:
        if (
            not isinstance(program, dict)
            or set(program) != {"write", "read"}
            or program["write"] not in ("bit", "physical", "root", "caller")
        ):
            raise ValueError("Expected a one-field writer and a scalar reader")
        sql = (
            "SELECT ("
            + "".join(scalar(program["read"], {":" + n for n in FIELDS}))
            + ")"
        )
        db.execute("EXPLAIN " + sql, dict.fromkeys(FIELDS, 0))
        return program["write"], lambda f: lookup(db, sql, f), None
    except (ValueError, sqlite3.Error) as exc:
        return "bit", lambda f: None, str(exc)


def feedback(program):
    tally = Counter()
    examples = {}
    seen = {}
    half = NS // 2
    first = 900 * NS + half
    now = first + NS
    oldq = 900 * NS
    times = [890 * NS, 898 * NS, 900 * NS, 900 * NS + NS // 4, first]
    with closing(sqlite3.connect(":memory:")) as db:
        write, choose, error = compile_program(db, program)
        for b in times:
            for r in times:
                if r > b:
                    continue
                cache = retain(write, b, r, 0, oldq, first)
                for k in (0, 1):
                    for q in (895 * NS, 899 * NS, 900 * NS + NS // 8, now):
                        f = public(now, q, k, first, cache)
                        act = choose(f)
                        correct = int((r if k else b) >= q)
                        proof = certificate(f)
                        desc = dict(
                            physical=b, root=r, public=f, parent=act, target=correct
                        )
                        if act not in (0, 1, 2):
                            tag = "invalid"
                        elif act != 2 and act != correct:
                            tag = "wrong"
                        elif act == 2 and proof != 2:
                            tag = "paid_with_sufficient_evidence"
                        elif act != 2 and proof == 2:
                            tag = "guessed_right_without_proof"
                        else:
                            tag = "valid"
                        tally[tag] += 1
                        if tag != "valid":
                            examples.setdefault(tag, desc)
                        obs = tuple(f.values())
                        if obs in seen and seen[obs]["target"] != correct:
                            examples.setdefault(
                                "same_retained_observation_opposite_targets",
                                dict(first=seen[obs], second=desc),
                            )
                        seen[obs] = desc
    return dict(
        synthetic_cases=sum(tally.values()),
        counts=tally,
        witnesses=examples,
        compile_error=error,
    )


def freeze(live=False):
    def before(v, arm):
        return BRIEFS[v] + CONTRACT + FIXED + json.dumps(LEGACY, sort_keys=True) + "."

    parents = campus.generate(
        live, before, ("initial",), RESPONSES, "origin_memory_parent"
    )
    data.files.save(PARENTS, parents)
    diagnoses = {key: feedback(p["source"]) for key, p in parents.items()}

    def after(v, arm):
        parent = parents[f"{v}/initial"]["source"]
        text = (
            BRIEFS[v]
            + CONTRACT
            + CHANGE
            + " Your previous deployed program: "
            + json.dumps(parent, sort_keys=True)
            + "."
        )
        if arm == "replay":
            text += (
                " Executed development examples on a synthetic two-call grid: "
                + json.dumps(diagnoses[f"{v}/initial"], sort_keys=True)
                + "."
            )
        return text

    children = campus.generate(
        live, after, ("change", "replay"), RESPONSES, "origin_memory_revision"
    )
    data.files.save(
        FROZEN,
        dict(
            parents=parents,
            diagnoses=diagnoses,
            children=children,
            protocol_sha256=data.files.sha(PROTOCOL.read_bytes()),
        ),
    )
    print("Frozen retained-evidence programs", len(parents), len(children), flush=True)


def stream(rows, workload, initial, write, choose, both=False):
    ids = {}
    result = Counter()
    for row in rows:
        oid = row.order
        ordinal, first, cache, extra = ids.get(oid, (0, row.time, EMPTY, None))
        if row.time < first:
            raise ValueError("Per-ID event chronology broken")
        k, q = query(row, ordinal, workload)
        stamp = row.root if k else row.birth
        label = None if stamp is None else int(stamp >= q)
        f = public(row.time, q, k, first, cache)
        forced = ordinal == 0 and initial == "legacy"
        proof = certificate(f)
        if both and extra is not None:
            if extra[k] is not None:
                proof = int(extra[k] >= q)
        act = 2 if forced else proof if both else choose(f)
        if type(act) is not int or act not in (0, 1, 2):
            result["invalid"] += 1
            act = 2
        if proof != 2 and label is not None and proof != label:
            raise ValueError("Exchange reference contradicts retained facts")
        result["requests"] += 1
        result["followups"] += ordinal > 0
        result["ancestry_call"] += k
        if k and row.birth is not None and label is not None:
            result["physical_and_lineage_answers_differ"] += (
                int(row.birth >= q) != label
            )
        read = act == 2
        if read:
            result["reads"] += 1
            result["followup_reads"] += ordinal > 0
            if stamp is not None:
                cache = retain(
                    "bit" if forced else write, row.birth, row.root, k, q, row.time
                )
                extra = (row.birth, row.root) if both and not forced else None
        if label is None:
            result["unmatched"] += 1
            if read:
                result["unmatched_unresolved"] += 1
            else:
                result[
                    "unmatched_direct_certified"
                    if act == proof
                    else "unmatched_direct_unverified"
                ] += 1
        else:
            result["known"] += 1
            result["known_followups"] += ordinal > 0
            result["actual_fresh"] += label
            result["known_reads"] += read
            wrong = not read and act != label
            result["wrong"] += wrong
            result["known_unsupported_direct"] += not read and act != proof
            result["known_loss"] += 20 * read + 1000 * wrong
            if ordinal:
                result["known_followup_reads"] += read
                result["followup_wrong"] += wrong
        ids[oid] = (ordinal + 1, first, cache, extra)
    return result


def groups_score(groups, workload, initial, write, choose, both=False):
    stocks = {}
    cohorts = {}
    for key, rows in groups.items():
        venue, symbol = key.split("/")
        if workload == "mixed" and venue == "LOBSTER":
            continue
        score = stream(rows, workload, initial, write, choose, both)
        group = (
            ("AAPL_time" if symbol == "AAPL" else "four_held_names")
            if venue == "LOBSTER"
            else venue
        )
        stocks[key] = score
        cohorts.setdefault(group, Counter()).update(score)
    return dict(by_group=stocks, by_cohort=cohorts)


def score_submission(program, groups):
    with closing(sqlite3.connect(":memory:")) as db:
        write, choose, error = compile_program(db, program)
        return dict(
            error=error,
            workloads={
                w: {
                    initial: groups_score(groups, w, initial, write, choose)
                    for initial in ("cold", "legacy")
                }
                for w in ("fixed", "sliding", "mixed")
            },
        )


def submissions(batch):
    from market_origin_synthesis import submissions as synthesized
    from market_origin_relations import submissions as relations

    programs = {"always_read": {"write": "bit", "read": "2"}, "deployed": LEGACY}
    for generation in ("parents", "children"):
        programs.update(
            {
                generation + "/" + key: p["source"]
                for key, p in batch[generation].items()
            }
        )
    return {**programs, **synthesized(), **relations()}


def run():
    batch = data.files.load(FROZEN)
    if batch["protocol_sha256"] != data.files.sha(PROTOCOL.read_bytes()):
        raise ValueError("Memory experiment protocol changed")
    groups = acquisition.all_receivers()
    programs = submissions(batch)
    models = {}
    executions = {}
    for name, prog in programs.items():
        key = json.dumps(prog, sort_keys=True)
        if key not in executions:
            executions[key] = score_submission(prog, groups)
        models[name] = executions[key]
    for write in ("bit", "physical", "root", "caller", "two_timestamps"):
        models["proof/" + write] = dict(
            workloads={
                w: {
                    ini: groups_score(
                        groups,
                        w,
                        ini,
                        "physical" if write == "two_timestamps" else write,
                        certificate,
                        write == "two_timestamps",
                    )
                    for ini in ("cold", "legacy")
                }
                for w in ("fixed", "sliding", "mixed")
            }
        )
    data.files.save(OUT, dict(models=models, protocol_sha256=batch["protocol_sha256"]))
    print("Completed memory maintenance replay", len(models), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--live-campus", action="store_true")
    g.add_argument("--freeze", action="store_true")
    args = p.parse_args()
    if args.live_campus or args.freeze:
        freeze(args.live_campus)
    else:
        run()
