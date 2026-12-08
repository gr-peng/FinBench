"""Regenerate a failed monitor from the observable receipts of an actual panel exhaustion."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json

from notice_scope_evolution import decode
import quantlib_calendar_data as files
import receipt_financial_recurrence as reducers
import receipt_format_transfer as transfer
import receipt_joint_migration as joint
import receipt_legacy_corporate as corporate
import receipt_legacy_data as data
import receipt_regex_compiler as regex
import receipt_regular_bench as bench
import receipt_regular_specs as spec

PROTOCOL = spec.PROTOCOL.parent / "operational_regeneration_protocol.json"
INCIDENTS = spec.FROZEN.parent / "receipt_operational_incidents.json"
RESPONSES = spec.FROZEN.parent / "receipt_operational_regeneration_responses.jsonl"
FROZEN = spec.FROZEN.parent / "receipt_operational_regeneration_policies.json"
OUT = spec.FROZEN.parent / "receipt_operational_regeneration_benchmark.json"
ARMS = ("blind", "unlabeled", "labeled")
VIEW = "all_numeric_edits"
CONTRACT = (
    'Return only one JSON object with exactly one code field: {"pattern":"..."} OR '
    '{"automaton":{"start":0,"accepting":[0],"transitions":[[0,0]]}} OR '
    '{"reducer":{"seed":0,"step":"...","accept":"..."}}. The examples show the JSON layout. '
    "The regex FULL-matches; use binary literals 0/1, [01], dot, ordinary parentheses, union, *, +, ?, "
    "or bounds up to 12. No special groups or lookaround. The automaton has at most 32 states and "
    "transition columns [next_on_0,next_on_1]. The reducer uses an integer state 0..31; step is a "
    "SQLite scalar over :s (state) and :b (next bit), accept returns 0 or 1 given only :s. No tables or queries."
)


def sources():
    return {
        "corporate": list(corporate.windows({})),
        "production": list(data.history({}, groups=("production",))),
    }


def incident_tape(episodes, task, machines):
    flags = [bench.native(task, ep, transfer.truth) for ep in episodes]
    tape = joint.events(episodes, flags)
    _, reads, _, refuted = joint.simulate(tape, machines, "all_feedback", VIEW)
    return flags, tape, reads, refuted


def compatible(machine, receipt):
    n = receipt["width"]
    yes = joint.accepted(n, machine)
    words = joint.counts(n, receipt["high_count"])
    words &= yes if receipt["seed_flag"] else ~yes
    for release in receipt["releases"]:
        words = joint.update(words, n, *release["edit_masks"])
        if "paid_flag" in release:
            words &= yes if release["paid_flag"] else ~yes
    return bool(words)


def prepare():
    raw = files.load(transfer.FROZEN)["models"]
    incidents = {}
    for group, episodes in sources().items():
        for task in transfer.TASKS:
            machines, origins = joint.panel(task, raw)
            flags, _, reads, refutations = incident_tape(episodes, task, machines)
            if not machines or len(refutations) != len(machines):
                continue
            cutoff = max(v["date"] for v in refutations.values())
            receipts, proposals = [], []
            for i, m in enumerate(machines):
                ev = refutations[i]
                r, t = ev["record"], ev["step"]
                ep = episodes[r]
                history = []
                for step, change in enumerate(ep.changes(), 1):
                    if step > t:
                        break
                    release = dict(edit_masks=list(change[:3]))
                    if (r, step) in reads:
                        release["paid_flag"] = flags[r][step]
                    history.append(release)
                receipt = dict(
                    program=i,
                    width=len(ep.rows[0]),
                    high_count=ep.mask(ep.rows[0]).bit_count(),
                    seed_flag=flags[r][0],
                    releases=history,
                )
                if compatible(m, receipt):
                    raise ValueError("Operational receipt does not refute its program")
                receipts.append(receipt)
                origin = origins[i][0]
                proposals.append(
                    dict(
                        program=i,
                        form=raw[origin]["form"],
                        source=raw[origin]["source"],
                    )
                )
            incidents[f"{group}/{task}"] = dict(
                cutoff=cutoff, receipts=receipts, failed_programs=proposals
            )
    files.save(
        INCIDENTS,
        dict(incidents=incidents, protocol_sha256=files.sha(PROTOCOL.read_bytes())),
    )
    print(
        "Operational exhaustion dates",
        {k: v["cutoff"] for k, v in incidents.items()},
        flush=True,
    )


def prompt(task, variant, arm, incident):
    p = (
        "Replace a persistent alert program after each old candidate proved incompatible with an earlier service record. "
        "The stored old high-count and old flag are trustworthy. You do not have the original sign sequence. "
        "Write the requested rule correctly on all finite histories (oldest first; 1 high, 0 low), including short/empty ones. "
        + transfer.TASKS[task][variant]
        + " "
        + CONTRACT
        + " Failed candidates: "
        + json.dumps(incident["failed_programs"], sort_keys=True, separators=(",", ":"))
    )
    if arm == "blind":
        return p
    receipts = incident["receipts"]
    if arm == "unlabeled":
        receipts = [
            {k: v for k, v in receipt.items() if k not in ("seed_flag", "releases")}
            | {
                "releases": [
                    {"edit_masks": r["edit_masks"]} for r in receipt["releases"]
                ]
            }
            for receipt in receipts
        ]
    return (
        p
        + " Each receipt is paired with the failed program it concerns. edit_masks are nonnegative integer "
        "bitmaps [positions_changed, old_highs_among_them, new_highs_among_them]; bit 0 is the earliest period. "
        "Unmentioned positions retain their old signs. "
        + (
            "Historical flags are withheld. "
            if arm == "unlabeled"
            else "seed_flag is attested; paid_flag appears only when purchased. "
        )
        + json.dumps(receipts, sort_keys=True, separators=(",", ":"))
    )


def freeze(live=False):
    from campus_api import Campus, FLASH
    from scope_experiment import FlashBank

    bank = FlashBank(
        Campus(FLASH, flash_output_cap=1200) if live else None,
        cache_path=RESPONSES,
        ordinary_limit=1200,
        label="receipt_operational_regeneration",
    )
    archive = files.load(INCIDENTS)
    if archive["protocol_sha256"] != files.sha(PROTOCOL.read_bytes()):
        raise ValueError("Operational protocol changed")

    def ask(cell):
        key, v, arm = cell
        r = bank.get(prompt(key.split("/")[1], v, arm, archive["incidents"][key]))
        return f"{key}/{v}/{arm}", dict(
            source=decode(r),
            key=r["key"],
            usage=r["usage"],
            finish_reason=r["finish_reason"],
        )

    cells = [(k, v, a) for k in archive["incidents"] for v in (0, 1) for a in ARMS]
    with ThreadPoolExecutor(max_workers=3 if live else 1) as pool:
        policies = dict(pool.map(ask, cells))
    files.save(
        FROZEN,
        dict(incident_sha256=files.sha(INCIDENTS.read_bytes()), policies=policies),
    )
    print("Frozen operational repair submissions", len(policies), flush=True)


def compile_submission(source):
    if not isinstance(source, dict):
        raise ValueError("Expected a JSON object containing the monitor program")
    compilers = {
        "automaton": spec.parse,
        "pattern": regex.compile_pattern,
        "reducer": reducers.compile_reducer,
    }
    forms = [k for k in compilers if k in source]
    if len(forms) != 1 or len(source) != 1:
        raise ValueError("Expected exactly one executable program field")
    return compilers[forms[0]](source[forms[0]])


def deploy(tape, reads, cutoff, task, source):
    result = dict(valid=False, equivalent=False, admitted=False, withdrawn_later=False)
    machines = []
    try:
        h = compile_submission(source)
    except ValueError as exc:
        result["error"] = str(exc)
    else:
        machines = [h]
        example = spec.witness(h, transfer.reference(task))
        result.update(valid=True, equivalent=example is None, counterexample=example)
    stats, _, _, excluded = joint.simulate(
        tape, machines, "all_feedback", VIEW, historical_reads=reads, cutoff=cutoff
    )
    drop = excluded.get(0)
    result.update(
        admitted=bool(machines) and (drop is None or drop["date"] > cutoff),
        withdrawn_later=bool(drop and drop["date"] > cutoff),
        refutation=drop,
        later=stats,
    )
    if result["equivalent"] and (
        not result["admitted"] or drop is not None or stats["wrong"]
    ):
        raise ValueError("Correct replacement was rejected or returned a wrong answer")
    return result


def load_case(incident):
    known = files.load(INCIDENTS)["incidents"]
    if not isinstance(incident, str) or incident not in known:
        raise ValueError("Unknown operational repair incident")
    group, task = incident.split("/")
    episodes = (
        list(corporate.windows({}))
        if group == "corporate"
        else list(data.history({}, groups=("production",)))
    )
    models, _ = joint.panel(task, files.load(transfer.FROZEN)["models"])
    _, tape, reads, refuted = incident_tape(episodes, task, models)
    cutoff = known[incident]["cutoff"]
    if (
        not models
        or len(refuted) != len(models)
        or max(x["date"] for x in refuted.values()) != cutoff
    ):
        raise ValueError("Could not replay the original exhaustion event")
    return task, cutoff, episodes, tape, reads


def run():
    archive = files.load(INCIDENTS)
    frozen = files.load(FROZEN)
    if frozen["incident_sha256"] != files.sha(INCIDENTS.read_bytes()):
        raise ValueError("Operational input changed")
    raw = files.load(transfer.FROZEN)["models"]
    stream = sources()
    baselines, decisions = {}, {}
    summary = defaultdict(Counter)
    for incident, event in archive["incidents"].items():
        group, task = incident.split("/")
        pool, _ = joint.panel(task, raw)
        _, tape, reads, refuted = incident_tape(stream[group], task, pool)
        cutoff = event["cutoff"]
        if len(pool) != len(refuted) or cutoff != max(
            v["date"] for v in refuted.values()
        ):
            raise ValueError("Originating live deployment changed")
        controls = {}
        for arm, machines in (
            ("abstain_after_exhaustion", []),
            ("known_new_rule", [transfer.reference(task)]),
        ):
            stats, _, _, _ = joint.simulate(
                tape,
                machines,
                "all_feedback",
                VIEW,
                historical_reads=reads,
                cutoff=cutoff,
            )
            controls[arm] = stats
        baselines[incident] = controls
        for v in (0, 1):
            for arm in ARMS:
                k = f"{incident}/{v}/{arm}"
                scored = deploy(
                    tape, reads, cutoff, task, frozen["policies"][k]["source"]
                )
                decisions[k] = scored
                combined = summary[arm]
                combined.update(
                    trials=1,
                    valid=scored["valid"],
                    equivalent=scored["equivalent"],
                    admitted=scored["admitted"],
                    withdrawn_later=scored["withdrawn_later"],
                    fall_back_reads=controls["abstain_after_exhaustion"]["lookup"],
                    known_reads=controls["known_new_rule"]["lookup"],
                    **scored["later"],
                )
    files.save(
        OUT,
        dict(
            baselines=baselines,
            decisions=decisions,
            summary=summary,
            policies_sha256=files.sha(FROZEN.read_bytes()),
        ),
    )
    print("Regeneration from operational failures", dict(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    for action in ("prepare", "freeze", "live-campus"):
        group.add_argument("--" + action, action="store_true")
    args = parser.parse_args()
    if args.prepare:
        prepare()
    elif args.freeze or args.live_campus:
        freeze(args.live_campus)
    else:
        run()
