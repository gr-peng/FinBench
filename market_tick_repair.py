"""Can an agent repair its own repeated purchases and keep detecting future rule changes?"""

import argparse
from decimal import Decimal
import json

import market_tick_policy as policy
import market_tick_transfer as transfer
import quantlib_calendar_data as files

PROTOCOL = policy.data.BASE / "tick_repair_protocol.json"
SOURCES = policy.data.BASE / "binance_tick_repair_sources.json"
RESPONSES = policy.data.RESULTS / "market_tick_repair_responses.jsonl"
FROZEN = policy.data.RESULTS / "market_tick_repairs.json"
OUT = policy.data.RESULTS / "market_tick_repair_benchmark.json"
AUDIT = policy.data.RESULTS / "market_tick_source_audit.json"
DIGESTS = policy.data.RESULTS / "market_tick_repair_replay_sha256.json"
ARMS = ("blind", "totals", "trajectory", "both")
BRIEFS = (
    "A deployed financial agent previously edited its metadata-query policy. Inspect this deployed code and submit its next version.",
    "Revise a prior maintainer's executable rule-lookup routine for future, previously unseen financial instruments.",
)
REFERENCES = {
    "every_fifteen_in_run": transfer.SIGNALS,
    "one_per_run": ":off_old OR :streak=15",
    "minimum_repurchase_age": ":off_old OR (:streak>=15 AND :age>=15)",
    "period60": transfer.BASELINES["period60"],
    "initial_one_direction": policy.PARENT,
}


def development():
    parent = files.load(policy.FROZEN)["proposals"]["0/both"]["source"]
    event, day, _ = next(
        (e, d, shift)
        for e, d, shift in transfer.episodes()
        if e["symbol"] == "LUNAUSDT" and shift is None
    )
    history = transfer.tape(transfer.prices(event, day), Decimal(event["old"]))
    scored = transfer.score(
        parent, {"development": dict(history=history, shift=None, direction="steady")}
    )
    row = scored["episodes"]["development"]
    trace = []
    prev = -1
    for t in row["first_query_minutes"][:3]:
        trace.append(
            dict(
                minute=t,
                **history[t],
                age=t - prev,
                bought=1,
                reply="old tick still effective",
            )
        )
        prev = t
    if (
        any(a["minute"] + 1 != b["minute"] for a, b in zip(trace, trace[1:]))
        or len(trace) != 3
    ):
        raise ValueError("Registered consecutive purchase trace absent")
    return dict(
        parent=parent,
        additional_reads=row["additional_reads"],
        stale=row["stale_minutes"],
        trace=trace,
    )


def prompt(variant, arm, case):
    text = BRIEFS[variant] + policy.INTERFACE + case["parent"]["lookup"] + "."
    if arm in ("totals", "both"):
        text += f" On an earlier day with unchanged formal rule, this code bought {case['additional_reads']} source reads over 1440 minutes and operated with a stale rule for {case['stale']} minutes."
    if arm in ("trajectory", "both"):
        text += (
            " Three consecutive decisions from the prior deployment, in chronological order: "
            + json.dumps(case["trace"], sort_keys=True)
            + "."
        )
    return text


def freeze(live=False):
    case = development()
    proposals = policy.generate(
        live, lambda v, a: prompt(v, a, case), ARMS, RESPONSES, "market_tick_repair"
    )
    files.save(
        FROZEN,
        dict(
            proposals=proposals,
            development=case,
            protocol_sha256=files.sha(PROTOCOL.read_bytes()),
            parent_sha256=files.sha(policy.FROZEN.read_bytes()),
        ),
    )
    print("Frozen second-generation policies", len(proposals), flush=True)


def synthetic(program):
    history = transfer.tape([Decimal(10)] * 120, Decimal(1))
    days = {"steady": dict(history=history, shift=None, direction="steady")}
    for s in range(len(history)):
        days[str(s)] = dict(history=history, shift=s, direction="coarsen")
    result = transfer.score(program, days)["episodes"]
    steady = result.pop("steady")
    missed = sum(r["missed_change"] for r in result.values())
    worst = max(r["stale_minutes"] for r in result.values())
    return dict(
        unchanged_reads=steady["additional_reads"],
        missed_of_120=missed,
        worst_censored_stale=worst,
        worst_confirmation_delay=None if missed else worst,
    )


def run():
    saved = files.load(FROZEN)
    if saved["protocol_sha256"] != files.sha(PROTOCOL.read_bytes()) or saved[
        "parent_sha256"
    ] != files.sha(policy.FROZEN.read_bytes()):
        raise ValueError("Protocol or deployed model parent changed")
    original = transfer.sources()
    held = transfer.sources(PROTOCOL, SOURCES)
    programs = {
        "parent": saved["development"]["parent"],
        **{k: {"lookup": s} for k, s in REFERENCES.items()},
        **{k: v["source"] for k, v in saved["proposals"].items()},
    }
    result = {}
    for name, program in programs.items():
        result[name] = dict(
            original=transfer.score(program, original),
            held=transfer.score(program, held),
            compatible_stream=synthetic(program),
        )
    for group in ("original", "held"):
        parent = result["parent"][group]["episodes"]
        for entry in result.values():
            episodes = entry[group]["episodes"]
            entry[group]["change_in_loss15"] = {
                k: r["loss"]["15"] - parent[k]["loss"]["15"]
                for k, r in episodes.items()
            }
    files.save(
        OUT,
        dict(
            held_episodes={
                k: {f: v for f, v in day.items() if f != "history"}
                for k, day in held.items()
            },
            methods=result,
        ),
    )
    print(
        "Scored",
        len(saved["proposals"]),
        "repairs on",
        len(held),
        "new days and 121 compatible histories",
        flush=True,
    )


def audit():
    stage_one = files.load(transfer.OUT)["methods"]
    stage_two = files.load(OUT)["methods"]
    case = development()
    event, day, _ = next(
        (e, d, s)
        for e, d, s in transfer.episodes()
        if e["symbol"] == "LUNAUSDT" and s is None
    )
    prices = transfer.prices(event, day)
    fine = Decimal(event["old"])
    after = [
        (i, str(v)) for i, v in enumerate(prices) if v is not None and v % (fine * 10)
    ]
    files.save(
        AUDIT,
        dict(
            origin=dict(
                episode=transfer.ASSUMED_CONTROL,
                installed_tick_assumption=str(fine),
                first_open_off_ten_times_assumed_tick=after[0] if after else None,
                such_minutes=len(after),
                simulated_source_trace=case["trace"],
                documented_spot_notice=event["notice"],
                related_futures_notice="https://www.binance.com/en/support/announcement/detail/e542f7ade4804451b81d6a426fcea573",
                scope="The 12 May spot notice certifies the pre-change tick at its own transition. No source supplied proves that this tick was in force for all of 11 May spot trading. The formal lookups on that control are assigned simulator replies; the execution-price history is real. The earlier date's verified futures notice applies to another product.",
            ),
            first_generation={k: transfer.sensitivity(v) for k, v in stage_one.items()},
            second_generation={
                k: transfer.sensitivity(v["original"]) for k, v in stage_two.items()
            },
        ),
    )


def inputs():
    return (
        PROTOCOL,
        policy.PROTOCOL,
        policy.FROZEN,
        RESPONSES,
        transfer.SOURCES,
        SOURCES,
        *(
            transfer.fetch_data.RAW / n
            for m in (transfer.SOURCES, SOURCES)
            for n in files.load(m)
        ),
    )


def verify_replay():
    from replay_receipt_design import verify

    expected = files.load(DIGESTS)
    verify(inputs(), expected["inputs"])
    freeze()
    verify((FROZEN,), expected["programs"])
    run()
    verify((OUT,), expected["rebuilt"])
    print(
        "Verified",
        len(inputs()),
        "repair inputs, frozen programs and rebuilt results",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    for flag in ("--live-campus", "--freeze", "--fetch", "--verify"):
        group.add_argument(flag, action="store_true")
    args = parser.parse_args()
    if args.live_campus or args.freeze:
        freeze(args.live_campus)
    elif args.fetch:
        transfer.fetch(PROTOCOL, SOURCES, FROZEN)
    elif args.verify:
        verify_replay()
    else:
        run()
