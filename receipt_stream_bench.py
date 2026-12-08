"""Replay stationary and changing financial memory writers with and without cross-release learning."""

from collections import Counter, defaultdict
from dataclasses import asdict
from functools import lru_cache
import random

import blind_receipt_bench as single
import quantlib_calendar_data as files
import receipt_stream_data as data
import receipt_stream_model as model
import receipt_stream_search as search

OUT = single.OUT.parent / "receipt_stream_benchmark.json"
STEPS = single.OUT.parent / "receipt_stream_steps.json.gz"


def assignments(length, width, regime, group):
    schedule = []
    for t in range(length):
        order = list(range(width))
        if regime == "switch" and t >= length // 2:
            order = order[1:] + order[:1]
        if regime == "shuffled":
            random.Random(f"receipt-version/{group}/{t}").shuffle(order)
        schedule.append(order)
    return schedule


def run():
    trained = files.load(model.FROZEN)
    if trained["protocol_sha256"] != files.sha(data.PROTOCOL.read_bytes()):
        raise ValueError("Stream protocol mismatch")
    streams, metadata = data.source()
    raw = {f"flash/{n}": v for n, v in trained["writers"].items()}
    unique = {}
    for n, prog in raw.items():
        unique.setdefault(prog["write_sql"], n)
    env = single.environment()

    @lru_cache(maxsize=100_000)
    def learned_priority(
        hits, remaining, square_sum, largest, budget, opposite, distance_rank, support
    ):
        word, error = env.call(
            trained["policy"]["score_sql"],
            dict(
                hits=hits,
                remaining=remaining,
                square_sum=square_sum,
                largest=largest,
                budget=budget,
                opposite=opposite,
                distance_rank=distance_rank,
                support=support,
            ),
            "no_table",
            1,
        )
        return None if error or word is None else word[0]

    horizon = trained["policy"]["horizon"]
    if horizon not in (0, 4, -1):
        horizon = 0
    methods = {
        "nearest": (0, "nearest"),
        "reset": (0, "hits"),
        "rolling4": (4, "hits"),
        "retain": (-1, "hits"),
        "information/reset": (0, "information"),
        "information/retain": (-1, "information"),
        "flash/reset": (0, "model"),
        "flash/chosen": (horizon, "model"),
        "oracle": (0, "oracle"),
    }
    totals = defaultdict(Counter)
    stages = defaultdict(lambda: defaultdict(Counter))
    by_basket = defaultdict(lambda: defaultdict(Counter))
    deployment = defaultdict(Counter)
    eligibility = defaultdict(Counter)
    observations = []
    evidence = []
    bank = {}
    try:
        for group, stream in streams.items():
            if not stream:
                continue
            print("Chronological receiver", group, len(stream), flush=True)
            eps = [search.Episode(c, opts, raw) for c, opts in stream]
            for ep in eps:
                for n, st in ep.deployed.items():
                    deployment[n].update(st)
                    eligibility[n].update(
                        releases=1,
                        all_replays_valid=n in ep.hidden,
                        invalid_calls=ep.invalid[n],
                    )
                observations.append(
                    {
                        "basket": group,
                        "query": asdict(ep.case),
                        "opposite_probes": int(ep.opposite.sum()),
                        "total_probes": len(ep.options),
                    }
                )
            valid = [n for n in unique.values() if all(n in ep.hidden for ep in eps)]
            rosters = {
                "realizable": [
                    search.name(h) for h in search.controlled(len(eps[0].case.before))
                ],
                "challenge": list(search.CHALLENGE),
            }
            if valid:
                rosters["model_writers"] = valid
            for kind, names in rosters.items():
                for regime in ("stationary", "switch", "shuffled"):
                    schedule = assignments(
                        len(eps), len(names), regime, group + "/" + kind
                    )
                    for b in (1, 2):
                        for interface in ("anchor", "tokens"):
                            for label, (window, policy) in methods.items():
                                for package in range(len(names)):
                                    memory = search.Memory(len(eps[0].gram), window)
                                    for t, ep in enumerate(eps):
                                        active = names[schedule[t][package]]
                                        words = ep.hidden[active]
                                        possible = any(
                                            ep.opposite[i] and x == words[0]
                                            for i, x in enumerate(words)
                                        )
                                        success, trace, err = search.decide(
                                            ep,
                                            memory,
                                            words,
                                            interface,
                                            b,
                                            policy,
                                            learned_priority,
                                        )
                                        if success and (
                                            not possible
                                            or words[trace[-1][0]] != words[0]
                                            or not ep.opposite[trace[-1][0]]
                                        ):
                                            raise ValueError(
                                                "A stream certificate is invalid"
                                            )
                                        item = {
                                            "n": 1,
                                            "reachable": possible,
                                            "certified": success,
                                            "calls": len(trace),
                                            "errors": err,
                                        }
                                        key = f"{kind}/{regime}/{b}/{interface}/{label}"
                                        totals[key].update(item)
                                        if b == 2 and interface == "tokens":
                                            stages[key][t // 8].update(item)
                                            by_basket[key][group].update(item)
                                            rk = (group, kind, regime, package, t)
                                            record = bank.setdefault(
                                                rk,
                                                {
                                                    "basket": group,
                                                    "roster": kind,
                                                    "regime": regime,
                                                    "package": package,
                                                    "time": t,
                                                    "query": ep.case.key,
                                                    "active": active,
                                                    "reachable": possible,
                                                    "results": {},
                                                },
                                            )
                                            record["results"][label] = [
                                                int(success),
                                                len(trace),
                                                trace,
                                            ]
                                            if (
                                                success
                                                and label == "retain"
                                                and regime == "stationary"
                                                and len(evidence) < 8
                                                and all(
                                                    e["query"] != ep.case.key
                                                    for e in evidence
                                                )
                                            ):
                                                p = ep.options[trace[-1][0] - 1]
                                                evidence.append(
                                                    {
                                                        "query": ep.case.key,
                                                        "writer": active,
                                                        "actual_before": ep.case.before,
                                                        "actual_after": ep.case.after,
                                                        "alt_before": p.rows,
                                                        "alt_after": ep.case.revised(
                                                            p.rows
                                                        ),
                                                        "edits": ep.case.edits,
                                                        "actual_truth": ep.case.truth(
                                                            ep.case.after
                                                        ),
                                                        "alternate_truth": ep.case.truth(
                                                            ep.case.revised(p.rows)
                                                        ),
                                                        "opaque_trace": trace,
                                                    }
                                                )
    finally:
        env.close()
    files.save(STEPS, list(bank.values()))
    result = {
        "source": metadata,
        "episodes": observations,
        "methods": totals,
        "blocks_of_eight": stages,
        "by_basket": by_basket,
        "model_deployment": deployment,
        "model_writer_coverage": eligibility,
        "unique_writer_sql": list(unique.values()),
        "examples": evidence,
        "trace_sha256": files.sha(STEPS.read_bytes()),
        "frozen_sha256": files.sha(model.FROZEN.read_bytes()),
    }
    files.save(OUT, result)
    for kind in ("realizable", "challenge", "model_writers"):
        for regime in ("stationary", "switch", "shuffled"):
            keys = {
                n: totals.get(f"{kind}/{regime}/2/tokens/{n}", {})
                for n in (
                    "reset",
                    "rolling4",
                    "retain",
                    "flash/reset",
                    "flash/chosen",
                    "oracle",
                )
            }
            print(
                kind,
                regime,
                {k: (v.get("certified"), v.get("reachable")) for k, v in keys.items()},
                flush=True,
            )


if __name__ == "__main__":
    run()
