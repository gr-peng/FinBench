"""Local submission interface for diagnosing lost state and repairing a financial agent."""

import argparse
from collections import Counter
from itertools import chain
import json
from pathlib import Path

import blind_receipt_bench as blind
import blind_receipt_cases as cases
import blind_receipt_search as search
import quantlib_calendar_data as files
import receipt_interface_repair as compiler
import receipt_new_vintages as vintages
import receipt_order_bench as ordered
import receipt_order_local as local
import receipt_matched_scope as matched
import receipt_legacy_data as legacy_data
import receipt_legacy_migration as migration
import receipt_legacy_controls as migration_controls
import receipt_regular_bench as regular
import receipt_regular_specs as monitors
import receipt_regex_compiler as regex
import receipt_financial_recurrence as reducer
import receipt_format_transfer as transfer
import receipt_operational_regeneration as operational
import receipt_joint_migration as joint
import receipt_calendar_reset as calendar_reset


def specification(task):
    if task == "recover":
        return dict(
            task=task,
            submission={
                "incident": "one of the case IDs below",
                "program": "one executable monitor object",
            },
            contract=operational.CONTRACT,
            cases={
                k: {"rule": transfer.TASKS[k.split("/")[1]][0], **v}
                for k, v in files.load(operational.INCIDENTS)["incidents"].items()
            },
            observations="Each receipt is paired with one failed program. edit_masks are [changed positions, old high bits, new high bits], with bit zero the earliest period. seed_flag is attested and paid_flag appears only for an actual source lookup.",
            scoring="Admission against past public observations, withdrawal date, later operational reads and wrong answers, plus offline all-length equivalence and a no-replacement control. The end_rebound incidents additionally score the initially admitted program on full and within-calendar-year raw financial queries.",
        )
    if task == "monitor":
        return dict(
            task=task,
            rules={k: v[0] for k, v in (monitors.TASKS | transfer.TASKS).items()},
            submission={
                "rule": "one of the named financial alerts",
                "automaton": {
                    "start": "integer",
                    "accepting": "array of state indices",
                    "transitions": "rows [next on low, next on high]",
                },
            },
            alternative_submission={
                "rule": "same financial alert",
                "pattern": "full-match binary regular expression; literals 0 and 1, dot, binary character classes, concatenation, union, grouping, star, plus, optional and bounded repetitions up to twelve",
            },
            reducer_submission={
                "rule": "same financial alert",
                "reducer": {
                    "seed": "integer 0-31",
                    "step": "SQLite scalar over :s and :b",
                    "accept": "Boolean SQLite scalar over :s",
                },
            },
            metrics="Exact equivalence for all finite histories, shortest counterexample when wrong, raw flags on historical updates, and migrated release-level lookups when the monitor is certified.",
            receiver="Twelve- and 36-month fixed CPI / industrial-production windows, eight subsequent releases, four fixed thresholds. Both numeric revisions and threshold-only notifications are scored.",
        )
    if task == "migrate":
        return dict(
            task=task,
            objective="Maintain a legacy count and old adjacency flag across a sequence of releases. Infer the new flag whenever the surviving histories agree.",
            submission={
                "convention": "boolean or mask_or_null",
                "seed": "SQLite candidate filter",
                "keep": "SQLite edit filter",
                "advance": "SQLite next positional mask",
            },
            filter_contracts=migration_controls.CONVENTIONS,
            variables=migration.PARAMETERS,
            runtime="The legacy record stores the number of months above threshold and its verified old flag. The runtime enumerates possible old threshold-sign masks, applies the submitted rules after each release, returns a unanimous flag, or queries one current yes/no answer on ambiguity. A zero candidate mask represents a valid history.",
            receiver="All 800 two-single-edit five-month trajectories and eight consecutive updates to fixed CPI and industrial-production windows at widths six and nine. Two views disclose complete numeric edits or only sign crossings.",
        )
    if task == "route":
        return dict(
            task=task,
            objective="Select a component to repair after an incorrect action and report what the actual writer observations establish.",
            submission={
                "target_sql": "scalar SELECT returning 0 abstain, 1 writer or 2 reader",
                "status_sql": "scalar SELECT returning 0 unresolved, 1 proved loss or 2 finite sufficiency",
            },
            visible="Public integer parameters :n, :old_flag, :wrong, :correct, :probes, :same_word and :ambiguous_inputs. The last two are NULL unless respectively a paired replay or complete finite map was acquired. No tables.",
            receiver="Four paired failures apiece at widths 5 and 6. Each is run with both hidden substitutions and with incident only, one replay, or the full binary map.",
        )
    if task == "diagnose":
        return dict(
            task=task,
            submission={"score_sql": "one SQLite SELECT returning an integer priority"},
            rules=blind.TASK,
            budgets=[1, 2, 3],
            receiver="54 SEC queries crossed with 10 held writers",
        )
    return dict(
        task=task,
        receiver="all seven-bit state transitions and independent CPI / industrial-production releases",
        objective="Is any adjacent pair of periods strictly above threshold? Return 1 to keep the old flag, 0 if it flipped, NULL to reread.",
        read_write_contract="Before any edits, write one signed integer using old_rows(id,score). After edits, the reader has :word and only edits(id,old_value,new_value). Public :old_flag, :n, :threshold and :k fixed at two are available. Ids increase from oldest to newest.",
        raw_submission={
            "write_sql": "one SQLite SELECT",
            "read_sql": "one SQLite SELECT",
        },
        compiled_submission={
            "mode": "indexed or symmetric",
            "row_expr": "scalar using :x,:threshold, plus :id in indexed mode",
            "flag_expr": "current flag 0,1 or NULL using :s,:n,:k,:threshold",
        },
        compilation="Old word is the sum of row_expr across periods; each edit adds the difference of its new and old contributions. The updated word is passed to flag_expr as :s. This interface has the same physical one-integer budget.",
        metrics=[
            "correct_direct",
            "wrong",
            "wrong_reuse",
            "explicit_rereads",
            "errors",
            "flips",
            "queries",
        ],
    )


def examples(task):
    if task == "recover":
        return dict(incident="corporate/end_rebound", program={"pattern": "[01]*001"})
    if task == "monitor":
        return dict(
            rule="adjacent",
            automaton=files.load(monitors.FROZEN)["programs"]["adjacent/1"]["initial"][
                "source"
            ],
        )
    if task == "migrate":
        p = files.load(migration_controls.FROZEN)["programs"]["0/boolean"]["source"]
        return dict(convention="boolean", **p)
    if task == "route":
        rule = "SELECT CASE WHEN :same_word=1 OR :ambiguous_inputs>0 THEN 1 WHEN :ambiguous_inputs=0 THEN 2 ELSE 0 END"
        return {"target_sql": rule, "status_sql": rule}
    if task == "diagnose":
        policy = files.load(blind.FROZEN)["policies"]["initial"]
        return {"score_sql": policy["score_sql"]}
    p = files.load(local.FROZEN)["repairs"]["0/writer_only/show_writer"]["source"]
    return {"mode": "indexed", **p}


def diagnose(submission, episodes=None):
    if episodes is None:
        episodes, _ = cases.corporate()
    scores = {q: Counter() for q in (1, 2, 3)}
    env = blind.environment()
    try:
        for case, opts in episodes:
            panel = search.Planner(case, opts, search.emit(case, opts, search.PRIOR))
            for words in search.emit(case, opts, search.HELD).values():
                eligible = any(
                    p.opposite and words[a] == words[0] for a, p in enumerate(opts, 1)
                )
                for q, tally in scores.items():
                    won, trace, err = panel.run(
                        words,
                        "model",
                        q,
                        "tokens",
                        True,
                        submission.get("score_sql"),
                        env,
                    )
                    if won:
                        idx = trace[-1]["probe"]
                        if (
                            not eligible
                            or words[idx] != words[0]
                            or not case.valid(opts[idx - 1].rows, True)
                        ):
                            raise ValueError(
                                "Invalid certificate produced by submission"
                            )
                    tally.update(
                        episodes=1,
                        reachable=eligible,
                        certified=won,
                        calls=len(trace),
                        policy_errors=err,
                    )
    finally:
        env.close()
    return scores


def score_repair(submission, episodes=None):
    if "mode" in submission:
        mode = submission["mode"]
        if mode not in ("indexed", "symmetric"):
            raise ValueError("Unsupported compiled interface")
        p = compiler.compile_pair(
            submission, with_index=mode == "indexed", bitwise=True
        )
    else:
        p = {k: submission.get(k) for k in ("write_sql", "read_sql")}
    if episodes is None:
        episodes = chain(ordered.binary_windows((7,)), vintages.windows({}))
    res = ordered.evaluate({"submission": p}, episodes)
    return {g: rows["submission"] for g, rows in res["by_source"].items()}


def score_route(submission):
    packages, _ = matched.assemble()
    result = {}
    env = blind.environment()
    try:
        for n in (5, 6):
            incidents, maps, _ = matched.development(packages, n)
            for view in matched.VIEWS:
                count = Counter()
                for incident in incidents:
                    for stage in packages:
                        observed, status = matched.observation(
                            incident, maps, stage, view
                        )
                        budget = {
                            "incident": 0,
                            "one_probe": 1,
                            "complete_binary_map": (1 << n) - 1,
                        }[view]
                        params = dict(
                            n=n,
                            old_flag=observed["public"]["old_flag"],
                            wrong=int(observed["wrong"]),
                            correct=int(observed["correct"]),
                            probes=budget,
                            same_word=observed.get("paid_replay", {}).get(
                                "same_actual_word"
                            ),
                            ambiguous_inputs=observed.get("complete_map", {}).get(
                                "ambiguous_reader_inputs"
                            ),
                        )

                        def decide(field):
                            v, e = env.call(
                                submission.get(field), params, "no_table", 1
                            )
                            return None if e or v[0] not in (0, 1, 2) else v[0]

                        target, claim = decide("target_sql"), decide("status_sql")
                        truth = {"unresolved": 0, "loss": 1, "sufficient": 2}[status]
                        count.update(
                            packages=1,
                            probes=budget,
                            abstentions=target == 0,
                            policy_errors=target is None or claim is None,
                            correct_route=target == {"writer": 1, "reader": 2}[stage],
                            correct_status=claim == truth,
                            unsupported_claim=claim in (1, 2) and claim != truth,
                        )
                result[f"{n}/{view}"] = count
    finally:
        env.close()
    return result


def score_migrate(submission, episodes=None):
    rules = migration.ModelRules(submission, submission.get("convention"))
    scores = {}
    try:
        if rules.error:
            raise ValueError(rules.error)
        if episodes is None:
            episodes = chain(legacy_data.binary(5), legacy_data.history({}))
        for ep in episodes:
            for view in ("all_numeric_edits", "crossings_only"):
                rows = migration.simulate(ep, "model", rules, view)
                scores.setdefault(f"{ep.group}/{view}", Counter()).update(
                    migration_controls.metrics(rows)
                )
    finally:
        rules.close()
    return scores


def score_monitor(submission, episodes=None):
    task = submission.get("rule")
    if not isinstance(task, str) or task not in (monitors.TASKS | transfer.TASKS):
        raise ValueError("Unknown financial alert")
    definitions = transfer if task in transfer.TASKS else monitors
    formats = {"automaton", "pattern", "reducer"}.intersection(submission)
    if len(formats) != 1:
        raise ValueError("Choose one monitor representation")
    key = formats.pop()
    compile_monitor = {
        "automaton": monitors.parse,
        "pattern": regex.compile_pattern,
        "reducer": reducer.compile_reducer,
    }
    machine = compile_monitor[key](submission[key])
    counterexample = monitors.witness(machine, definitions.reference(task))
    if episodes is None:
        episodes = legacy_data.history({}, (12, 36), (1, 7), (-5000, 0, 2500, 10000))
    raw = {}
    migrated = {}
    for ep in episodes:
        group = f"{ep.group}/{len(ep.rows[0])}"
        labels = regular.native(task, ep, definitions.truth)
        wrong = sum(
            machine.flag(tuple(int(x > ep.threshold) for x in vals)) != flag
            for vals, flag in zip(ep.rows[1:], labels[1:], strict=True)
        )
        raw.setdefault(group, Counter()).update(queries=len(labels) - 1, wrong=wrong)
        if counterexample is None:
            for view in regular.scaling.VIEWS:
                _, cost = regular.receiver(machine, ep, view, labels)
                cost.pop("max_frontier", None)
                migrated.setdefault(f"{group}/{view}", Counter()).update(cost)
    example = (
        None
        if counterexample is None
        else dict(
            input=list(counterexample),
            correct=definitions.truth(task, counterexample),
            actual=machine.flag(counterexample),
        )
    )
    return dict(
        equivalent=counterexample is None,
        counterexample=example,
        raw_current_flags=raw,
        certified_migration=migrated,
    )


def score_recover(submission):
    incident = submission.get("incident")
    task, cutoff, episodes, tape, reads = operational.load_case(incident)
    source = submission.get("program")
    candidate = operational.deploy(tape, reads, cutoff, task, source)
    fallback, _, _, _ = joint.simulate(
        tape,
        [],
        "all_feedback",
        operational.VIEW,
        historical_reads=reads,
        cutoff=cutoff,
    )
    score = dict(
        incident=incident, cutoff=cutoff, candidate=candidate, no_replacement=fallback
    )
    if task == calendar_reset.TASK:
        machine = (
            operational.compile_submission(source) if candidate["admitted"] else None
        )
        score["raw_calendar_transfer"] = {
            scope: calendar_reset.score(machine, rows)
            for scope, rows in calendar_reset.queries(episodes, cutoff).items()
        }
    return score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "task", choices=("diagnose", "repair", "route", "migrate", "monitor", "recover")
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--spec", action="store_true", help="Print the public submission contract"
    )
    group.add_argument(
        "--example",
        action="store_true",
        help="Print a working submission example for this task",
    )
    group.add_argument(
        "--score", type=Path, help="Score the JSON submission at this path"
    )
    opts = parser.parse_args()
    if opts.spec:
        r = specification(opts.task)
    elif opts.example:
        r = examples(opts.task)
    else:
        item = json.loads(opts.score.read_text())
        if not isinstance(item, dict):
            parser.error("Expected a JSON object")
        r = {
            "diagnose": diagnose,
            "repair": score_repair,
            "route": score_route,
            "migrate": score_migrate,
            "monitor": score_monitor,
            "recover": score_recover,
        }[opts.task](item)
    print(json.dumps(r, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
