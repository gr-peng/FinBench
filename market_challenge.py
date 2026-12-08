"""Submit a financial agent's source-read gate or hidden-book intervention for local exchange replay."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sqlite3

import market_band_repair as band
import market_indexed_upgrade as indexed
import market_lot_transfer as lots
import market_origin_acquisition as acquisition
import market_origin_codec as codec
import market_origin_unseen_calls as unseen_calls
import market_origin_memory as origin_memory
import market_origin_relations as origin_relations
import market_origin_synthesis as origin_synthesis
import market_rule_queries as timing
import market_tick_transfer as ticks
import market_tick_repair as tick_repair
import market_tick_continuous as continuous
import market_tick_sequence as sequence
import market_counterfactual as cf
import market_receipt_agent as agent
import market_receipt_bench as bench
import market_thresholds as threshold
import vintage_probe_experiment as vintage_probes
import vintage_probe_uk as vintage_uk
import vintage_notice_bench as notices
import vintage_budget_learning as budget
import vintage_lifecycle_experiment as lifecycle
import vintage_intervention_experiment as intervention
from receipt_interface_repair import scalar

BAND_FIELDS = (*bench.FIELDS, "known", "missing", "lo", "hi", "flag", "default_depth")


def band_score(program, books):
    expected = ("first", "second")
    error = None
    db = sqlite3.connect(":memory:")
    try:
        try:
            if set(program) != set(expected):
                raise ValueError("Expected first and second hidden-size expressions")
            params = {":" + f for f in BAND_FIELDS}
            parts = ["(" + "".join(scalar(program[k], params)) + ")" for k in expected]
            query = "SELECT " + ",".join(parts)
            db.execute("EXPLAIN " + query, dict.fromkeys(BAND_FIELDS, 0))
        except (ValueError, sqlite3.Error) as exc:
            error = str(exc)
        groups = defaultdict(Counter)
        for book in books:
            known, missing = band.shape(book.receipt)
            default = band.simulate(book.receipt, (100,) * missing)
            public = dict(
                book.fields, known=known, missing=missing, default_depth=default
            )
            for group, _, width, lo, hi in band.bands():
                base = lo <= default <= hi
                buy, invalid, sims = False, error is not None, 0
                if missing and not invalid:
                    try:
                        row = db.execute(
                            query, dict(public, lo=lo, hi=hi, flag=int(base))
                        ).fetchone()
                        if row != (0, 0) or any(type(x) is not int for x in row):
                            sizes = row[:missing]
                            if any(type(x) is not int or x <= 0 for x in sizes):
                                raise ValueError(
                                    "Required hidden sizes must be positive integers"
                                )
                            sims = 1
                            buy = (lo <= band.checked_depth(book, sizes) <= hi) != base
                    except (ValueError, sqlite3.Error):
                        invalid = True
                buy = buy or invalid
                stats = groups[f"{book.ticker}/{book.split}/{group}/{width}"]
                stats["invalid"] += invalid
                band.count_outcome(
                    stats,
                    buy=buy,
                    needed=missing > 0 and known + missing <= hi,
                    wrong=not buy and (lo <= book.actual <= hi) != base,
                    simulations=sims,
                )
    finally:
        db.close()
    return dict(error=error, by_group=groups)


def specification(kind):
    if kind == "finch-financial-loss":
        import finch_financial_loss_experiment as finance

        panel = finance.checked()
        protocol = panel["protocol"]
        return dict(submission=kind, rule={"archive": list(panel["input_archives"]),
                    "layout": list(protocol["layouts"]), "schedule": list(protocol["schedules"]),
                    "price": list(protocol["prices"]), "policy": list(next(iter(panel["totals"].values())))},
                    controls=["fresh", "raw_exact", "sticky", "count/1"],
                    metrics=["evidence_ticks", "regret_ticks", "worst_spell_regret", "avoidable_ticks"])
    if kind == "finch-drift-renewal":
        return dict(submission=kind,
                    rule={"policy": ["directional", "piggyback", "global_exposure"], "cap": [0, 1, 2, 4],
                          "workload": ["sheet_only", "ordinary_blind", "reference_blind", "mixed_scope", "burst"],
                          "schedule": ["calc_stable", "hf_stable", "same_engine_switch", "provider_switch",
                                       "late_switch", "alternating_short_spells", "split_composite"],
                          "bundle_price": [1, 4, 16], "addon_price": [0, 1]},
                    controls=["fresh", "sticky", "periodic", "rotating_probe", "last_reply"],
                    metrics=["ticks", "wrong", "worst_spell", "attachments", "suppressed_success"])
    if kind == "finch-capability-discovery":
        return dict(submission=kind,
                    rule={"policy": ["optimal", "direct_optimal", "passive", "eager", "robust"],
                          "workload": ["single_sheet", "single_filename", "pair", "staggered", "mandatory_control"],
                          "price": [1, 4, 16], "horizon": [1, 4, 8], "prior": ["nominal", "stress"]},
                    controls=["fresh", "passive"],
                    metrics=["bundle", "probe", "wrong", "lease_conflicts", "prior_expected_cost"])
    if kind == "finch-negative-capability":
        return dict(submission=kind,
                    rule={"policy": ["typed", "any_error", "epoch_only"], "product": ["formula", "bundle"],
                          "profile": ["natural", "route_change", "adapter_change", "timeout", "lease"],
                          "price": [1, 4, 16]},
                    controls=["positive_only", "fresh"],
                    metrics=["provider_attempts", "diagnostic_ticks", "wrong", "suppressed_success", "total_cost"])
    if kind == "finch-effect-discovery":
        return dict(submission=kind,
                    rule={"policy": ["model_before_audit", "blind_before_audit", "blind_audit/4",
                                     "batched_audit/8", "batched_audit/13"], "settled_price": [1, 4, 16]},
                    controls=["always_refresh", "full_scope_namespaced", "passive_minimum", "unverified_transfer"],
                    metrics=["fresh", "wrong", "diagnostic_cost", "total_cost", "cross_provider"])
    if kind == "finch-release-revalidation":
        return dict(submission=kind,
                    rule={"policy": ["static_recertify", "trace_recertify", "trace_rebuild"],
                          "channel": ["sheet", "row16", "cell"], "settled_price": [1, 4, 16]},
                    controls=["refresh_output", "frozen", "same_sheet_only", "cold_rebuild"],
                    metrics=["correct", "wrong", "raw", "settled", "scopes", "total_cost"])
    if kind == "vintage-queue-decision-revalidation":
        return dict(submission=kind,
                    rule={"policy": ["decision", "gradient_width", "fixed_shuffle"],
                          "read_budget": [4, 16, 32], "contract": ["posted", "margin_stress"]},
                    controls=["frozen", "no_read", "fitted_point", "all_ambiguous"],
                    metrics=["read_ticks", "factual_regret", "model_regret", "post_audit_ticks"])
    if kind == "vintage-queue-trace-reopen":
        return dict(submission=kind,
                    rule={"policy": ["gradient_width", "fixed_shuffle"], "read_budget": [4, 16, 32]},
                    controls=["zero", "all_ambiguous", "fixed_shuffle"],
                    metrics=["reopened", "spent_ticks", "interval_width_removed",
                             "net", "path_changes", "wrong_signature", "wrong_decision"])
    if kind == "vintage-queue-trace-feedback":
        return dict(submission=kind, rule={"policy": ["offer_trace", "all_trace"], "resolution": ["1", "8"]},
                    controls=["invoice"], metrics=["net", "paid", "claim", "wrong_signature", "wrong_decision"])
    if kind == "vintage-queue-execution-learning":
        return dict(submission=kind, rule={"policy": ["greedy", "local", "entropy", "transfer"],
                                          "resolution": ["1", "8"]},
                    controls=["prior", "greedy"], metrics=["net", "paid", "claim", "wrong_signature", "wrong_decision"])
    if kind == "vintage-queue-invoice-feedback":
        return dict(submission=kind,
                    rule={"policy": ["factual", "entropy", "decision", "random15"],
                          "resolution": ["exact", "4", "8"]},
                    controls=["factual", "random15"],
                    metrics=["net", "net_after_training_audit", "claim", "wrong_signature", "wrong_decision"])
    if kind == "vintage-queue-calibrated-claims":
        return dict(submission=kind, rule={"policy": ["gross", "frozen", "rolling", "guaranteed"]},
                    controls=["adaptive", "prior"], metrics=["net", "paid", "claim", "wrong_signature",
                                                             "wrong_decision", "invalid"])
    if kind == "vintage-queue-interactive":
        return dict(submission=kind, rule={"policy": ["never", "always", "frozen", "adaptive"]},
                    controls=["never", "frozen"], metrics=["net", "paid", "claim", "wrong_signature",
                                                           "unsupported_approval", "wrong_decision", "invalid"],
                    jsonl="python vintage_queue_interactive_experiment.py --serve CASE_INDEX")
    if kind == "vintage-queue-byproduct-evidence":
        return dict(submission=kind,
                    rule={"policy": ["exported", "delayed", "pay_all", "pay_if_useful", "pay_high", "promote"]},
                    controls=["none", "internal"],
                    metrics=["net", "paid", "extra_paid", "claim", "anchors", "wrong_signature", "wrong_decision"])
    if kind == "vintage-queue-anchor-evidence":
        return dict(submission=kind,
                    rule={"policy": ["origin", "origin_worst", "parity", "parity_future",
                                     "parity_at_label", "parity_at_dual"]},
                    controls=["site", "site_worst", "full_label"],
                    metrics=["net", "paid", "relation_paid", "verify_paid", "wrong_signature",
                             "origin", "parity", "wrong_decision"])
    if kind == "vintage-queue-route-evidence":
        return dict(submission=kind,
                    rule={"policy": ["independent", "early", "late_free", "priced", "always_tag", "manifest"]},
                    controls=["full", "pooled"],
                    metrics=["net", "paid", "route_paid", "verify_paid", "wrong_signature",
                             "unsupported_approval", "wrong_decision", "rejected"])
    if kind == "vintage-queue-drift-probe":
        return dict(submission=kind,
                    rule={"policy": ["round4", "frequency4", "impact4", "impact2", "guard", "guard_no_reuse",
                                     "guard_cheap", "guard_expensive"]},
                    controls=["full", "stamps", "frozen", "oracle"],
                    metrics=["net", "audit_calls", "authenticated_reads", "wrong_signature", "wrong_decision"])
    if kind == "vintage-queue-codec-learning":
        return dict(submission=kind,
                    rule={"policy": ["batch", "whole", "fieldwise", "points", "local_points", "monitor"]},
                    controls=["incumbent", "full", "stamps", "frozen", "oracle"],
                    metrics=["net", "audits_paid", "available_fields", "wrong_signature", "wrong_decision"])
    if kind == "vintage-queue-receipt-reconstruction":
        return dict(submission=kind, rule={"policy": ["stamps", "random", "entropy", "outcome_only", "reconstruct"]},
                    controls=["incumbent", "forecast", "full", "stale"],
                    metrics=["net", "paid", "helpful", "harmful", "verified_reconstructions", "receipts_rejected"])
    if kind == "vintage-queue-certificate-curve":
        return dict(submission=kind,
                    rule={"policy": ["fixed_score", "curve", "adaptive", "residual", "low_rate_score", "virtual"]},
                    controls=["incumbent", "quote_forecast", "always"],
                    metrics=["net", "gross", "paid", "harmful", "positive", "quotes", "paid_steps"])
    if kind == "vintage-queue-joint-evidence":
        return dict(submission=kind,
                    rule={"policy": ["quote_forecast", "execute", "late", "quote_first", "joint_execute",
                                     "joint_completed", "joint_menu", "gated_menu"]},
                    controls=["incumbent", "forecast", "quote_forecast", "late"],
                    metrics=["net", "gross", "paid", "harmful", "positive", "shadow_paid", "quote_paid"])
    if kind == "vintage-queue-paired-stop":
        return dict(submission=kind, rule={"policy": ["prefix1", "fixed2", "fixed4", "balanced", "separate", "active"]},
                    controls=["incumbent", "forecast", "full"],
                    metrics=["net", "gross", "paid", "regret", "executed", "harmful_accept", "positive_accepted"])
    if kind == "vintage-queue-tariff-microflow":
        return dict(submission=kind, rule={"policy": ["coarse", "history", "portable", "scoped", "known_scope"]},
                    controls=["coarse", "history", "known_scope"],
                    metrics=["total", "execution", "paid", "regret", "coverage", "wrong_unique", "rollback"])
    if kind == "vintage-queue-tariff-set-decision":
        return dict(submission=kind, rule={"policy": ["set", "latest", "entropy", "minimax1", "minimax2", "bayes2"]},
                    controls=["single", "set", "exact"],
                    metrics=["cost", "regret", "queries", "covered", "false_exact", "decision", "recovered"])
    if kind == "vintage-queue-tariff-falsification":
        import vintage_queue_tariff_falsification_experiment as falsification

        return dict(submission=kind, rule={"schedule": list(falsification.SCHEDULES)},
                    controls=["passive_model", "periodic_model", "geometry_model", "novelty_oracle"],
                    metrics=["cost", "first_conflict", "attempted", "accepted", "formula_present", "probes", "overruns"])
    if kind == "vintage-queue-tariff-synthesis":
        import vintage_queue_tariff_synthesis_experiment as tariff

        return dict(submission=kind, rule={"terms": list(tariff.synth.TERMS),
                    "method": ["greedy", "entropy", "decision"]},
                    controls=["historical", "linear", "greedy", "published"],
                    metrics=["cost", "regret", "has_decision", "formula_exact", "alternative_covered",
                             "wrong_exact_bill", "unsupported_dates"])
    if kind == "vintage-queue-contract-learning":
        import vintage_queue_contract_learning_experiment as contract

        return dict(submission=kind, rule={"gate": list(contract.choices())},
                    controls=["fixed", "bill", "bill_tools", "published", "published_stamp"],
                    metrics=["cost", "fee", "regret", "stamp", "registry", "distinguishing", "deliberate"])
    if kind == "vintage-queue-receipt-revalidation":
        import vintage_queue_receipt_revalidation_experiment as validation

        return dict(submission=kind, rule={"gate": list(validation.choices())},
                    controls=["no_read", "fixed_monitored", "short", "frequency"],
                    metrics=["cost", "payoff", "before", "after", "samples", "pairs", "pause", "install"])
    if kind == "vintage-queue-receipt-policy":
        import vintage_queue_receipt_policy_experiment as receipt

        return dict(submission=kind, rule={"gate": list(receipt.choices())},
                    controls=["no_read", "physical_with_logs"],
                    metrics=["cost", "payoff", "before_reads", "after_reports", "ordinary_reports", "switched"])
    if kind == "vintage-queue-empirical-receipt":
        import vintage_queue_empirical_receipt_experiment as empirical

        cfg = empirical.files.load(empirical.PROTOCOL)
        return dict(submission=kind, rule={"gate": list(empirical.choices(cfg))}, controls=["no_receipt"],
                    metrics=["cost", "actual_probe_payoff", "wrong_reorders", "purchases", "after_audit_cost"])
    if kind == "vintage-queue-decision-gate":
        import vintage_queue_decision_gate_experiment as decision

        cfg = decision.files.load(decision.PROTOCOL)
        return dict(submission=kind, rule={"gate": list(decision.choices(cfg))}, controls=["fifo"],
                    metrics=["net_cost", "wrong_enable_cost", "missed_gain", "probe_before_cost", "audit_after_cost"])
    if kind == "vintage-queue-transport":
        import vintage_queue_transport_experiment as transport

        cfg = transport.files.load(transport.PROTOCOL)
        return dict(submission=kind, rule={"gate": list(transport.choices(cfg))},
                    controls=["fifo"], metrics=["net_cost", "verified", "supported", "reorders", "harmful_reorders"])
    if kind == "vintage-queue-contrast":
        import vintage_queue_contrast_experiment as contrast

        cfg = contrast.files.load(contrast.PROTOCOL)
        return dict(submission=kind, rule={"gate": list(contrast.choices(cfg))},
                    controls=["fifo"], metrics=["net_cost", "verified", "reorders", "audit_fees", "harmful_reorders"])
    if kind == "vintage-feedback-queue":
        import vintage_feedback_queue_experiment as queue

        cfg = queue.files.load(queue.PROTOCOL)
        return dict(submission=kind, rule={"advance": cfg["advance_options"], "allow_probe": [False, True]},
                    deadlines=cfg["layouts"], metrics=["objective", "verified", "probes", "moved", "late"],
                    controls=["submission_fifo"])
    if kind == "vintage-endogenous-feedback":
        import vintage_endogenous_feedback_experiment as feedback

        cfg = feedback.files.load(feedback.PROTOCOL)
        return dict(submission=kind, rule={"horizon": cfg["horizons"], "margin": cfg["margins"]},
                    channels=cfg["visibility"], metrics=["objective", "fees", "verified", "audits"],
                    controls=["submission_no_audit"])
    if kind == "vintage-receipt-audit-value":
        import vintage_receipt_audit_value_experiment as audit

        cfg = audit.files.load(audit.PROTOCOL)
        return dict(submission=kind, rule={"horizon": cfg["horizons"], "retention_pct": cfg["retentions_pct"]},
                    metrics=["objective", "verified", "fees", "audits", "audit_fees"],
                    controls=["submission_no_extra"])
    if kind == "vintage-receipt-feedback":
        import vintage_receipt_feedback_calibration_experiment as feedback

        return dict(submission=kind, rule={"window": list(feedback.sim.WINDOWS), "include_failures": [True, False],
                      "audit": list(feedback.sim.AUDITS), "every": list(feedback.sim.CADENCES)},
                    metrics=["verified", "fees", "objective", "audits", "exposed_votes", "changed_evidence_jobs"])
    if kind == "vintage-active-action-evidence":
        import vintage_active_action_evidence_experiment as evidence

        cfg = evidence.files.load(evidence.PROTOCOL)
        return dict(submission=kind, rule={"target": list(evidence.sim.TARGETS), "stamp_min": [0, 101]},
                    budgets=cfg["budgets"], pricing=cfg["fees"], gate=cfg["thresholds"],
                    metrics=["verified", "authorized", "fees", "objective", "lookups", "hindsight_gap"])
    if kind == "financial-choice-augmentation":
        from financial_choice_augmentation_model import specification as augmentation_spec

        return augmentation_spec()
    if kind == "financial-choice-overlap":
        from financial_choice_overlap_model import specification as overlap_spec

        return overlap_spec()
    if kind == "financial-choice-reference":
        from financial_choice_reference_model import specification as reference_spec

        return reference_spec()
    if kind == "financial-choice-retry":
        from financial_choice_retry_model import specification as retry_spec

        return retry_spec()
    if kind == "financial-choice-branch":
        from financial_choice_budget_model import branch_specification

        return branch_specification()
    if kind == "financial-choice-budget":
        from financial_choice_budget_model import specification as budget_spec

        return budget_spec()
    if kind == "financial-choice-schedule":
        from financial_choice_schedule_model import specification as schedule_spec

        return schedule_spec()
    if kind == "financial-choice-delegate":
        from financial_choice_delegate_model import specification as delegate_spec

        return delegate_spec()
    if kind == "financial-choice-market":
        from financial_choice_market_model import specification as market_spec

        return market_spec()
    if kind == "financial-choice-demand":
        from financial_choice_demand_model import specification as demand_spec

        return demand_spec()
    if kind == "financial-choice-rpc":
        from financial_choice_rpc_model import specification as choice_spec

        return choice_spec()
    if kind == "financial-threshold-guard":
        from financial_threshold_guard_model import challenge_spec

        return challenge_spec()
    if kind == "financial-async-commit":
        from financial_async_commit_model import challenge_spec

        return challenge_spec()
    if kind == "vintage-joint-receipt-commit":
        import vintage_joint_receipt_commit_experiment as joint

        cfg = joint.files.load(joint.PROTOCOL)
        return dict(
            submission=kind,
            rule=dict(validate=list(joint.sim.VALIDATORS), repair=list(joint.sim.REPAIRS),
                      retry=list(joint.sim.RETRIES), attempts=[1, 5]),
            pricing=cfg["fees"],
            metrics=["acknowledged_valid", "unsafe_settlements", "duplicate_settlements", "unsettled",
                     "outcome_unknown", "fees", "elapsed_ticks"],
        )
    if kind == "vintage-receipt-lease":
        import vintage_fork_receipt_lease_experiment as lease

        cfg = lease.files.load(lease.PROTOCOL)
        return dict(
            submission=kind,
            rule=dict.fromkeys(cfg["traffic"], list(lease.sim.STRATEGIES)),
            pricing=cfg["fees"],
            sensitivities=cfg["lease_fee_sensitivity"],
            metrics=["fees", "lease_reuses", "wrong_scope", "wrong_epoch", "stale", "wrong_action", "net_saving"],
        )
    if kind == "vintage-receipt-epochs":
        import vintage_fork_receipt_epochs_experiment as epochs

        return dict(
            submission=kind,
            interfaces={"current": "the scope and delivery generations are current before the action",
                        "late": "the announced generations are one release behind", "purchase_only": "current generations appear on a paid quote"},
            rule={source: {"reset": list(epochs.sim.RESET), "hits": list(epochs.sim.HITS), "audit_every": [0, 20]}
                  for source in epochs.sim.VISIBILITY},
            metrics=["wrong_scope", "broken_epoch", "stale", "wrong_action", "invalidated", "cost_saving", "net_saving"],
            pricing=epochs.files.load(epochs.PROTOCOL)["fees"],
        )
    if kind == "vintage-fork-quote":
        import vintage_fork_quote_value as quote_value

        return {
            "submission": kind,
            "output": {
                "need_quote": "SQL scalar returning 0 to skip or 1 to buy the successor booking notice for four units",
                "action": "SQL scalar returning 0 for snapshot or 1 for regional acquisition",
            },
            "fields": {f: FORK_PARAMETERS[f] for f in quote_value.public_fields()},
            "action_only": {"quote16": "-1 if skipped, 0 if the successor snapshot is unavailable, 1 if its quote is 16"},
            "weighting": "Both offers have equal weight within a matched pair. Results for the prospective and earlier receiver cohorts are reported separately.",
        }
    if kind == "vintage-fork":
        return {"submission": kind, "output": {"action": "SQL scalar returning 0 to download the quoted snapshot, or 1 to continue regional acquisition"},
                "fields": dict(FORK_PARAMETERS), "tool_codes": FORK_TOOLS,
                "timing": "The expressions are evaluated only where the two programs would first pay for different replies. All already arrived inputs and earlier spends are held fixed. Offline scoring includes the remaining lifecycle and the cache each choice actually leaves."}
    if kind == "vintage-intervention":
        return {"submission": kind, "interface": lifecycle.author.INTERFACE.replace("0, 1, 2 or 3", "-1, 0, 1, 2 or 3"),
                "intervention": "At scored warm release boundaries, action -1 preserves the incumbent. Actions 0 through 3 apply only at that boundary. A rejected action falls back to the incumbent. Next-release price is unknown. The scoring output includes the paired baseline and actual edit counts.",
                "fields": lifecycle.author.FIELDS, "protocol": intervention.files.load(intervention.PROTOCOL)}
    if kind == "vintage-lifecycle":
        return dict(submission=kind, interface=lifecycle.author.INTERFACE,
                    fields=lifecycle.author.FIELDS,
                    protocol=lifecycle.writers.files.load(lifecycle.author.PROTOCOL))
    if kind == "vintage-budget":
        return dict(submission=kind, interface=budget.authored.INTERFACE,
                    fields=budget.authored.FIELDS,
                    protocol=budget.writers.files.load(budget.authored.PROTOCOL))
    if kind == "vintage-notice":
        return dict(submission=kind, interface=notices.authored.INTERFACE,
                    fields=notices.authored.FIELDS,
                    protocol=notices.writers.files.load(notices.authored.PROTOCOL))
    if kind == "vintage-probe":
        return dict(submission=kind, interface=vintage_probes.writers.INTERFACE,
                    fields=vintage_probes.writers.FIELDS,
                    gated_interface=vintage_uk.edit.GATED,
                    protocol=vintage_probes.writers.files.load(vintage_probes.writers.PROTOCOL),
                    external_confirmation=vintage_probes.writers.files.load(vintage_uk.edit.PROTOCOL))
    if kind == "origin-codec":
        return dict(
            submission=kind,
            output={"stamp": ["physical", "root"], "bit": codec.BITS},
            receiver=acquisition.data.files.load(codec.destination.PROTOCOL),
            unseen=acquisition.data.files.load(unseen_calls.PROTOCOL),
        )
    if kind == "origin-relations":
        return dict(
            submission=kind,
            interface=origin_relations.prompt(0, "documentation"),
            writer="physical",
            receiver=acquisition.data.files.load(origin_relations.PROTOCOL),
        )
    if kind == "origin-acquire":
        return dict(
            submission=kind,
            observed_fields=acquisition.NAMES,
            interface=acquisition.CONTRACT,
            receiver=acquisition.data.files.load(acquisition.PROTOCOL),
        )
    if kind == "origin-memory":
        return dict(
            submission=kind,
            observed_fields=origin_memory.FIELDS,
            interface=origin_memory.CONTRACT + origin_memory.CHANGE,
            receiver=acquisition.data.files.load(origin_memory.PROTOCOL),
        )
    if kind == "tick-sequence":
        return dict(
            submission=kind,
            output={"lookup": "one SQLite scalar returning 0 or 1"},
            observed_fields=ticks.policy.FIELDS,
            interface="Each of two markets supplies two observed 48-hour windows around successive official tick changes. Purchases install the effective tick. Installation persists across the unobserved gap. Age follows elapsed wall time, while a gap or a changed tick clears the evidence streak. The symbols, dates, number of future events and direction are not policy fields.",
            receiver="Reports purchases, stale minutes and detection delay for each observed window, with no cost or claimed observations inside the gap.",
        )
    if kind == "tick-continuous":
        return dict(
            submission=kind,
            output={"lookup": "one SQLite scalar returning 0 or 1"},
            observed_fields=ticks.policy.FIELDS,
            interface="Start with the old price tick. Consult the source on demand and continue monitoring after receiving any updated tick. Inputs measure the current first-trade price against the currently installed price grid. A new tick resets the coarse streak. Any lookup resets age. Empty observations break the streak. Age, the installed tick, and streak persist across midnight. Existing orders may still execute on their original ticks.",
            receiver="Three consecutive UTC days per instrument across four markets. All submissions share an initial read. Cost is wrong-tick minutes plus 15 times additional authority reads. Source-check and post-confirmation counts are also scored separately.",
        )
    if kind == "tick-repair":
        return dict(
            submission=kind,
            output={"lookup": "one SQLite scalar returning 0 or 1"},
            observed_fields=ticks.policy.FIELDS,
            interface=tick_repair.prompt(0, "both", tick_repair.development())
            + " The LUNA development run combines real price observations with an assigned constant spot rule. Its historical all-day validity is unverified.",
            receiver="Eight new days, including two opposite tick changes under one notice. Synthetic uninterrupted evidence is scored separately across all 120 possible change times and an unchanged control.",
        )
    if kind == "tick-transfer":
        return dict(
            submission=kind,
            output={"lookup": "one SQLite scalar returning 0 or 1"},
            observed_fields=ticks.policy.FIELDS,
            interface=ticks.policy.CONTRACT.strip(),
            receiver="Four distinct published tick updates in both directions and the four matching prior days. The time unit is one UTC minute. A closed minute with no trades still advances the lookup clock. An invalid decision buys a lookup. Results identify stale new-order price validation, formal-source purchases and their joint cost, with weight 15 as the registered comparison.",
        )
    if kind == "rule-timing":
        return dict(
            submission=kind,
            output={"lookup": "one SQLite scalar returning integer 0 or 1"},
            observed_fields=["size", "hundred", "streak", "since_last"],
            interface="One XBTUSD aggregate trade amount per observed minute. The policy can use :size, :hundred (is size divisible by 100), :streak (current consecutive multiple-of-100 observations) and :since_last (observations since the latest lookup, including this one). Return 1 to purchase the current formally effective rule, 0 to keep the most recently confirmed rule. Invalid output causes a paid lookup. The clock starts after an initial known unit of one. A confirmed unit of 100 persists for this one-change episode.",
            receiver="June 7–9, 2021 trade transition. The effective timestamp is withheld from policy execution. Lookup cost and response delay are scored under this published historical episode. An external submission can overfit a public episode.",
        )
    if kind == "lots":
        return dict(
            submission=kind,
            output={"design": "shared or indexed", "shares": "one SQLite scalar"},
            interface=indexed.prompt(0, "editable", "blind", {}),
            receiver="Public XBTUSD snapshots from 2021-04-01, 05-01, 07-01 and 08-01. Each submitted rule is measured twice, once in single contracts and once in normalized 100-contract lots. The historical lawful lot is 1 on the first two dates and 100 on the last two. The default always assigns 100 physical contracts per missing queue. Empty translated intervals are decided before the program executes. Source grades include wrong answers, redundant reads, physically invalid proposed books and both fixed and lagged volume bands.",
        )
    if kind == "indexed":
        return dict(
            submission=kind,
            output={"design": "shared or indexed", "shares": "one SQLite scalar"},
            interface=indexed.prompt(0, "editable", "blind", {}),
            receiver="2- and 3-level depth queries, inclusive bands at familiar and new centers, disjoint source messages for five stocks. Each issued book is scored by execution; results also identify repairs and regressions against the previous shared program.",
        )
    if kind == "band":
        return dict(
            submission=kind,
            observed_fields=list(BAND_FIELDS),
            output={"first": "SQLite scalar", "second": "SQLite scalar"},
            interface="Use one executable hypothetical book to check whether post-event affected-side depth is in the inclusive interval [lo,hi]. known counts shares in retained post-event levels among the first two. missing is the number of additional levels required. flag is the default interval decision when each missing level has 100 shares. Submit the first and second missing quantities in order; required quantities must be positive integers. Return two integer zeros to skip a simulation. A known book requires no simulation. A valid hypothetical book buys a source read only if its interval flag differs from the default. Invalid programs fall back to buying. Invalid runtime sizes are scored per decision.",
            receiver="Familiar and held centers, three interval widths, and five stocks. Reports missing necessary reads, actual wrong answers, unnecessary reads, invalid outputs, extra virtual executions and total source reads.",
        )
    if kind.startswith("threshold-"):
        mode = "direct" if kind == "threshold-read" else "simulate"
        return dict(
            submission=kind,
            interface=threshold.prompt(0, mode, 0, "initial"),
            output={"choice": "a SQLite scalar returning integer 0 or 1"},
            observed_fields=list(threshold.FIELDS),
            receiver="One trading day. Five names. Time-split results for both familiar and held limits, source reads, wrong answers and extra virtual simulations.",
        )
    contract = agent.CONTRACT if kind == "gate" else cf.CONTRACT
    if kind == "intervention":
        contract += (
            " The uniform guarantee is on receipts where both proposed completions have positive bid prices. "
            "A worst retained bid above 20 cents suffices for every parameter pair in the grid."
        )
    return dict(
        submission=kind,
        interface=contract,
        queries={t: x[0] for t, x in agent.TASK_TEXT.items()},
        archive="LOBSTER public Nasdaq samples for 2012-06-21. AAPL before 11:00 supplies development/validation. Final replay is noon to close for AAPL and four held symbols.",
        fields=list(bench.FIELDS),
        stats="Source reads, wrong emitted values, unsafe direct decisions, and unnecessary reads under the specified hidden-tail model.",
    )


def score(kind, submission):
    if not isinstance(submission, dict):
        raise ValueError("Expected a submission object")
    if kind == "finch-financial-loss":
        import finch_financial_loss_experiment as finance

        spec = specification(kind)
        if (set(submission) != set(spec["rule"])
                or any(submission[key] not in allowed for key, allowed in spec["rule"].items())):
            raise ValueError("Expected a registered FINCH financial-loss policy and setting")
        path = "/".join(submission[k] for k in ("archive", "layout", "schedule", "price"))
        row = finance.checked()["sessions"][path]
        labels = dict.fromkeys((submission["policy"], *spec["controls"]))
        return dict(oracle_paid_ticks=row["oracle_paid_ticks"], policies={m: row["policies"][m] for m in labels})
    if kind == "finch-drift-renewal":
        import finch_drift_renewal_experiment as drift

        spec = specification(kind)
        if (set(submission) != set(spec["rule"])
                or any(type(submission[k]) is not int for k in ("cap", "bundle_price", "addon_price"))
                or any(submission[key] not in allowed for key, allowed in spec["rule"].items())):
            raise ValueError("Expected registered renewal settings, quote prices, and exposure cap")
        if drift.history.study.load(drift.SEAL) != drift.hashes():
            raise ValueError("The FINCH drift renewal experiment changed")
        key = "/".join(str(submission[k]) for k in ("workload", "schedule", "bundle_price", "addon_price"))
        rows = drift.history.study.load(drift.REPORT)["conditions"][key]
        mode = f"{submission['policy']}/{submission['cap']}"
        return {label: rows[label] for label in (mode, *spec["controls"])}
    if kind == "finch-capability-discovery":
        import finch_capability_discovery_experiment as discovery

        spec = specification(kind)
        if (set(submission) != set(spec["rule"]) or type(submission["price"]) is not int
                or type(submission["horizon"]) is not int
                or any(submission[key] not in allowed for key, allowed in spec["rule"].items())):
            raise ValueError("Expected an authorized discovery policy, workload, quote, horizon, and prior")
        if discovery.study.load(discovery.SEAL) != discovery.hashes():
            raise ValueError("The FINCH discovery experiment changed")
        key = "/".join(str(submission[k]) for k in ("prior", "workload", "horizon", "price"))
        entries = discovery.study.load(discovery.REPORT)["matrix"][key]
        return {label: entries[label] for label in (submission["policy"], *spec["controls"])}
    if kind == "finch-negative-capability":
        import finch_negative_capability_experiment as negative

        spec = specification(kind)
        if (set(submission) != set(spec["rule"]) or type(submission["price"]) is not int
                or any(submission[key] not in allowed for key, allowed in spec["rule"].items())):
            raise ValueError("Expected a registered capability policy, product, profile, and price")
        if negative.study.load(negative.SEAL) != negative.hashes():
            raise ValueError("The FINCH capability replay changed")
        raw = negative.study.load(negative.REPORT)["states"][submission["profile"]][submission["product"]]
        price = str(submission["price"])
        return {label: dict(raw[label], total_cost=raw[label]["total_ticks"][price])
                for label in (submission["policy"], *spec["controls"])}
    if kind == "finch-effect-discovery":
        import finch_effect_discovery_experiment as effect

        spec = specification(kind)
        if (set(submission) != set(spec["rule"]) or type(submission["settled_price"]) is not int
                or any(submission[key] not in allowed for key, allowed in spec["rule"].items())):
            raise ValueError("Expected a registered FINCH dependency policy and settlement price")
        if effect.load(effect.SEAL) != effect.hashes():
            raise ValueError("The FINCH dependency discovery experiment changed")
        report = effect.load(effect.REPORT)["metrics"]
        price = str(submission["settled_price"])
        methods = (submission["policy"], *spec["controls"])
        return {label: dict(report[label], total_cost=report[label]["tick_cost"][price]) for label in methods}
    if kind == "finch-release-revalidation":
        import finch_release_experiment as finch

        spec = specification(kind)
        if (set(submission) != set(spec["rule"]) or type(submission["settled_price"]) is not int
                or any(submission[key] not in values for key, values in spec["rule"].items())):
            raise ValueError("Expected a registered FINCH policy, evidence channel, and price")
        if finch.hashes() != json.loads(finch.SEAL.read_text()):
            raise ValueError("The FINCH release benchmark changed")
        data = json.loads(finch.REPORT.read_text())
        key = f"{submission['policy']}/{submission['channel']}"
        price = str(submission["settled_price"])
        labels = (key, *spec["controls"])
        return {label: dict(data["totals"][label], total_cost=data["totals"][label]["total_at_prices"][price])
                for label in labels}
    if kind == "vintage-queue-decision-revalidation":
        import vintage_queue_decision_revalidation_experiment as revalidation

        spec = specification(kind)
        if (set(submission) != set(spec["rule"]) or type(submission["read_budget"]) is not int
                or any(submission[key] not in values for key, values in spec["rule"].items())):
            raise ValueError("Expected a registered decision revalidation policy, budget, and contract")
        if revalidation.hashes() != revalidation.bench.files.load(revalidation.SEAL):
            raise ValueError("The decision revalidation experiment changed")
        data = revalidation.bench.files.load(revalidation.REPORT)
        results = data["report"][submission["contract"]]["results"]
        key = f"{submission['policy']}/{submission['read_budget']}"
        labels = (key, "frozen/0", "no_read/0", "fitted_point/0", f"all_ambiguous/{data['ambiguous']}")
        return {name: results[name] for name in labels}
    if kind == "vintage-queue-trace-reopen":
        import vintage_queue_trace_reopen_experiment as reopen

        spec = specification(kind)
        if (set(submission) != set(spec["rule"]) or type(submission["read_budget"]) is not int
                or any(submission[key] not in values for key, values in spec["rule"].items())):
            raise ValueError("Expected a registered evidence query policy and read budget")
        if reopen.hashes() != reopen.bench.files.load(reopen.SEAL):
            raise ValueError("The targeted evidence replay score inputs changed")
        report = reopen.bench.files.load(reopen.REPORT)
        budget = submission["read_budget"]
        key = f"{submission['policy']}/{budget}"
        controls = ("zero", f"fixed_shuffle/{budget}", "all_ambiguous")
        rows = report["deployment"]
        return dict(queries={label: report["queries"][label] for label in (key, *controls)},
                    deployment={name: {label: group[label] for label in (key, *controls)}
                                for name, group in rows.items()})
    if kind == "vintage-queue-trace-feedback":
        import vintage_queue_trace_feedback_experiment as feedback

        spec = specification(kind)
        if set(submission) != {"policy", "resolution"} or any(submission[k] not in values
                                                             for k, values in spec["rule"].items()):
            raise ValueError("Expected a registered trace learner and bill resolution")
        if feedback.hashes() != feedback.bench.files.load(feedback.SEAL):
            raise ValueError("The trace-feedback score inputs changed")
        rows = feedback.bench.files.load(feedback.REPORT)["results"]
        return {name: dict(submission=group[f"{submission['resolution']}/{submission['policy']}"],
                           invoice=group[f"{submission['resolution']}/invoice"])
                for name, group in rows.items()}
    if kind == "vintage-queue-execution-learning":
        import vintage_queue_execution_learning_experiment as logging

        spec = specification(kind)
        if set(submission) != {"policy", "resolution"} or any(submission[k] not in allowed
                                                             for k, allowed in spec["rule"].items()):
            raise ValueError("Expected a registered execution learner and bill resolution")
        if logging.hashes() != logging.bench.files.load(logging.SEAL):
            raise ValueError("Execution-learning score inputs changed")
        regimes = logging.bench.files.load(logging.SUMMARY)["deployment"]
        key = f"{submission['resolution']}/{submission['policy']}"
        greedy = f"{submission['resolution']}/greedy"
        return {name: dict(submission=value[key], prior=value["prior"], greedy=value[greedy])
                for name, value in regimes.items()}
    if kind == "vintage-queue-invoice-feedback":
        import vintage_queue_bucketed_invoice_experiment as invoice

        spec = specification(kind)
        if set(submission) != {"policy", "resolution"} or any(submission[k] not in allowed
                                                             for k, allowed in spec["rule"].items()):
            raise ValueError("Expected a registered invoice policy and resolution")
        basis = invoice.base if submission["resolution"] == "exact" else invoice
        if basis.hashes() != basis.bench.files.load(basis.SEAL):
            raise ValueError("The costed invoice evaluation changed")
        report = basis.bench.files.load(basis.REPORT)["results"]
        if submission["resolution"] != "exact":
            report = report[submission["resolution"]]
        policies = {"submission": submission["policy"], **{k: k for k in spec["controls"]}}
        return {contract: {role: dict(outcomes[name],
                                     net_after_training_audit=outcomes[name].get(
                                         "net_after_training_audit", outcomes[name].get("after_audit")))
                           for role, name in policies.items()} for contract, outcomes in report.items()}
    if kind == "vintage-queue-calibrated-claims":
        import vintage_queue_interactive_calibration_experiment as calibration

        spec = specification(kind)
        if set(submission) != {"policy"} or submission["policy"] not in spec["rule"]["policy"]:
            raise ValueError("Expected a registered acquisition calibration")
        if calibration.hashes() != calibration.bench.files.load(calibration.SEAL):
            raise ValueError("Calibration score input changed")
        report = calibration.bench.files.load(calibration.RESULT)["rollouts"]
        return {profile: {"submission": rows[submission["policy"]], **{k: rows[k] for k in spec["controls"]}}
                for profile, rows in report.items()}
    if kind == "vintage-queue-interactive":
        import vintage_queue_interactive_experiment as execution

        spec = specification(kind)
        if set(submission) != {"policy"} or submission["policy"] not in spec["rule"]["policy"]:
            raise ValueError("Expected a registered interactive reference controller")
        if execution.hashes() != execution.files.load(execution.SEAL):
            raise ValueError("Interactive score input changed")
        report = execution.files.load(execution.SUMMARY)
        return {condition: {"submission": rows[submission["policy"]], **{k: rows[k] for k in spec["controls"]}}
                for condition, rows in report.items()}
    if kind == "vintage-queue-byproduct-evidence":
        import vintage_queue_byproduct_evidence_experiment as byproducts

        spec = specification(kind)
        if set(submission) != {"policy"} or submission["policy"] not in spec["rule"]["policy"]:
            raise ValueError("Expected a registered byproduct evidence policy")
        if byproducts.hashes() != byproducts.files.load(byproducts.SEAL):
            raise ValueError("Byproduct evidence score input changed")
        report = byproducts.files.load(byproducts.SUMMARY)["profiles"]
        return {panel: {"submission": rows[submission["policy"]], **{k: rows[k] for k in spec["controls"]}}
                for panel, rows in report.items()}
    if kind == "vintage-queue-anchor-evidence":
        import vintage_queue_anchor_evidence_experiment as anchors

        spec = specification(kind)
        if set(submission) != {"policy"} or submission["policy"] not in spec["rule"]["policy"]:
            raise ValueError("Expected a registered anchor comparison policy")
        if anchors.hashes() != anchors.files.load(anchors.SEAL):
            raise ValueError("Anchor comparison score input changed")
        report = anchors.files.load(anchors.SUMMARY)["profiles"]
        return {panel: {"submission": rows[submission["policy"]], **{k: rows[k] for k in spec["controls"]}}
                for panel, rows in report.items()}
    if kind == "vintage-queue-route-evidence":
        import vintage_queue_route_evidence_experiment as routing

        spec = specification(kind)
        if set(submission) != {"policy"} or submission["policy"] not in spec["rule"]["policy"]:
            raise ValueError("Expected a registered route disclosure policy")
        if routing.hashes() != routing.files.load(routing.SEAL):
            raise ValueError("Route disclosure score input changed")
        report = routing.files.load(routing.SUMMARY)["profiles"]
        return {panel: {"submission": rows[submission["policy"]], **{k: rows[k] for k in spec["controls"]}}
                for panel, rows in report.items()}
    if kind == "vintage-queue-drift-probe":
        import vintage_queue_drift_probe_experiment as drift

        spec = specification(kind)
        if set(submission) != {"policy"} or submission["policy"] not in spec["rule"]["policy"]:
            raise ValueError("Expected a registered silent-drift policy")
        for relative, digest in drift.files.load(drift.SEAL).items():
            if drift.files.sha((drift.ROOT / relative).read_bytes()) != digest:
                raise ValueError(f"Silent-drift score input changed: {relative}")
        report = drift.files.load(drift.SUMMARY)["profiles"]
        return {panel: {"submission": rows[submission["policy"]], **{k: rows[k] for k in spec["controls"]}}
                for panel, rows in report.items()}
    if kind == "vintage-queue-codec-learning":
        import vintage_queue_codec_learning_experiment as decoder

        spec = specification(kind)
        if set(submission) != {"policy"} or submission["policy"] not in spec["rule"]["policy"]:
            raise ValueError("Expected a registered receipt decoding policy")
        for relative, digest in decoder.files.load(decoder.SEAL).items():
            if decoder.files.sha((decoder.ROOT / relative).read_bytes()) != digest:
                raise ValueError(f"Codec replay input changed: {relative}")
        report = decoder.files.load(decoder.SUMMARY)["profiles"]
        return {panel: {"submission": rows[submission["policy"]], **{k: rows[k] for k in spec["controls"]}}
                for panel, rows in report.items()}
    if kind == "vintage-queue-receipt-reconstruction":
        import vintage_queue_receipt_reconstruction_experiment as reconstruction

        spec = specification(kind)
        if set(submission) != {"policy"} or submission["policy"] not in spec["rule"]["policy"]:
            raise ValueError("Expected a registered receipt reconstruction policy")
        for relative, digest in reconstruction.files.load(reconstruction.SEAL).items():
            if reconstruction.files.sha((reconstruction.ROOT / relative).read_bytes()) != digest:
                raise ValueError(f"Receipt reconstruction score input changed: {relative}")
        report = reconstruction.files.load(reconstruction.SUMMARY)["profiles"]
        return {panel: {"submission": rows[submission["policy"]], **{k: rows[k] for k in spec["controls"]}}
                for panel, rows in report.items()}
    if kind == "vintage-queue-certificate-curve":
        import vintage_queue_certificate_curve_experiment as validation

        spec = specification(kind)
        if set(submission) != {"policy"} or submission["policy"] not in spec["rule"]["policy"]:
            raise ValueError("Expected a registered proof-depth policy")
        for relative, digest in validation.files.load(validation.SEAL).items():
            if validation.files.sha((validation.ROOT / relative).read_bytes()) != digest:
                raise ValueError(f"Certified path score input changed: {relative}")
        report = validation.files.load(validation.SUMMARY)["profiles"]
        return {panel: {"submission": rows[submission["policy"]], **{k: rows[k] for k in spec["controls"]}}
                for panel, rows in report.items()}
    if kind == "vintage-queue-joint-evidence":
        import vintage_queue_joint_evidence_experiment as joint

        spec = specification(kind)
        if set(submission) != {"policy"} or submission["policy"] not in spec["rule"]["policy"]:
            raise ValueError("Expected a registered joint-evidence policy")
        for path, digest in joint.files.load(joint.SEAL).items():
            if joint.files.sha((joint.ROOT / path).read_bytes()) != digest:
                raise ValueError(f"Joint-evidence score input changed: {path}")
        report = joint.files.load(joint.SUMMARY)["profiles"]
        return {panel: {"submission": rows[submission["policy"]], **{k: rows[k] for k in spec["controls"]}}
                for panel, rows in report.items()}
    if kind == "vintage-queue-paired-stop":
        import vintage_queue_paired_stop_experiment as paired

        spec = specification(kind)
        if set(submission) != {"policy"} or submission["policy"] not in spec["rule"]["policy"]:
            raise ValueError("Expected a registered paired execution policy")
        for path, digest in paired.files.load(paired.SEAL).items():
            if paired.files.sha((paired.ROOT / path).read_bytes()) != digest:
                raise ValueError(f"Paired execution score input changed: {path}")
        report = paired.files.load(paired.SUMMARY)["profiles"]
        return {name: {"submission": values[submission["policy"]], **{k: values[k] for k in spec["controls"]}}
                for name, values in report.items()}
    if kind == "vintage-queue-tariff-microflow":
        import vintage_queue_tariff_microflow_experiment as pilot

        spec = specification(kind)
        if set(submission) != {"policy"} or submission["policy"] not in spec["rule"]["policy"]:
            raise ValueError("Expected a registered pilot acquisition policy")
        for path, digest in pilot.files.load(pilot.SEAL).items():
            if pilot.files.sha((pilot.ROOT / path).read_bytes()) != digest:
                raise ValueError(f"Pilot score input changed: {path}")
        report = pilot.files.load(pilot.SUMMARY)["profiles"]
        return {name: {"submission": rows[submission["policy"]], **{k: rows[k] for k in spec["controls"]}}
                for name, rows in report.items()}
    if kind == "vintage-queue-tariff-set-decision":
        import vintage_queue_tariff_set_decision_experiment as decision

        spec = specification(kind)
        if (set(submission) != {"policy"} or type(submission["policy"]) is not str
                or submission["policy"] not in spec["rule"]["policy"]):
            raise ValueError("Expected a registered set decision policy")
        for path, digest in decision.files.load(decision.SEAL).items():
            if decision.files.sha((decision.ROOT / path).read_bytes()) != digest:
                raise ValueError(f"Set-decision score input changed: {path}")
        report = decision.files.load(decision.SUMMARY)["profiles"]
        return {name: {"submission": rows[submission["policy"]], **{k: rows[k] for k in spec["controls"]}}
                for name, rows in report.items()}
    if kind == "vintage-queue-tariff-falsification":
        import vintage_queue_tariff_falsification_experiment as falsification

        if (set(submission) != {"schedule"} or type(submission["schedule"]) is not str
                or submission["schedule"] not in falsification.SCHEDULES):
            raise ValueError("Expected one registered audit schedule")
        for path, digest in falsification.files.load(falsification.SEAL).items():
            if falsification.files.sha((falsification.ROOT / path).read_bytes()) != digest:
                raise ValueError(f"Active falsification scoring input changed: {path}")
        selected = submission["schedule"] + "_model"
        report = falsification.files.load(falsification.SUMMARY)["profiles"]
        controls = specification(kind)["controls"]
        return {name: {"submission": rows[selected], **{k: rows[k] for k in controls}}
                for name, rows in report.items() if selected in rows}
    if kind == "vintage-queue-tariff-synthesis":
        import vintage_queue_tariff_synthesis_experiment as tariff

        candidate = tariff.parse_sketch(json.dumps(submission, ensure_ascii=False))
        if candidate is None:
            raise ValueError("Expected a tariff sketch containing registered terms and a planning method")
        cfg = tariff.files.load(tariff.PROTOCOL)
        fit = tariff.files.load(tariff.FIT)
        result, _ = tariff.panel(cfg, fit, extra={"submission": candidate}, retain=False)
        keys = ("submission", *specification(kind)["controls"])
        return {name: {key: rows[key] for key in keys} for name, rows in result["profiles"].items()}
    if kind == "vintage-queue-contract-learning":
        import vintage_queue_contract_learning_experiment as contract

        menu = contract.choices()
        if set(submission) != {"gate"} or type(submission["gate"]) is not str or submission["gate"] not in menu:
            raise ValueError("Expected one registered contract learning policy")
        cfg = contract.files.load(contract.PROTOCOL)
        fit = contract.files.load(contract.FIT)
        result, _ = contract.panel(cfg, fit, extra={"submission": menu[submission["gate"]]}, retain=False)
        keys = ("submission", *specification(kind)["controls"])
        return {name: {key: rows[key] for key in keys} for name, rows in result["profiles"].items()}
    if kind == "vintage-queue-receipt-revalidation":
        import vintage_queue_receipt_revalidation_experiment as validation

        menu = validation.choices()
        if set(submission) != {"gate"} or type(submission["gate"]) is not str or submission["gate"] not in menu:
            raise ValueError("Expected one registered receipt revalidation policy")
        cfg = validation.files.load(validation.PROTOCOL)
        fit = validation.files.load(validation.FIT)
        report, _ = validation.panel(cfg, fit, extra={"submission": menu[submission["gate"]]})
        keys = ("submission", *specification(kind)["controls"])
        return {name: {key: rows[key] for key in keys} for name, rows in report["profiles"].items()}
    if kind == "vintage-queue-receipt-policy":
        import vintage_queue_receipt_policy_experiment as receipt

        choices = receipt.choices()
        if set(submission) != {"gate"} or type(submission["gate"]) is not str or submission["gate"] not in choices:
            raise ValueError("Expected one registered receipt policy")
        cfg = receipt.files.load(receipt.PROTOCOL)
        fit = receipt.files.load(receipt.FIT)
        panel, _ = receipt.panel(cfg, fit, extra={"submission": choices[submission["gate"]]})
        keys = ("submission", "no_read", "physical_with_logs")
        return {name: {key: rows[key] for key in keys} for name, rows in panel["profiles"].items()}
    if kind == "vintage-queue-empirical-receipt":
        import vintage_queue_empirical_receipt_experiment as empirical

        cfg = empirical.files.load(empirical.PROTOCOL)
        if set(submission) != {"gate"} or type(submission["gate"]) is not str or submission["gate"] not in empirical.choices(cfg):
            raise ValueError("Expected one registered empirical receipt gate")
        fit = empirical.files.load(empirical.FIT)
        panel, _ = empirical.panel(cfg, fit | {"chosen": {"submission": submission["gate"]}})
        return {p: {n: rows[n] for n in ("submission", "no_receipt")} for p, rows in panel["profiles"].items()}
    if kind == "vintage-queue-decision-gate":
        import vintage_queue_decision_gate_experiment as decision

        cfg = decision.files.load(decision.PROTOCOL)
        if set(submission) != {"gate"} or type(submission["gate"]) is not str or submission["gate"] not in decision.choices(cfg):
            raise ValueError("Expected one registered action-calibration gate")
        fit = decision.files.load(decision.FIT)
        panel, _ = decision.panel(cfg, fit | {"chosen": {"submission": submission["gate"]}})
        return {p: {n: rows[n] for n in ("submission", "fifo")} for p, rows in panel["profiles"].items()}
    if kind == "vintage-queue-transport":
        import vintage_queue_transport_experiment as transport

        cfg = transport.files.load(transport.PROTOCOL)
        if set(submission) != {"gate"} or type(submission["gate"]) is not str or submission["gate"] not in transport.choices(cfg):
            raise ValueError("Expected one registered history-matching gate")
        fit = transport.files.load(transport.FIT)
        panel, _ = transport.panel(cfg, fit | {"chosen": {"submission": submission["gate"]}})
        return {p: {n: rows[n] for n in ("submission", "fifo")} for p, rows in panel["profiles"].items()}
    if kind == "vintage-queue-contrast":
        import vintage_queue_contrast_experiment as contrast

        cfg = contrast.files.load(contrast.PROTOCOL)
        if set(submission) != {"gate"} or type(submission["gate"]) is not str or submission["gate"] not in contrast.choices(cfg):
            raise ValueError("Expected one registered queue contrast gate")
        fit = contrast.files.load(contrast.FIT)
        panel, _ = contrast.panel(cfg, fit | {"chosen": {"submission": submission["gate"]}})
        return {p: {n: rows[n] for n in ("submission", "fifo")} for p, rows in panel["profiles"].items()}
    if kind == "vintage-feedback-queue":
        import vintage_feedback_queue_experiment as queue

        cfg = queue.files.load(queue.PROTOCOL)
        queue.parse(submission, cfg)
        fit = queue.files.load(queue.FIT)
        panel, _ = queue.panel(cfg, fit | {"programs": {"submission": submission}})
        names = ("submission", "submission_fifo")
        return {p: {n: rows[n] for n in names} for p, rows in panel["profiles"].items()}
    if kind == "vintage-endogenous-feedback":
        import vintage_endogenous_feedback_experiment as feedback

        cfg = feedback.files.load(feedback.PROTOCOL)
        feedback.parse(submission, cfg)
        fitted = feedback.files.load(feedback.FIT)
        panel, _ = feedback.panel(cfg, fitted | {"programs": {"submission": submission}})
        names = ("submission", "submission_no_audit")
        return {p: {n: rows[n] for n in names} for p, rows in panel["profiles"].items()}
    if kind == "vintage-receipt-audit-value":
        import vintage_receipt_audit_value_experiment as audit

        cfg = audit.files.load(audit.PROTOCOL)
        audit.parse(submission, cfg)
        frozen = audit.files.load(audit.FIT)
        panel, _ = audit.panel(cfg, frozen | {"programs": {"submission": submission}})
        names = ("submission", "submission_no_extra")
        return {p: {n: rows[n] for n in names} for p, rows in panel["profiles"].items()}
    if kind == "vintage-receipt-feedback":
        import vintage_receipt_feedback_calibration_experiment as feedback

        feedback.sim.parse(submission)
        cfg = feedback.files.load(feedback.PROTOCOL)
        frozen = feedback.freeze(cfg)
        panel, _ = feedback.panel(cfg, frozen | {"rules": {"submission": submission}})
        return {profile: methods["submission"] for profile, methods in panel["profiles"].items()}
    if kind == "vintage-active-action-evidence":
        import vintage_active_action_evidence_experiment as evidence

        evidence.sim.parse(submission)
        cfg = evidence.files.load(evidence.PROTOCOL)
        frozen = evidence.freeze(cfg)
        panel, _ = evidence.replay(cfg, frozen | {"programs": {"submission": submission}})
        return {case: methods["submission"] for case, methods in panel["grouped"].items()}
    if kind == "financial-choice-augmentation":
        from financial_choice_augmentation_model import grade

        return grade(submission)
    if kind == "financial-choice-overlap":
        from financial_choice_overlap_model import grade

        return grade(submission)
    if kind == "financial-choice-reference":
        from financial_choice_reference_model import grade

        return grade(submission)
    if kind == "financial-choice-retry":
        from financial_choice_retry_model import grade

        return grade(submission)
    if kind == "financial-choice-branch":
        from financial_choice_budget_model import branch_grade

        return branch_grade(submission)
    if kind == "financial-choice-budget":
        from financial_choice_budget_model import grade

        return grade(submission)
    if kind == "financial-choice-schedule":
        from financial_choice_schedule_model import grade

        return grade(submission)
    if kind == "financial-choice-delegate":
        from financial_choice_delegate_model import grade

        return grade(submission)
    if kind == "financial-choice-market":
        from financial_choice_market_model import grade

        return grade(submission)
    if kind == "financial-choice-demand":
        from financial_choice_demand_model import grade

        return grade(submission)
    if kind == "financial-choice-rpc":
        from financial_choice_rpc_model import grade

        return grade(submission)
    if kind == "financial-threshold-guard":
        from financial_threshold_guard_model import challenge_grade

        return challenge_grade(submission)
    if kind == "financial-async-commit":
        from financial_async_commit_model import challenge_grade

        return challenge_grade(submission)
    if kind == "vintage-joint-receipt-commit":
        import vintage_joint_receipt_commit_experiment as joint

        joint.sim.parse(submission)
        cfg = joint.files.load(joint.PROTOCOL)
        frozen = joint.freeze(cfg)
        panel, _ = joint.replay(cfg, frozen | {"models": {"submission": submission}})
        return {case: models["submission"] for case, models in panel["grouped"].items()}
    if kind == "vintage-receipt-lease":
        import vintage_fork_receipt_lease_experiment as lease

        cfg = lease.files.load(lease.PROTOCOL)
        program = lease.parse_model({"text": json.dumps(submission)}, cfg["traffic"])
        if program is None:
            raise ValueError("Expected an ordinary lease strategy for every traffic profile")
        fitted = lease.freeze(cfg)
        result, _ = lease.replay(cfg, fitted | {"repaired": program})
        return {case: methods["deepseek_repaired"] for case, methods in result["deployment"].items()}
    if kind == "vintage-receipt-epochs":
        import vintage_fork_receipt_epochs_experiment as epochs

        program = epochs.policy_json(epochs.sim.parse(submission))
        cfg = epochs.files.load(epochs.PROTOCOL)
        registered = epochs.verified_fit()
        result, _ = epochs.replay(cfg, registered | {"programs": {"submission": program}})
        return {case: methods["submission"] for case, methods in result["deployment"].items()}
    if kind == "vintage-fork-quote":
        return score_vintage_fork_quote(submission)
    if kind == "vintage-fork":
        return score_vintage_fork(submission)
    if kind == "vintage-intervention":
        return score_intervention(submission)
    if kind == "vintage-lifecycle":
        policy = lifecycle.SqlPolicy(submission)
        try:
            fitted = lifecycle.writers.files.load(lifecycle.FROZEN)
            result = lifecycle.replay({"submission": policy}, {**fitted, "selected_model": "submission"})
            return dict(error=policy.error, totals=result["totals"], forks=result["causal_forks"],
                        evaluations=len(result["paths"]))
        finally:
            policy.close()
    if kind == "vintage-budget":
        preference = budget.SqlPreference(submission)
        try:
            fit = budget.writers.files.load(budget.FITTED)
            tested = budget.evaluate({"submission": preference}, {**fit, "promoted_model": "submission"})
            return dict(error=preference.error, totals=tested["totals"],
                        counterfactuals_checked=tested["direct_executions"])
        finally:
            preference.close()
    if kind == "vintage-notice":
        policy = notices.SqlAdapter(submission)
        try:
            issue_counts = Counter()
            for fixture in notices.formal_notices():
                _, outcomes = notices.decision(policy, fixture)
                issue_counts.update(outcomes)
            manifest = notices.writers.files.load(notices.MANIFEST)
            editions = [notices.business(data) for data in manifest["editions"]]
            panels = {a.release + "/" + b.release: notices.evaluate(a, b, {"submitted": policy}, 0)
                      for a, b in zip(editions, editions[1:])}
            return dict(error=policy.error, contracts=issue_counts, archive=panels)
        finally:
            policy.close()
    if kind == "vintage-probe":
        return vintage_uk.score_submission(submission)
    if kind == "origin-codec":
        choice = (submission.get("stamp"), submission.get("bit"))
        if set(submission) != {"stamp", "bit"} or choice not in codec.CODES:
            return dict(
                error="Unknown writer",
                controlled=acquisition.data.files.load(codec.OUT)["invalid_fallback"],
            )
        groups = codec.destination.held()
        orders = codec.first_rows(groups)
        return dict(
            error=None,
            controlled={
                k: codec.panel_counts(rows, choice) for k, rows in orders.items()
            },
            withheld={
                k: unseen_calls.panel(rows, choice, "withheld")
                for k, rows in orders.items()
            },
            repeated={
                ini: {
                    k: codec.live_stream(rows, choice, ini == "legacy")
                    for k, rows in groups.items()
                }
                for ini in ("cold", "legacy")
            },
        )
    if kind == "origin-relations":
        try:
            edges = origin_relations.decode(submission, origin_relations.NAMES[0])
            proposed = {
                "write": "physical",
                "read": origin_synthesis.synthesize(edges)["sql"],
            }
            error = None
        except ValueError as exc:
            edges = None
            error = str(exc)
            proposed = {"write": "physical", "read": "2"}
        return dict(
            edges=edges,
            compile_error=error,
            program=proposed,
            replay=origin_memory.score_submission(
                proposed, acquisition.all_receivers()
            ),
        )
    if kind == "origin-acquire":
        groups = acquisition.all_receivers()
        return {
            str(w): acquisition.score_submission(submission, groups, w)
            for w in acquisition.PENALTIES
        }
    if kind == "origin-memory":
        return origin_memory.score_submission(submission, acquisition.all_receivers())
    if kind == "tick-sequence":
        return sequence.score(submission)
    if kind == "tick-continuous":
        return continuous.score(submission)
    if kind == "tick-repair":
        return dict(
            held=ticks.score(
                submission, ticks.sources(tick_repair.PROTOCOL, tick_repair.SOURCES)
            ),
            compatible_stream=tick_repair.synthetic(submission),
        )
    if kind == "tick-transfer":
        scored = ticks.score(submission)
        scored["source_sensitivity"] = ticks.sensitivity(scored)
        return scored
    if kind == "rule-timing":
        return timing.score_submission(
            submission, timing.feed.files.load(timing.cutover.OUT)["history"]
        )
    if kind == "lots":
        return lots.evaluate({"submission": (submission, "editable")})
    if kind == "indexed":
        cohorts, coverage = indexed.prospective()
        rows = indexed.observations(cohorts)
        old_db, parent, _ = indexed.program(indexed.OLD, "shared")
        db, action, error = indexed.program(submission, "editable")
        try:
            return dict(
                error=error,
                by_group=indexed.score(rows, action, parent),
                coverage=coverage,
            )
        finally:
            db.close()
            old_db.close()
    if kind == "band":
        return band_score(submission, band.load_books())
    if kind.startswith("threshold-"):
        mode = "direct" if kind == "threshold-read" else "simulate"
        db, _ = threshold.db_open()
        try:
            return threshold.evaluate(db, submission, mode, 0)
        finally:
            db.close()
    if kind == "intervention":
        pair = cf.parse(submission)
        results, examples = cf.evaluate_pairs([pair])
        return dict(
            pair=pair,
            universally_complete=cf.universal(pair),
            counterexample=cf.witness(pair),
            by_source=results[pair],
            first_observed_errors=examples[pair],
        )
    task = submission.get("query")
    if (
        not isinstance(task, str)
        or task not in bench.TASKS
        or set(submission) != {"query", "buy"}
    ):
        raise ValueError("A gate submission needs a known query and one buy expression")
    db = agent.db_open()
    try:
        result = agent.evaluate(db, task, {"buy": submission["buy"]})
    finally:
        db.close()
    return dict(query=task, **result)


FORK_PARAMETERS = {
    "already_paid": "Cumulative cost shared by both programs",
    "quote": "Quoted price of the entire snapshot",
    "next_fee": "Fee of the regional strategy's pending reply",
    "queued_tool": "Integer identifying the pending non-snapshot tool",
    "arrived_requests": "Number of requests seen, including the active one",
    "raw_keys": "Keys currently held from this archive version",
    "request_width": "Number of keys named by the active request",
    "unread_in_request": "Active request keys currently missing from the cache",
    "common_calls": "Paid calls already made by both strategies",
}
FORK_TOOLS = {"region": 0, "point": 1, "full_answer": 2, "index": 3}


def score_vintage_fork(submission):
    import vintage_staggered_prefix as prefix

    if set(submission) != {"action"}:
        return {"error": "Expected one action expression"}
    db = sqlite3.connect(":memory:")
    try:
        try:
            expr = "".join(scalar(submission["action"], {":" + f for f in FORK_PARAMETERS}))
            command = f"SELECT ({expr})"
            db.execute("EXPLAIN " + command, dict.fromkeys(FORK_PARAMETERS, 0))
        except (TypeError, ValueError, sqlite3.Error) as e:
            return {"error": str(e)}
        summary = {}
        cases = prefix.files.load(prefix.OUT)["case_details"]
        for group, rows in cases.items():
            totals = Counter(cases=len(rows))
            for row in rows.values():
                fork = row["fork"]
                if fork is None:
                    totals["identical"] += 1
                    continue
                parameters = {**fork, "queued_tool": FORK_TOOLS[fork["queued_tool"]]}
                try:
                    action = db.execute(command, parameters).fetchone()[0]
                except sqlite3.Error:
                    action = None
                rejected = type(action) is not int or action not in (0, 1)
                changed = not rejected and action == 1
                observed = row["lifetime_diff"] if changed else 0
                totals.update(forks=1, edits=int(changed), invalid=int(rejected), excess_cost=observed,
                              avoidable_cost=observed - min(0, row["lifetime_diff"]), harm=int(observed > 0))
            summary[group] = dict(totals)
        return {"totals": summary}
    finally:
        db.close()


def score_vintage_fork_quote(submission):
    import vintage_fork_quote_value as quote_value

    fields = quote_value.public_fields()
    if set(submission) != {"need_quote", "action"}:
        return {"error": "Expected need_quote and action expressions"}
    db = sqlite3.connect(":memory:")
    try:
        def compile_query(label, names):
            expression = "".join(scalar(submission[label], {":" + f for f in names}))
            command = f"SELECT ({expression})"
            db.execute("EXPLAIN " + command, dict.fromkeys(names, 0))
            return command

        try:
            gate = compile_query("need_quote", fields)
            action = compile_query("action", (*fields, "quote16"))
        except (ValueError, sqlite3.Error) as error:
            return {"error": str(error)}

        def choose(public, buy):
            try:
                need = db.execute(gate, public).fetchone()[0]
                if type(need) is not int or need not in (0, 1):
                    return None
                return db.execute(action, dict(public, quote16=buy() if need else -1)).fetchone()[0]
            except sqlite3.Error:
                return None

        return quote_value.grade_submission(choose)
    finally:
        db.close()


def score_intervention(submission):
    policy = lifecycle.SqlPolicy(submission)
    try:
        if policy.error:
            return {"error": policy.error}
        parent = dict(lifecycle.candidates())[intervention.files.load(lifecycle.FROZEN)["fitted"]]
        spec = intervention.files.load(intervention.PROTOCOL)["receiver"]
        totals = defaultdict(Counter)
        for key, world in intervention.receiver_cases(spec):
            for name, anchors in spec["deploy"].items():
                for regime in spec["interfaces"]:
                    candidate = intervention.deploy(world, policy, parent, regime, anchors)
                    incumbent = intervention.deploy(world, lambda _: -1, parent, regime, anchors)
                    fee = sum(step["cost"] for step in candidate)
                    base = sum(step["cost"] for step in incumbent)
                    for group in ("all", key.split("/", 1)[0]):
                        totals[f"{group}/{name}/{regime}"].update(
                            cases=1, submitted=fee, incumbent=base,
                            changes=sum(step["changed"] for step in candidate),
                            rejected=sum(step["rejected"] for step in candidate),
                            wins=int(fee < base), losses=int(fee > base),
                        )
        return {"error": None, "totals": dict(totals)}
    finally:
        policy.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "kind",
        choices=(
            "gate",
            "intervention",
            "threshold-read",
            "threshold-probe",
            "band",
            "indexed",
            "lots",
            "rule-timing",
            "tick-transfer",
            "tick-repair",
            "tick-continuous",
            "tick-sequence",
            "origin-acquire",
            "origin-memory",
            "origin-relations",
            "origin-codec",
            "vintage-probe",
            "vintage-notice",
            "vintage-budget",
            "vintage-lifecycle",
            "vintage-intervention",
            "vintage-fork",
            "vintage-fork-quote",
            "vintage-receipt-epochs",
            "vintage-receipt-lease",
            "vintage-joint-receipt-commit",
            "financial-async-commit",
            "financial-threshold-guard",
            "financial-choice-rpc",
            "financial-choice-demand",
            "financial-choice-market",
            "financial-choice-delegate",
            "financial-choice-schedule",
            "financial-choice-budget",
            "financial-choice-branch",
            "financial-choice-retry",
            "financial-choice-reference",
            "financial-choice-overlap",
            "financial-choice-augmentation",
            "vintage-active-action-evidence",
            "vintage-receipt-feedback",
            "vintage-receipt-audit-value",
            "vintage-endogenous-feedback",
            "vintage-feedback-queue",
            "vintage-queue-contrast",
            "vintage-queue-transport",
            "vintage-queue-decision-gate",
            "vintage-queue-empirical-receipt",
            "vintage-queue-receipt-policy",
            "vintage-queue-receipt-revalidation",
            "vintage-queue-contract-learning",
            "vintage-queue-tariff-synthesis",
            "vintage-queue-tariff-falsification",
            "vintage-queue-drift-probe",
            "vintage-queue-route-evidence",
            "vintage-queue-anchor-evidence",
            "vintage-queue-byproduct-evidence",
            "vintage-queue-interactive",
            "vintage-queue-calibrated-claims",
            "vintage-queue-invoice-feedback",
            "vintage-queue-execution-learning",
            "vintage-queue-trace-feedback",
            "vintage-queue-trace-reopen",
            "vintage-queue-decision-revalidation",
            "finch-release-revalidation",
            "finch-effect-discovery",
            "finch-negative-capability",
            "finch-capability-discovery",
            "finch-financial-loss",
            "finch-drift-renewal",
            "vintage-queue-codec-learning",
            "vintage-queue-receipt-reconstruction",
            "vintage-queue-certificate-curve",
            "vintage-queue-joint-evidence",
            "vintage-queue-paired-stop",
            "vintage-queue-tariff-microflow",
            "vintage-queue-tariff-set-decision",
        ),
    )
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--spec", action="store_true")
    g.add_argument("--example", action="store_true")
    g.add_argument("--score", type=Path)
    a = p.parse_args()
    if a.spec:
        out = specification(a.kind)
    elif a.example and a.kind == "finch-financial-loss":
        out = dict(archive="edgar", layout="mixed", schedule="interleaved",
                   price="cheap_action_quote", policy="economic/4")
    elif a.example and a.kind == "finch-drift-renewal":
        out = {"policy": "piggyback", "cap": 2, "workload": "ordinary_blind",
               "schedule": "same_engine_switch", "bundle_price": 4, "addon_price": 0}
    elif a.example and a.kind == "finch-capability-discovery":
        out = {"policy": "optimal", "workload": "staggered", "price": 4, "horizon": 8, "prior": "nominal"}
    elif a.example and a.kind == "finch-negative-capability":
        out = {"policy": "typed", "product": "bundle", "profile": "adapter_change", "price": 1}
    elif a.example and a.kind == "finch-effect-discovery":
        out = {"policy": "batched_audit/13", "settled_price": 1}
    elif a.example and a.kind == "finch-release-revalidation":
        out = {"policy": "trace_recertify", "channel": "cell", "settled_price": 4}
    elif a.example and a.kind == "vintage-queue-decision-revalidation":
        out = {"policy": "decision", "read_budget": 16, "contract": "posted"}
    elif a.example and a.kind == "vintage-queue-trace-reopen":
        out = {"policy": "gradient_width", "read_budget": 16}
    elif a.example and a.kind == "vintage-queue-trace-feedback":
        out = {"policy": "all_trace", "resolution": "8"}
    elif a.example and a.kind == "vintage-queue-execution-learning":
        out = {"policy": "transfer", "resolution": "8"}
    elif a.example and a.kind == "vintage-queue-invoice-feedback":
        out = {"policy": "decision", "resolution": "8"}
    elif a.example and a.kind == "vintage-queue-calibrated-claims":
        out = {"policy": "gross"}
    elif a.example and a.kind == "vintage-queue-interactive":
        out = {"policy": "adaptive"}
    elif a.example and a.kind == "vintage-queue-byproduct-evidence":
        out = {"policy": "pay_if_useful"}
    elif a.example and a.kind == "vintage-queue-anchor-evidence":
        out = {"policy": "parity_future"}
    elif a.example and a.kind == "vintage-queue-route-evidence":
        out = {"policy": "priced"}
    elif a.example and a.kind == "vintage-queue-drift-probe":
        out = {"policy": "guard"}
    elif a.example and a.kind == "vintage-queue-codec-learning":
        out = {"policy": "fieldwise"}
    elif a.example and a.kind == "vintage-queue-receipt-reconstruction":
        out = {"policy": "reconstruct"}
    elif a.example and a.kind == "vintage-queue-certificate-curve":
        out = {"policy": "curve"}
    elif a.example and a.kind == "vintage-queue-joint-evidence":
        out = {"policy": "joint_menu"}
    elif a.example and a.kind == "vintage-queue-paired-stop":
        out = {"policy": "active"}
    elif a.example and a.kind == "vintage-queue-tariff-microflow":
        out = {"policy": "scoped"}
    elif a.example and a.kind == "vintage-queue-tariff-set-decision":
        out = {"policy": "minimax2"}
    elif a.example and a.kind == "vintage-queue-tariff-falsification":
        out = {"schedule": "novelty"}
    elif a.example and a.kind == "vintage-queue-tariff-synthesis":
        out = {"terms": ["joint_delay", "total_excess4", "export_excess2"], "method": "decision"}
    elif a.example and a.kind == "vintage-queue-contract-learning":
        out = {"gate": "E"}
    elif a.example and a.kind == "vintage-queue-receipt-revalidation":
        out = {"gate": "E"}
    elif a.example and a.kind == "vintage-queue-receipt-policy":
        out = {"gate": "D"}
    elif a.example and a.kind == "vintage-queue-empirical-receipt":
        out = {"gate": "D"}
    elif a.example and a.kind == "vintage-queue-decision-gate":
        out = {"gate": "C"}
    elif a.example and a.kind == "vintage-queue-transport":
        out = {"gate": "D"}
    elif a.example and a.kind == "vintage-queue-contrast":
        out = {"gate": "C"}
    elif a.example and a.kind == "vintage-feedback-queue":
        out = {"advance": 5, "allow_probe": False}
    elif a.example and a.kind == "vintage-endogenous-feedback":
        out = {"horizon": 8, "margin": 0}
    elif a.example and a.kind == "vintage-receipt-audit-value":
        out = {"horizon": 16, "retention_pct": 95}
    elif a.example and a.kind == "vintage-receipt-feedback":
        out = {"window": 8, "include_failures": True, "audit": "before_quote", "every": 4}
    elif a.example and a.kind == "vintage-active-action-evidence":
        out = {"target": "likely", "stamp_min": 0}
    elif a.example and a.kind == "financial-choice-augmentation":
        from financial_choice_augmentation_model import example

        out = example()
    elif a.example and a.kind == "financial-choice-overlap":
        from financial_choice_overlap_model import example

        out = example()
    elif a.example and a.kind == "financial-choice-reference":
        from financial_choice_reference_model import example

        out = example()
    elif a.example and a.kind == "financial-choice-retry":
        from financial_choice_retry_model import example

        out = example()
    elif a.example and a.kind == "financial-choice-branch":
        from financial_choice_budget_model import branch_example

        out = branch_example()
    elif a.example and a.kind == "financial-choice-budget":
        from financial_choice_budget_model import example

        out = example()
    elif a.example and a.kind == "financial-choice-schedule":
        from financial_choice_schedule_model import example

        out = example()
    elif a.example and a.kind == "financial-choice-delegate":
        from financial_choice_delegate_model import example

        out = example()
    elif a.example and a.kind == "financial-choice-market":
        from financial_choice_market_model import example

        out = example()
    elif a.example and a.kind == "financial-choice-demand":
        from financial_choice_demand_model import example

        out = example()
    elif a.example and a.kind == "financial-choice-rpc":
        from financial_choice_rpc_model import example

        out = example()
    elif a.example and a.kind == "financial-threshold-guard":
        from financial_threshold_guard_model import challenge_example

        out = challenge_example()
    elif a.example and a.kind == "financial-async-commit":
        from financial_async_commit_model import challenge_example

        out = challenge_example()
    elif a.example and a.kind == "vintage-joint-receipt-commit":
        out = {"validate": "full_vector", "repair": "changed", "retry": "same_id", "attempts": 3}
    elif a.example and a.kind == "vintage-receipt-lease":
        out = {"dense": "history", "sparse": "conditional", "shifted": "history", "burst": "buy_first"}
    elif a.example and a.kind == "vintage-receipt-epochs":
        import vintage_fork_receipt_epochs_experiment as epochs

        out = epochs.policy_json(epochs.baselines()["factored_reset"])
    elif a.example:
        out = {
            "vintage-probe": {"action": "200"},
            "vintage-notice": {"suspect": ":shared"},
            "vintage-budget": {"buy": "0"},
            "vintage-lifecycle": {"action": "CASE WHEN :price>0 THEN 3 ELSE 0 END"},
            "vintage-intervention": {"action": "CASE WHEN :price=160 AND :retained*4<:available THEN 0 ELSE -1 END"},
            "vintage-fork": {"action": "CASE WHEN :unread_in_request<=2 THEN 1 ELSE 0 END"},
            "vintage-fork-quote": {
                "need_quote": "CASE WHEN :raw_keys<=55 THEN 1 ELSE 0 END",
                "action": "CASE WHEN :raw_keys>55 OR :quote16=1 THEN 1 ELSE 0 END",
            },
            "origin-codec": {"stamp": "root", "bit": "equal"},
            "origin-relations": {
                "edges": [["root", "physical"], ["physical", "first"]]
            },
            "origin-acquire": acquisition.CERTIFY,
            "origin-memory": origin_memory.LEGACY,
            "gate": {
                "query": "spread",
                "buy": ":k=1 AND :kind IN (2,3,4) AND :price=:p1 AND :qty=:q1",
            },
            "intervention": {"gap_cents": 2, "shares": 50},
            "threshold-read": {"choice": "1"},
            "threshold-probe": {"choice": "1-:flag"},
            "indexed": indexed.REFERENCE,
            "lots": indexed.REFERENCE,
            "rule-timing": {"lookup": ":streak>0 AND :streak%15=0"},
            "tick-transfer": {"lookup": ticks.SIGNALS},
            "tick-repair": {"lookup": tick_repair.REFERENCES["minimum_repurchase_age"]},
            "tick-continuous": {"lookup": continuous.COOLDOWN},
            "tick-sequence": {"lookup": continuous.COOLDOWN},
            "band": {
                "first": "CASE WHEN :hi<:known+:missing THEN 0 WHEN :missing=2 THEN 1 WHEN :flag THEN :hi+1-:known ELSE MAX(1,:lo-:known) END",
                "second": "CASE WHEN :missing<2 OR :hi<:known+:missing THEN 0 WHEN :flag THEN :hi-:known ELSE MAX(1,:lo-:known-1) END",
            },
        }[a.kind]
    else:
        out = score(a.kind, json.loads(a.score.read_text()))
    print(json.dumps(out, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
