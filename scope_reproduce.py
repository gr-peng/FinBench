"""Replay completed scope and streaming runs from the local DeepSeek response bank."""

import argparse
import json
from collections import defaultdict

import scope_frontier
import scope_audit
import scope_report
import scope_stream
import plot_scope
import masking_bench
import scope_usage
import sql_probe_coverage
import native_sec_clocks
import native_sec_suite
import native_route_experiment
import native_route_factorial
import native_ranking
import plot_native_route
import edgartools_replay
import edgartools_history
import edgartools_release_panel
import edgartools_receipt_transfer
import edgartools_probes
import edgartools_cashflow
import edgartools_model_repair
import edgartools_cashflow_render
import edgartools_alias_audit
import edgartools_surface_refinement
import edgartools_next_replay
import edgartools_noisy_replay
import edgartools_noisy_followup
import edgartools_temporal_replay
import tradingagents_replay
import tradingagents_evolution
import tradingagents_cache_state
import tradingagents_vendor_lineage
import tradingagents_statement_lineage
import tradingagents_filing_revisions
import filing_verification_scheduler
import filing_notice_replay
import filing_stale_model
import filing_basis_tape
import filing_basis_harness
import evolving_receipt_guard
import yfinance_semantics
import yfinance_receipt_evolution
import scope_transfer_tape
import scope_transfer_experiment
import gdp_vintage
import gdp_scope_experiment
import scope_witness_experiment
import scope_evidence_discovery
import scope_deploy_evidence
import native_breadcrumbs
import native_receipt_paths
import native_path_transfer
import native_observer_synthesis
import native_observer_induction
import native_observer_rebinding
import sec_range_evidence
import sec_range_agent
import sec_range_revalidation
import sec_range_online_bound
import sec_range_multi
import sec_range_codec
import sec_range_codec_probe
import sec_claim_dependencies
import sec_dependency_discovery
import sec_dependency_deploy
import sec_expression_repair
import sec_expression_deployment
import sec_expression_extension
import sec_native_growth
import sec_growth_delivery
import sec_growth_maintenance
import sec_growth_certificate
import sec_growth_scope_cache
import sec_growth_operand_cache
import sec_growth_invariance
import sec_growth_invariant_agent
import sec_cagr_receipt
import sec_cagr_semantic_cache
import sec_cagr_generalization
import quantstats_replay
import quantstats_harness_agent
import quantstats_session_replay
import talib_state_replay
import talib_state_agent
import talib_binding_revalidation
import talib_probe_fixture
import talib_probe_budget
import quantstats_probe_transfer
import fragment_audit_bench
import conditional_invalidation
import paired_observer_search
import source_stage_discovery
import quantstats_semantic_synthesis
import financial_bridge_contract
import standalone_witness_discovery
import sec_exhibit_evolution
import historical_relation_audit
import sec_document_evidence
import fcf_definition_evolution
import fcf_patch_transfer
import fcf_base_evolution
import fcf_observer_adaptation
import fcf_observer_discovery
import filing_vintage_lineage
import notice_scope_evolution
import notice_scope_memory
import notice_scope_validation
import notice_history_readback
import notice_compiler_repair
import history_visibility
import history_state_anchors
import replay_observation_benchmark
import replay_receipt_design
import replay_blind_receipt
import replay_receipt_order
from native_route_bench import OUT as NATIVE_ROUTE_OUT
from campus_api import FLASH
from sql_experiment import score_sql
from scope_bench import OUT, manifest
from scope_experiment import FlashBank, FLASH_MODES, run


def main():
    (OUT / "manifest.json").write_text(json.dumps(manifest(), sort_keys=True, indent=2) + "\n")
    bank = FlashBank(None)
    results = defaultdict(list)
    for path in sorted(OUT.glob("*-b[0-9].jsonl")):
        split, size, method, budget = path.stem.split("-")
        with path.open() as stream:
            limit = json.loads(stream.readline()).get("reasoning_limit") or 1400
        results[(split, int(size), int(budget[1:]), limit)].append(method)
    if not results:
        raise FileNotFoundError("Missing captured scope experiments")
    for (split, size, budget, limit), methods in results.items():
        args = argparse.Namespace(split=split, per_source=size, methods=methods, workers=1)
        active = bank if limit == 1400 else FlashBank(None, limit)
        run(args, budget, active if any(m in FLASH_MODES for m in methods) else None)
    scopes = sorted(OUT.glob("stream-*-budget*-seeds*.jsonl"))
    for path in scopes:
        _, method, budget, seeds = path.stem.split("-")
        regimes = tuple(
            dict.fromkeys(json.loads(line)["regime"] for line in path.read_text().splitlines())
        )
        scope_stream.run([method], [int(budget[6:])], int(seeds[5:]), live=False, regimes=regimes)
    scope_report.run()
    scope_audit.audit()
    scope_frontier.run()
    masking_bench.run()
    if (OUT / "masking_flash_summary.json").exists():
        masking_bench.run(bank)
    if (OUT / "masking_flash_strict_summary.json").exists():
        masking_bench.run(bank, strict=True)
    plot_scope.plot()
    scope_usage.summarize()
    if (OUT / "sql_edits.json").exists():
        score_sql(FLASH)
    if (OUT / "sql_execution_checked_v2.json").exists():
        sql_probe_coverage.run()
    if (native_sec_clocks.FOLDER / "sources.json").exists():
        native_sec_clocks.run()
        native_sec_suite.run()
    if any(NATIVE_ROUTE_OUT.glob("run.*.jsonl")):
        native_route_experiment.replay_all()
    if (NATIVE_ROUTE_OUT / "render_factorial_summary.json").exists():
        native_route_factorial.run()
        plot_native_route.run()
    if (NATIVE_ROUTE_OUT / "render_context_summary.json").exists():
        native_route_factorial.controls()
    if (NATIVE_ROUTE_OUT / "ranking_results.json").exists():
        native_ranking.run()
    if edgartools_replay.OUT.exists():
        edgartools_replay.run()
    if edgartools_replay.COVERAGE.exists():
        edgartools_replay.coverage()
    if edgartools_history.OUT.exists():
        edgartools_history.run()
    if edgartools_release_panel.OUT.exists():
        edgartools_release_panel.run()
    if edgartools_receipt_transfer.OUT.exists():
        saved = json.loads(edgartools_receipt_transfer.OUT.read_text())
        edgartools_receipt_transfer.run(model=any(t["model"] for t in saved["tracks"]))
    if edgartools_cashflow.OUT.exists():
        edgartools_cashflow.run()
    if edgartools_probes.OUT.exists():
        edgartools_probes.run()
    if edgartools_model_repair.OUT.exists():
        edgartools_model_repair.run()
    if edgartools_model_repair.ORDINARY_OUT.exists():
        edgartools_model_repair.run(inference="ordinary")
    if edgartools_cashflow_render.OUT.exists():
        edgartools_cashflow_render.run()
    if edgartools_alias_audit.OUT.exists():
        edgartools_alias_audit.run()
    if edgartools_surface_refinement.OUT.exists():
        edgartools_surface_refinement.run()
    if edgartools_next_replay.OUT.exists():
        edgartools_next_replay.run()
    if edgartools_noisy_replay.OUT.exists():
        edgartools_noisy_replay.run(model=edgartools_noisy_replay.MODEL_OUT.exists())
    if edgartools_noisy_followup.OUT.exists():
        edgartools_noisy_followup.run()
    if edgartools_temporal_replay.OUT.exists():
        edgartools_temporal_replay.run()
    if tradingagents_replay.OUT.exists():
        tradingagents_replay.run()
    if tradingagents_evolution.OUT.exists():
        tradingagents_evolution.run()
    if tradingagents_cache_state.OUT.exists():
        tradingagents_cache_state.run()
    if tradingagents_vendor_lineage.OUT.exists():
        tradingagents_vendor_lineage.run()
    if tradingagents_statement_lineage.OUT.exists():
        tradingagents_statement_lineage.run()
    if tradingagents_filing_revisions.OUT.exists():
        tradingagents_filing_revisions.run()
    if filing_verification_scheduler.OUT.exists():
        filing_verification_scheduler.run()
    if filing_notice_replay.OUT.exists():
        filing_notice_replay.run()
    if filing_stale_model.OUT.exists():
        filing_stale_model.run()
    if filing_basis_tape.OUT.exists():
        filing_basis_tape.run()
    if filing_basis_harness.OUT.exists():
        captured_basis = json.loads(filing_basis_harness.OUT.read_text())
        filing_basis_harness.run(model="model" in captured_basis)
    if evolving_receipt_guard.OUT.exists():
        captured_guard = json.loads(evolving_receipt_guard.OUT.read_text())
        evolving_receipt_guard.run(model="model" in captured_guard)
    if yfinance_semantics.OUT.exists():
        yfinance_semantics.run()
    if yfinance_receipt_evolution.OUT.exists():
        captured_receipts = json.loads(yfinance_receipt_evolution.OUT.read_text())
        yfinance_receipt_evolution.run(
            model=any(t["policy"] in yfinance_receipt_evolution.MODEL for t in captured_receipts["tracks"])
        )
    if scope_transfer_tape.OUT.exists():
        scope_transfer_tape.run()
    if scope_transfer_experiment.OUT.exists():
        captured_transfer = json.loads(scope_transfer_experiment.OUT.read_text())
        scope_transfer_experiment.run(model=any("model" in view for view in captured_transfer.values()))

    if gdp_vintage.OUT.exists():
        gdp_vintage.run()
    if gdp_scope_experiment.OUT.exists():
        captured_gdp = json.loads(gdp_scope_experiment.OUT.read_text())
        gdp_scope_experiment.run(model=any("model" in view for view in captured_gdp.values()))
    if scope_witness_experiment.OUT.exists():
        scope_witness_experiment.run()
    if scope_evidence_discovery.OUT.exists():
        captured_discovery = json.loads(scope_evidence_discovery.OUT.read_text())
        scope_evidence_discovery.run(model=any(track["billing_ids"] for track in captured_discovery))
    if scope_deploy_evidence.OUT.exists():
        scope_deploy_evidence.run()
    if native_breadcrumbs.OUT.exists():
        native_breadcrumbs.run()
    if native_receipt_paths.OUT.exists():
        captured_paths = json.loads(native_receipt_paths.OUT.read_text())
        native_receipt_paths.run(model=bool(captured_paths["model"]))
    if native_path_transfer.OUT.exists():
        native_path_transfer.run()
    if native_observer_synthesis.OUT.exists():
        captured_observers = json.loads(native_observer_synthesis.OUT.read_text())
        native_observer_synthesis.run(model=any(track["billing_id"] for track in captured_observers))
    if native_observer_induction.OUT.exists():
        native_observer_induction.run()
    if native_observer_rebinding.OUT.exists():
        native_observer_rebinding.run()
    if sec_range_evidence.OUT.exists():
        sec_range_evidence.run()
    if sec_range_agent.OUT.exists():
        captured_range_actions = json.loads(sec_range_agent.OUT.read_text())
        sec_range_agent.run(model=any(t["billing_id"] for t in captured_range_actions["tracks"]))
    if sec_range_revalidation.OUT.exists():
        sec_range_revalidation.run()
    if sec_range_online_bound.OUT.exists():
        sec_range_online_bound.run()
    if sec_range_multi.OUT.exists():
        sec_range_multi.run()
    if sec_range_codec.OUT.exists():
        recorded_codec = json.loads(sec_range_codec.OUT.read_text())
        sec_range_codec.run(model=any("model_paired" in fold["methods"] for fold in recorded_codec["folds"]))
    if sec_range_codec_probe.OUT.exists():
        sec_range_codec_probe.run()
    if sec_claim_dependencies.OUT.exists():
        sec_claim_dependencies.run()
    if sec_dependency_discovery.OUT.exists():
        captured_dependencies = json.loads(sec_dependency_discovery.OUT.read_text())
        sec_dependency_discovery.run(model=captured_dependencies["model"])
    if sec_dependency_deploy.OUT.exists():
        sec_dependency_deploy.run()
    if sec_expression_repair.OUT.exists():
        recorded_expressions = json.loads(sec_expression_repair.OUT.read_text())
        sec_expression_repair.run(model=recorded_expressions["model"])
    if sec_expression_deployment.OUT.exists():
        sec_expression_deployment.run()
    if sec_expression_extension.OUT.exists():
        sec_expression_extension.run()
    if sec_native_growth.OUT.exists():
        sec_native_growth.run()
    if sec_growth_delivery.OUT.exists():
        sec_growth_delivery.run()
    if sec_growth_maintenance.OUT.exists():
        old_growth = json.loads(sec_growth_maintenance.OUT.read_text())
        sec_growth_maintenance.run(model=old_growth["model"])
    if sec_growth_certificate.OUT.exists():
        sec_growth_certificate.run()
    if sec_growth_scope_cache.OUT.exists():
        sec_growth_scope_cache.run()
    if sec_growth_operand_cache.OUT.exists():
        sec_growth_operand_cache.run()
    if sec_growth_invariance.OUT.exists():
        sec_growth_invariance.run()
    if sec_growth_invariant_agent.OUT.exists():
        invariant_experiment = json.loads(sec_growth_invariant_agent.OUT.read_text())
        sec_growth_invariant_agent.run(model=invariant_experiment["model"])
    if sec_cagr_receipt.OUT.exists():
        sec_cagr_receipt.run()
    if sec_cagr_semantic_cache.OUT.exists():
        sec_cagr_semantic_cache.run()
    if sec_cagr_generalization.OUT.exists():
        sec_cagr_generalization.run()
    if quantstats_replay.OUT.exists():
        quantstats_replay.run()
    if quantstats_harness_agent.OUT.exists():
        quantstats_harness_agent.run()
    if quantstats_session_replay.OUT.exists():
        quantstats_session_replay.run()
    if talib_state_replay.OUT.exists():
        talib_state_replay.run()
    if talib_state_agent.OUT.exists():
        talib_state_agent.run()
    if talib_binding_revalidation.OUT.exists():
        talib_binding_revalidation.run()
    if talib_probe_fixture.OUT.exists():
        talib_probe_fixture.run()
    if talib_probe_budget.OUT.exists():
        talib_probe_budget.run(with_model=talib_probe_budget.ARCHIVE.exists())
    if quantstats_probe_transfer.OUT.exists():
        quantstats_probe_transfer.run()
    if fragment_audit_bench.OUT.exists():
        fragment_audit_bench.run(with_model=fragment_audit_bench.ARCHIVE.exists())
    if conditional_invalidation.OUT.exists():
        conditional_invalidation.run(with_model=conditional_invalidation.ARCHIVE.exists())
    if paired_observer_search.OUT.exists():
        paired_observer_search.run(with_model=paired_observer_search.ARCHIVE.exists())
    if source_stage_discovery.OUT.exists():
        source_stage_discovery.run(with_model=source_stage_discovery.ARCHIVE.exists())
    if quantstats_semantic_synthesis.OUT.exists():
        quantstats_semantic_synthesis.run(with_model=quantstats_semantic_synthesis.ARCHIVE.exists())
    if financial_bridge_contract.OUT.exists():
        financial_bridge_contract.run(with_model=financial_bridge_contract.ARCHIVE.exists())
    if standalone_witness_discovery.OUT.exists():
        standalone_witness_discovery.run(
            with_model=standalone_witness_discovery.ARCHIVE.exists()
        )
    if sec_exhibit_evolution.OUT.exists():
        sec_exhibit_evolution.run(with_model=sec_exhibit_evolution.RESPONSES.exists())
    if historical_relation_audit.OUT.exists():
        historical_relation_audit.run(
            with_model=historical_relation_audit.RESPONSES.exists()
        )
    if sec_document_evidence.OUT.exists():
        sec_document_evidence.run(with_model=sec_document_evidence.RESPONSES.exists())
    if fcf_definition_evolution.OUT.exists():
        fcf_definition_evolution.run(with_model=fcf_definition_evolution.RESPONSES.exists())
    if fcf_patch_transfer.OUT.exists():
        fcf_patch_transfer.run(with_model=fcf_patch_transfer.RESPONSES.exists())
    if fcf_base_evolution.OUT.exists():
        fcf_base_evolution.run(with_model=fcf_base_evolution.RESPONSES.exists())
    if fcf_observer_discovery.OUT.exists():
        fcf_observer_discovery.run(with_model=fcf_observer_discovery.RESPONSES.exists())
    if fcf_observer_adaptation.OUT.exists():
        fcf_observer_adaptation.run(with_model=fcf_observer_adaptation.RESPONSES.exists())
    if filing_vintage_lineage.OUT.exists():
        filing_vintage_lineage.run(with_model=filing_vintage_lineage.RESPONSES.exists())
    if notice_scope_evolution.OUT.exists():
        model = notice_scope_evolution.PATCH.exists() and notice_scope_evolution.RESPONSES.exists()
        if model:
            notice_scope_evolution.run(with_model=True, fit=True)
        notice_scope_evolution.run(with_model=model)
    if notice_scope_memory.OUT.exists():
        notice_scope_memory.run(compile_edits=notice_scope_memory.ARCHIVE.exists())
    if notice_scope_validation.OUT.exists():
        notice_scope_validation.freeze()
        notice_scope_validation.run()
    if notice_history_readback.OUT.exists():
        notice_history_readback.run()
    if notice_compiler_repair.OUT.exists():
        notice_compiler_repair.fit()
        notice_compiler_repair.fit_guard()
        notice_compiler_repair.fit_search()
        notice_compiler_repair.run()
    if history_visibility.OUT.exists():
        history_visibility.run()
    if history_state_anchors.OUT.exists():
        history_state_anchors.run()
    if replay_observation_benchmark.DIGESTS.exists():
        replay_observation_benchmark.run()
    if replay_receipt_design.DIGESTS.exists():
        replay_receipt_design.run()
    if replay_blind_receipt.DIGESTS.exists():
        replay_blind_receipt.run()
    if replay_receipt_order.DIGESTS.exists():
        replay_receipt_order.run()


if __name__ == "__main__":
    main()
