# FinBench

FinBench evaluates how an agent harness turns paid, signed evidence into executable actions in financial workflows. The benchmark uses matched settlements to measure when evidence changes which actions the agent can take, whether the model uses newly authorized actions, and how the change affects net return.

## Results so far

| Comparison | Result | Artifact |
| --- | ---: | --- |
| Early receipt purchase × delegated execution, pre-certified scope | +420 weighted net ticks across two cohorts | [Pooled estimates](native_route_results/financial_choice_release_factorial_execution_pooled.json) · [Figure](native_route_results/financial_choice_release_factorial_execution_pooled.pdf) |
| Direct delegation under the same early-purchase policy | +510 weighted net ticks; same receipt fees | [Primary cohort](native_route_results/financial_choice_release_factorial_execution_factorial.json) · [Replication](native_route_results/financial_choice_release_factorial_execution_replication.json) |
| First opportunities where a receipt expanded the action menu | Original model 3/41, menu annotation 3/41, concrete recommendation 20/41 | [Action choices](native_route_results/financial_choice_release_factorial_menu_feedback.json) |
| Advisory harness with model control retained | +391 weighted net ticks; 77% of direct delegation's gain | [Closed-loop settlements](native_route_results/financial_choice_release_factorial_menu_closed_loop.json) |
| Coupled procurement valuation with execution held fixed | −233 weighted net ticks versus the original early-purchase policy in the replication's pre-certified scope | [Matched ablation](native_route_results/financial_choice_release_factorial_matched_valuation.json) |

Both cohorts use DeepSeek V4.1 Flash and share the same 12 quote layouts. The pooled uncertainty intervals resample quote layouts. Delegation had zero effect in the full-scope control. The native artifacts verify representative cases through the invoice and allocation interfaces.

## Reproduce

The primary replay uses Python 3.11, NumPy and the other pinned dependencies in [requirements.txt](requirements.txt). All commands below read frozen responses or execute local simulations.

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python -m financial_choice_release_factorial_execution_aggregate
python -m financial_choice_release_factorial_execution_eval --replay
python -m financial_choice_release_factorial_execution_eval --replicate --replay
python -m financial_choice_release_factorial_menu_feedback --replay
python -m financial_choice_release_factorial_menu_closed_loop --replay
```

Use `python -m financial_choice_release_factorial_execution_eval --signed` to reproduce the signed examples from the primary cohort. The replication and six-way valuation ablation have their own manifests, captures and signed outputs.

## Project layout

- [Certified execution](financial_choice_release_factorial_certified_execution.py) implements the action guard. [Four-way benchmark](financial_choice_release_factorial_execution_eval.py) runs matched procurement and execution conditions.
- [Menu feedback](financial_choice_release_factorial_menu_feedback.py) measures model choice at a shared decision state. [Advisory execution](financial_choice_release_factorial_menu_closed_loop.py) follows the full settlement after the recommendation.
- [FINCH timing transfer](native_route_results/finch_financial_loss_verification_timing.json) reports the archived invoice analysis. [Earlier memory results](scope_results/stream_summary.json) summarize the streaming experiments.
- [Experiment index](EXPERIMENTS.md) and [research notes](ORDERED_MEMORY_PROPOSAL.md) document earlier work. Some historical protocols refer to source corpora or intermediate captures outside this snapshot.
