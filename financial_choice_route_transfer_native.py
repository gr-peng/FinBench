"""Execute frozen transferred route rankings through both signed supplier interfaces."""

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

from financial_choice_budget_reference_experiment import bundle_for
from financial_choice_bundle_symbolic_native import audit
from financial_choice_proof import UNKNOWN
from financial_choice_retry import RETRY_MENU_BUNDLE_EXACT, RETRY_MENU_BUNDLE_MINIMUM
from financial_choice_retry_experiment import Episode, Phase, dialect_replay
from financial_choice_route_transfer import RULES
from financial_choice_route_transfer_panel import holdout
from financial_choice_rpc_experiment import ROOT
from financial_choice_supplier import DIALECTS
from sqlite_financial_contract_transfer import billing

OUT = ROOT / "financial_choice_route_transfer_native.json"
TRACES = OUT.with_name(f"{OUT.stem}_traces.json")
RANKED = ("tier_structure", "fit_from_traces", "flash_prior", "flash_from_traces")


def panel(*, terminal_evidence=False):
    for i, snapshot in enumerate(holdout()):
        rng = Random(f"signed-{snapshot.name}")
        quote = snapshot.quote
        raw = {r: 2 for r, bit in zip(quote.required, snapshot.state, strict=True) if bit != UNKNOWN}
        live = dict.fromkeys(raw, 1)
        final = tuple(rng.randrange(2) if bit == UNKNOWN else bit for bit in snapshot.state)
        cash, ordinary, premium = snapshot.caps
        phase = Phase("settle", 2 * len(raw) + ordinary, tuple(p.body for p in snapshot.offers),
                      (1,) * len(quote.required), final, coverage=live)
        bundle = bundle_for(quote, tuple(DIALECTS)[i % len(DIALECTS)])
        yield Episode(snapshot.name, bundle, snapshot.family, raw, snapshot.actions, premium, cash - ordinary,
                      (phase,), demand="demand_fixed", defer_aggregate=terminal_evidence)


def run(*, terminal_evidence=False):
    rules = billing.load(RULES)
    cases = {case.name: case for case in panel(terminal_evidence=terminal_evidence)}
    arms = {"reference": (RETRY_MENU_BUNDLE_EXACT, None), "all": (RETRY_MENU_BUNDLE_MINIMUM, None)}
    arms.update({key: (RETRY_MENU_BUNDLE_MINIMUM, {"limit": 2, "weights": rules[key]}) for key in RANKED})
    with TemporaryDirectory(prefix="signed-route-transfer-") as tmp, ThreadPoolExecutor(max_workers=2) as pool:
        def in_dialect(dialect):
            rows = []
            base = [case for case in cases.values() if case.bundle.dialect == dialect]
            for arm, (mode, policy) in arms.items():
                batch = [replace(case, symbolic_rank=policy) for case in base]
                rows.extend(dict(row, arm=arm) for row in dialect_replay(
                    Path(tmp) / f"{dialect}-{arm}", dialect, batch, (mode,), response_timeout=45,
                ))
            return rows

        rows = json.loads(json.dumps([r for result in pool.map(in_dialect, DIALECTS) for r in result]))
    paired = {(row["episode"], row["arm"]): next(iter(row["modes"].values())) for row in rows}
    if set(paired) != {(name, arm) for name in cases for arm in arms} or len(rows) != len(paired):
        raise ValueError("Incomplete signed validation panel")
    totals = defaultdict(lambda: defaultdict(Counter))
    for name, case in cases.items():
        reference = paired[name, "reference"]
        for arm in arms:
            outcome = paired[name, arm]
            if terminal_evidence and any(
                len(step["purchases"]) != len(step.get("aggregate_tail", ())) for step in outcome["chain"]
            ):
                raise ValueError(f"{name} acquired deferred evidence before the signed terminal checkpoint")
            if arm == "reference":
                status = "base"
            else:
                telemetry = audit(case, reference, outcome)
                status = telemetry["status"]
                if status == "certified" and telemetry.get("shortlist") != (2 if arm in RANKED else None):
                    raise ValueError(f"{name} changed the registered candidate checking budget")
            counts = totals[case.group][arm]
            counts[status] += 1
            counts.update(cases=1, correct=outcome["correct"], fees=outcome["total_fee"])
    return {"families": totals}, rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--terminal-evidence", action="store_true")
    args = parser.parse_args()
    report, traces = run(terminal_evidence=args.terminal_evidence)
    output = OUT.with_name(f"{OUT.stem}_terminal.json") if args.terminal_evidence else OUT
    trace_file = output.with_name(f"{output.stem}_traces.json") if args.terminal_evidence else TRACES
    if args.record:
        billing.save(output, report)
        billing.save(trace_file, traces)
    elif report != billing.load(output) or traces != billing.load(trace_file):
        raise ValueError("The frozen signed route transfer replay changed")
    totals = defaultdict(Counter)
    for arms in report["families"].values():
        for arm, metrics in arms.items():
            totals[arm].update(metrics)
    print(json.dumps(totals))
