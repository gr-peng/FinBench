"""Ask Flash to nominate a paid evidence bundle behind the three-account guard."""

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from campus_api import FLASH, Campus, cost
from financial_choice_access_model import cases, prompt
from financial_choice_access_native import TRACES as DIRECT
from financial_choice_access_native import variants
from financial_choice_aggregate_migration_native import audit_advance, retain
from financial_choice_menu_recompile_native import OUT as RECOMPILED
from financial_choice_retry import RETRY_MENU_ADVANCE, RETRY_MENU_RECOVER, RETRY_TERMINAL_PLAN
from financial_choice_retry_experiment import dialect_replay
from financial_choice_rpc_experiment import ROOT
from financial_choice_supplier import DIALECTS
from sqlite_financial_contract_transfer import billing

OUT = ROOT / "financial_choice_aggregate_model.json"
INPUT = ROOT / "financial_choice_aggregate_model_input.json"
REPLIES = ROOT / "financial_choice_aggregate_model_replies"


def inputs():
    for source, first in cases():
        match = next(c for c in variants(source) if c.name.endswith("--expanded-discounted"))
        yield match, first


def prompts():
    report = {}
    for episode, first in inputs():
        visible = json.loads(prompt(episode, first).split("Data follows. ", 1)[1])
        visible.pop("new_licences_you_may_request_and_use_at_these_read_fees")
        visible["active_licences_and_prices"] = episode.phases[-1].coverage
        visible["evidence_premium_cap"] = episode.premium
        report[episode.name] = (
            "Return just one JSON string naming an aggregate product from aggregate_purchases_at_retry, or null. "
            "Choose the first evidence bundle to purchase before the incumbent procurement, if it is useful. "
            "The signed verification agent must choose a permitted cheapest action under all observations still "
            "possible. An aggregate reports the same current binary fields as individually licensed reads, and some "
            "fields cannot be read individually. The old evidence path and all three budgets must be preserved. "
            "The harness will independently reject an unaffordable product. Prices, sizes, and role coverage are "
            "available, but the current hidden bits are not. Do not output a rationale. Inputs: "
            + json.dumps(visible, separators=(",", ":"))
        )
    return report


def answer(text, products):
    try:
        value = json.loads(text)
    except (ValueError, TypeError):
        return None, False
    return value if isinstance(value, str) and value in products else None, (
        value is None or (isinstance(value, str) and value in products)
    )


def run():
    panel, choices, metadata = {}, {}, {}
    for episode, _ in inputs():
        raw = billing.load(REPLIES / f"{episode.name}.json")
        products = {name: price for name, _, _, price in episode.phases[-1].catalog}
        suggestion, valid = answer(raw["text"], products)
        if not products:
            raise ValueError("A bundle nomination needs a real catalogue")
        chosen = {"default": None, "cheap": min(products, key=lambda p: (products[p], p)), "flash": suggestion}
        metadata[episode.name] = {"valid": valid, "hint": suggestion, "usage": raw["usage"],
                                  "billing_id": raw["billing_id"], "model": raw["model"]}
        choices[episode.name] = chosen
        for arm, hint in chosen.items():
            variant = replace(episode, name=f"{episode.name}--{arm}", aggregate_hint=hint)
            panel[variant.name] = variant
    baseline = {row["episode"]: row["modes"][RETRY_MENU_RECOVER] for row in billing.load(RECOMPILED)["traces"]}
    with TemporaryDirectory(prefix="flash-bundle-replay-") as scratch, ThreadPoolExecutor(max_workers=2) as workers:
        tasks = [workers.submit(dialect_replay, Path(scratch) / dialect, dialect,
                                [case for case in panel.values() if case.bundle.dialect == dialect],
                                (RETRY_MENU_ADVANCE,)) for dialect in DIALECTS]
        rows = [row for task in tasks for row in task.result()]
    current = {row["episode"]: row["modes"][RETRY_TERMINAL_PLAN] for row in
               billing.load(DIRECT.with_name("financial_choice_access_native_terminal_traces.json"))}
    summary = defaultdict(Counter)
    for row in rows:
        ep, arm = row["episode"].rsplit("--", 1)
        result = row["modes"][RETRY_MENU_ADVANCE]
        audit_advance(panel[row["episode"]], result)
        if result["chain"][0]["verification_debits"] != baseline[ep]["chain"][0]["verification_debits"]:
            raise ValueError("A bundle preference changed an earlier debit")
        retain(current[ep.removesuffix("--expanded-discounted") + "--current"], result)
        outcome = result["chain"][-1].get("aggregate_advance")
        picked = outcome[0] if outcome else None
        summary[arm].update(cases=1, correct=result["correct"], advance=outcome is not None,
                            fee=result["total_fee"], accepted=(picked is not None and picked == choices[ep][arm]),
                            previous_lost=baseline[ep]["correct"] and not result["correct"])
    estimated = sum(cost(r["usage"]["prompt_tokens"], r["usage"]["completion_tokens"], FLASH)
                    for r in metadata.values())
    return json.loads(json.dumps({"summary": dict(summary), "estimated_rmb": estimated,
                                  "metadata": metadata, "rows": rows}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--live", action="store_true")
    mode.add_argument("--record", action="store_true")
    args = parser.parse_args()
    if args.prepare:
        billing.save(INPUT, prompts())
    elif args.live:
        batch = billing.load(INPUT)
        REPLIES.mkdir(exist_ok=True)
        client = None
        for name, text in batch.items():
            path = REPLIES / f"{name}.json"
            if path.exists():
                continue
            if client is None:
                client = Campus(FLASH)
            billing.save(path, client.complete(text, f"aggregate-nomination-{name}", limit=320))
    else:
        result = run()
        if args.record:
            billing.save(OUT, result)
        elif result != billing.load(OUT):
            raise ValueError("The frozen Flash aggregate replay changed")
        print(json.dumps({key: result[key] for key in ("summary", "estimated_rmb")}))
