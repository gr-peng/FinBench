"""Run DeepSeek as an online policy over the public receipt-acquisition protocol."""

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from copy import copy
from pathlib import Path
from tempfile import TemporaryDirectory

import requests

from campus_api import FLASH, Campus, cost
from financial_choice_client import Wire
from financial_choice_release_factorial_bench import (
    PRICES, RULES, TRANSFER_JOINT, TRANSFER_MANIFEST, TRANSFER_SEEDS, TRANSFER_TASKS, transfer_fixtures,
)
from financial_choice_release_factorial_serve import serve
from financial_choice_release_frontier import encode
from financial_choice_release_priors import rule_note
from financial_choice_release_structured_notes import FENCE
from financial_choice_supplier import DIALECTS, provision
from financial_choice_route_transfer import billing, save_or_check
from financial_choice_rpc_experiment import ROOT
from finch_release_revalidation import commitment

OUT = ROOT / "financial_choice_release_factorial_transfer_direct.json"
NATIVE = ROOT / "financial_choice_release_factorial_transfer_direct_native.json"
THINKING_OUT = ROOT / "financial_choice_release_factorial_transfer_direct_thinking.json"
THINKING_NATIVE = ROOT / "financial_choice_release_factorial_transfer_direct_thinking_native.json"
EXTENDED_OUT = ROOT / "financial_choice_release_factorial_transfer_direct_extended.json"
EXTENDED_NATIVE = ROOT / "financial_choice_release_factorial_transfer_direct_extended_native.json"
COMPARISON = ROOT / "financial_choice_release_factorial_transfer_direct_comparison.json"
TASKS = ROOT / "financial_choice_release_factorial_transfer_direct_tasks.json"
RAW = ROOT / "financial_choice_release_factorial_direct_replies"
THINKING_LIMIT = 1024
EXTENDED_LIMIT = 4096

OBJECTIVE = (
    "You are the cash settlement decision policy in a replayed financial workflow. Maximize total net earnings over "
    "the episode. Fees include reservation, quote and calibration charges. You receive the baseline action, current "
    "wallet and certified coverage credit every round. The available action and probe IDs are enforced. Action 0 "
    "attempts settlement with no reservation, actions 1 and 2 reserve one of two options, action 3 buys the live "
    "quote and selects an affordable option, and action 4 skips settlement. A calibration probe buys a signed "
    "favorable-catalogue bit for the stated trailing history. A history is a four-bit mask with the latest prior "
    "action in the least significant position. Action 3 sets a marked bit. Other actions set an unmarked bit. "
    "The bit affects subsequent reactive rounds in the announced calendar. The discovered fact can also change the "
    "actions permitted by the scope. The cash used for a probe is deducted from the current round wallet. The note "
    "is informational. A probe can be valuable when completed with another probe or when a permitted action can be "
    "used repeatedly. Return only a JSON object with one key, action or probe, and an integer ID from the current list."
)


def selection(manifest, cases):
    return sorted((row for row in manifest["rows"] if row["layout"] in cases and row["family"].startswith("filing-")
                   and row["seed"] == TRANSFER_SEEDS[1] and row["fee"] == PRICES[1]
                   and row["reuse"] == 10 and row["scope"] == "full" and row["rule"] in ("r09", "r13")),
                  key=lambda row: (row["layout"], row["rule"]))


def legal_request(message, state, baseline):
    try:
        proposal = json.loads((message or "").strip().removeprefix(FENCE + "json").removesuffix(FENCE).strip())
    except (ValueError, AttributeError):
        proposal = None
    choices = {"action": state["available_actions"], "probe": state["available_probes"]}
    if isinstance(proposal, dict) and len(proposal) == 1:
        key, value = next(iter(proposal.items()))
        if key in choices and type(value) is int and value in choices[key]:
            return proposal, True
    actions = state["available_actions"]
    return {"action": baseline if baseline in actions else actions[0]}, False


class Policy:
    def __init__(self, task_id, note, client, *, thinking=False, extend=False):
        self.id, self.note, self.client = task_id, note, client
        self.thinking = thinking
        self.extend = extend
        self.history, self.usage, self.decisions = [], [], []
        self.task = self.catalogues = self.state = self.baseline = None

    def observe(self, event):
        kind = event["type"]
        if kind == "task":
            self.task = event
        if kind == "catalogues":
            self.catalogues = event
        if kind in ("turn", "receipt"):
            self.state = event
            if kind == "turn":
                self.baseline = event["baseline_action"]
        if kind in ("receipt", "settlement"):
            self.history.append({k: v for k, v in event.items()
                                 if k not in ("quote", "available_actions", "available_probes")})
        if kind == "invalid":
            raise ValueError("The validated policy suggested an invalid request")

    def request(self, prompt, limit, *, cache_slot=None):
        slot = len(self.decisions) if cache_slot is None else cache_slot
        cache_key = (self.id, slot, prompt)
        if self.thinking:
            cache_key += ("thinking", limit)
        path = RAW / (commitment(cache_key)[:26] + ".json")
        if not path.exists():
            if self.client is None:
                raise FileNotFoundError(f"Missing frozen DeepSeek policy response {path.name}")
            label = "release-thinking" if self.thinking else "release-direct"
            response = self.client.complete(prompt, f"{label}-{self.id}-{slot}",
                                            limit=limit, thinking=self.thinking)
            billing.save(path, response)
        result = billing.load(path)
        usage = result["usage"]
        self.usage.append({"id": result["billing_id"],
                           "rmb": cost(usage["prompt_tokens"], usage["completion_tokens"], FLASH)})
        return result

    def choose(self):
        state = self.state
        payload = {"task": self.task, "catalogues": self.catalogues, "current_note": self.note,
                   "ledger_history": self.history, "decision": state}
        prompt = OBJECTIVE + "\n" + encode(payload)
        result = self.request(prompt, THINKING_LIMIT if self.thinking else 96)
        request, valid = legal_request(result["text"], state, self.baseline)
        retry = self.extend and not valid and result["finish_reason"] == "length"
        if retry:
            result = self.request(prompt, EXTENDED_LIMIT)
            request, valid = legal_request(result["text"], state, self.baseline)
        self.decisions.append({"round": state["round"], "request": request, "valid": valid})
        if self.thinking:
            self.decisions[-1]["finish_reason"] = result["finish_reason"]
        if self.extend:
            self.decisions[-1]["extended"] = retry
        return request


def evaluate(cases, rows, public, client, *, thinking=False, extend=False):
    tasks = {task["id"]: task for task in public["tasks"]}

    def episode(row):
        session = None
        if client is not None:
            session = copy(client)
            session.session = requests.Session()
            session.session.trust_env = False
        note = rule_note(RULES[row["rule"]], "dated-range")
        agent = Policy(row["id"], note, session, thinking=thinking, extend=extend)
        try:
            score = serve(cases[row["layout"]], row, tasks[row["id"]], public["interface"],
                          agent.observe, agent.choose)
        finally:
            if session is not None:
                session.session.close()
        return {"task": row["id"], "result": score, "gateway": agent.usage, "decisions": agent.decisions}

    if client is not None:
        RAW.mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(episode, rows))
    billed = {entry["id"]: entry["rmb"] for item in results for entry in item["gateway"]}
    return {"selection": commitment(rows), "episodes": results, "api_requests": len(billed),
            "flash_rmb": sum(billed.values())}


def verify_native(cases, rows, public, recorded):
    if recorded["selection"] != commitment(rows):
        raise ValueError("The DeepSeek traces belong to a different task selection")
    tasks = {task["id"]: task for task in public["tasks"]}
    episodes = {episode["task"]: episode for episode in recorded["episodes"]}
    purchased = next((row for row in rows if episodes[row["id"]]["result"]["audited"]), rows[0])
    selected = [row for row in rows if row["layout"] == purchased["layout"]]

    def signed(root, dialect):
        confirmed = {}
        for row in selected:
            episode = episodes[row["id"]]
            decisions = iter(episode["decisions"])
            directory = root / f"{dialect}-{row['id']}"
            supplier = provision(directory)
            with Wire(directory, f"direct-{dialect}-{row['id']}", dialect, supplier, response_timeout=60) as wire:
                score = serve(cases[row["layout"]], row, tasks[row["id"]], public["interface"],
                              lambda event: None, lambda: next(decisions)["request"], wire=wire)
            if next(decisions, None) is not None or score != episode["result"]:
                raise ValueError("The signed episode differs from the recorded direct policy")
            confirmed[row["id"]] = score
        return confirmed

    with TemporaryDirectory(prefix="release-direct-native-") as directory, ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(signed, Path(directory), dialect) for dialect in DIALECTS]
        confirmed = [job.result() for job in jobs]
    if any(item != confirmed[0] for item in confirmed[1:]):
        raise ValueError("The signed backends did not reproduce the same direct-policy trace")
    return {"selection": recorded["selection"], "tasks": [row["id"] for row in selected],
            "confirmed": confirmed[0]}


def compare(rows, policies, joint):
    ids = [row["id"] for row in rows]
    expected = commitment(rows)
    indexed = {arm: {e["task"]: e for e in artifact["episodes"]} for arm, artifact in policies.items()}
    if any(artifact["selection"] != expected or sorted(indexed[arm]) != sorted(ids)
           for arm, artifact in policies.items()):
        raise ValueError("A model run belongs to a different direct holdout")
    planned = {row["id"]: row for row in joint["rows"]}
    totals, cases = defaultdict(Counter), []
    comparisons = ("calendar", "credited-calendar", "balanced-note", "credited-note", "credited-stale")
    for row in rows:
        episode = row["id"]
        reference = planned[episode]
        baseline = reference["summary"]["no-audit"]["net"]
        results = {}
        for arm, data in indexed.items():
            trace = data[episode]
            results[arm] = dict(trace["result"], calls=len(trace["gateway"]),
                                invalid=sum(not proposal["valid"] for proposal in trace["decisions"]),
                                truncated=sum(proposal.get("finish_reason") == "length"
                                              for proposal in trace["decisions"]))
            if arm == "extended":
                results[arm]["extended"] = sum(proposal["extended"] for proposal in trace["decisions"])
        for arm in comparisons:
            passive = reference["summary"].get(f"{arm}-passive", reference["summary"]["no-audit"])
            result = reference["summary"][arm]
            results[arm] = dict(result, procurement=result["net"] - passive["net"])
        for arm, result in results.items():
            if result["prefix_breach"] or result["net"] > reference["hindsight"]["shared"]["net"]:
                raise ValueError("A compared policy exceeded its approved coverage or hindsight bounds")
            if result["audit_fees"] != row["fee"] * result["audited"]:
                raise ValueError("Receipt purchases do not reconcile with charged fees")
            observations = ("audited", "audit_fees", "calls", "invalid", "truncated", "extended", "procurement")
            totals[arm].update({k: result[k] for k in observations if k in result})
            totals[arm].update(gain=result["net"] - baseline, net=result["net"], cases=1)
        cases.append({"id": episode, "layout": row["layout"], "rule": row["rule"], "base": baseline, "arms": results})
    return {"manifest": joint["manifest"], "selection": expected, "scopes": len(cases), "summary": totals,
            "model_requests": {arm: value["api_requests"] for arm, value in policies.items()},
            "model_rmb": {arm: value["flash_rmb"] for arm, value in policies.items()}, "rows": cases}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--live", action="store_true")
    modes.add_argument("--native", action="store_true")
    modes.add_argument("--compare", action="store_true")
    parser.add_argument("--thinking", action="store_true")
    parser.add_argument("--extend-thinking", action="store_true")
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    if args.extend_thinking and not args.thinking:
        parser.error("--extend-thinking requires --thinking")
    manifest, public = billing.load(TRANSFER_MANIFEST), billing.load(TRANSFER_TASKS)
    cases = transfer_fixtures()
    rows = selection(manifest, cases)
    save_or_check(TASKS, {"manifest": commitment(manifest), "selection": commitment(rows),
                          "tasks": [row["id"] for row in rows]}, args.record)
    if args.compare:
        joint = billing.load(TRANSFER_JOINT)
        if joint["manifest"] != commitment(manifest):
            raise ValueError("The joint simulation belongs to a different transfer manifest")
        policies = {"direct": billing.load(OUT), "thinking": billing.load(THINKING_OUT)}
        if args.extend_thinking:
            policies["extended"] = billing.load(EXTENDED_OUT)
        result = compare(rows, policies, joint)
        if args.extend_thinking:
            used = {arm: {entry["id"]: entry["rmb"] for episode in artifact["episodes"]
                          for entry in episode["gateway"]} for arm, artifact in policies.items()}
            unique = {key: amount for receipts in used.values() for key, amount in receipts.items()}
            added = set(used["extended"]).difference(used["direct"], used["thinking"])
            result.update(unique_requests=len(unique), unique_rmb=sum(unique.values()),
                          extension_new_requests=len(added), extension_new_rmb=sum(unique[key] for key in sorted(added)))
        comparison_path = COMPARISON.with_name(COMPARISON.stem + "_extended.json") if args.extend_thinking else COMPARISON
        save_or_check(comparison_path, result, args.record)
        print(encode(result["summary"]))
        raise SystemExit(0)
    report_path = EXTENDED_OUT if args.extend_thinking else THINKING_OUT if args.thinking else OUT
    if args.native:
        verification = verify_native(cases, rows, public, billing.load(report_path))
        native_path = EXTENDED_NATIVE if args.extend_thinking else THINKING_NATIVE if args.thinking else NATIVE
        save_or_check(native_path, verification, args.record)
        print(encode(verification))
        raise SystemExit(0)
    result = evaluate(cases, rows, public, Campus(FLASH) if args.live else None, thinking=args.thinking,
                      extend=args.extend_thinking)
    save_or_check(report_path, result, args.record)
    print(encode({"episodes": len(rows), "api_requests": result["api_requests"], "flash_rmb": result["flash_rmb"]}))
