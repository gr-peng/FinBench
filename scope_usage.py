"""Summarize observed campus usage, including truncated and unconfirmed requests."""

import collections
import json

from campus_api import FLASH, LEDGER, PILOT_CAP
from scope_bench import OUT


def summarize():
    requests = {}
    for line in LEDGER.read_text().splitlines():
        if line:
            event = json.loads(line)
            requests[event["id"]] = event
    by_model = {}
    for model in sorted({r["model"] for r in requests.values()}):
        events = [r for r in requests.values() if r["model"] == model]
        complete = [r for r in events if r["status"] == "completed"]
        pending = [r for r in events if r["status"] == "reserved"]
        by_model[model] = {
            "completed": len(complete),
            "reserved": len(pending),
            "prompt_tokens": sum(r["prompt_tokens"] for r in complete),
            "completion_tokens": sum(r["completion_tokens"] for r in complete),
            "estimated_rmb": round(sum(r["reserved_or_estimated_rmb"] for r in complete), 8),
            "reserved_rmb": round(sum(r["reserved_or_estimated_rmb"] for r in pending), 8),
        }
    finishes = collections.Counter()
    for response_file in sorted(OUT.glob("flash_responses*.jsonl")):
        for line in response_file.read_text().splitlines():
            response = json.loads(line)
            assert response["model"] == FLASH
            assert response["billing_id"] in requests
            counts = response["usage"].get("completion_tokens_details") or {}
            mode = "thinking" if counts.get("reasoning_tokens", 0) else "ordinary"
            finishes[(mode, response["finish_reason"], bool(response["text"]))] += 1
    report = {
        "project_cap_rmb": PILOT_CAP,
        "by_model": by_model,
        "estimated_total_rmb": round(sum(r["estimated_rmb"] for r in by_model.values()), 8),
        "conservative_total_rmb": round(
            sum(r["estimated_rmb"] + r["reserved_rmb"] for r in by_model.values()), 8
        ),
        "response_statuses": [
            {"mode": k[0], "finish_reason": k[1], "has_output": k[2], "count": v}
            for k, v in sorted(finishes.items())
        ],
    }
    (OUT / "usage.json").write_text(json.dumps(report, sort_keys=True, indent=2) + "\n")
    return report


if __name__ == "__main__":
    print(json.dumps(summarize(), indent=2))
