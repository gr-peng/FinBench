"""One approved provider, bounded spending, and an append-only usage ledger."""

import fcntl
import getpass
import json
import os
import uuid
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
ENDPOINT = "https://aigc-api.hkust-gz.edu.cn/api/v2/chat/completions"
MODEL = "gpt-4o-mini"
FLASH = "DeepSeek-V4.1-Flash"
RATES = {"gpt-4o-mini": (1.110, 4.399), "gpt-4o": (18.328, 73.310), FLASH: (0.50, 2.00)}
PILOT_CAP = 105.0  # User's cumulative campus budget in RMB.
LEDGER = HERE / "results" / "api_usage.jsonl"


def cost(inputs, outputs, model=MODEL):
    price_in, price_out = RATES[model]
    return (inputs * price_in + outputs * price_out) / 1_000_000


def account(event):
    with LEDGER.open("a+") as ledger:
        fcntl.flock(ledger, fcntl.LOCK_EX)
        ledger.seek(0)
        last = {}
        for line in ledger:
            row = json.loads(line)
            last[row["id"]] = row["reserved_or_estimated_rmb"]
        total = sum(last.values()) - last.get(event["id"], 0) + event["reserved_or_estimated_rmb"]
        if event["status"] == "reserved" and total > PILOT_CAP:
            raise RuntimeError("Pilot billing cap reached")
        ledger.write(json.dumps(event, sort_keys=True) + "\n")
        ledger.flush()
        os.fsync(ledger.fileno())


class CampusHTTPError(RuntimeError):
    def __init__(self, status):
        self.status = status
        super().__init__(f"Campus HTTP {status}; reservation retained")


class Campus:
    def __init__(self, model=MODEL, *, flash_output_cap=512):
        if model not in RATES:
            raise ValueError("No verified campus tariff for this model")
        if type(flash_output_cap) is not int or not 1 <= flash_output_cap <= 4096:
            raise ValueError("Invalid Flash output allowance")
        self.model = model
        self.ordinary_cap = flash_output_cap if model == FLASH else 512
        self.key = os.environ.get("AIGC_API_KEY") or getpass.getpass("Campus token (hidden): ")
        self.session = requests.Session()
        self.session.trust_env = False

    def complete(self, prompt, label, limit=260, *, thinking=False):
        tokens_upper = len(prompt.encode("utf-8")) + 128
        output_cap = 4096 if self.model == FLASH and thinking else self.ordinary_cap
        if tokens_upper > 20000 or not 1 <= limit <= output_cap:
            raise ValueError("Request exceeds this pilot's bound")
        identifier = uuid.uuid4().hex
        common = {"id": identifier, "model": self.model, "label": label}
        reserve = cost(tokens_upper, limit, self.model) * 2
        account({**common, "status": "reserved", "reserved_or_estimated_rmb": reserve})
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            "max_tokens": limit,
        }
        if self.model == FLASH:
            payload["chat_template_kwargs"] = {"enable_thinking": thinking}
        response = self.session.post(
            ENDPOINT,
            timeout=(8, 180 if thinking else 80),
            allow_redirects=False,
            headers={"Authorization": "Bearer " + self.key},
            json=payload,
        )
        if response.status_code != 200:
            # Retain the reservation when a request's actual billing is unknown.
            raise CampusHTTPError(response.status_code)
        body = response.json()
        usage = body["usage"]
        inp, out = usage["prompt_tokens"], usage["completion_tokens"]
        actual = cost(inp, out, self.model)
        account(
            {
                **common,
                "status": "completed",
                "reserved_or_estimated_rmb": actual,
                "prompt_tokens": inp,
                "completion_tokens": out,
            }
        )
        choice = body["choices"][0]
        return {
            "text": choice["message"]["content"],
            "usage": usage,
            "finish_reason": choice.get("finish_reason"),
            "model": body.get("model", self.model),
            "billing_id": identifier,
        }


if __name__ == "__main__":
    print(Campus().complete("Reply with just OK.", "connectivity", limit=8))
