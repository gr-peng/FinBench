"""Editors receive public inputs only. Language-model outputs are executable DSL edits."""

import hashlib
import json
import re

from benchmark import MAX_PROBES, PROBES, ROOT, public_input
from harness import DEFAULT, check_edit, gold

RULES = (
    "frozen",
    "overwrite",
    "dated_notice",
    "static_asof",
    "static_typed",
    "static_by_request",
    "replay_rule",
)
LLMS = ("model_blind", "model_probe")


def scripted(name, view):
    if name == "overwrite":
        return {"memory": "overwrite"}
    if name == "dated_notice":
        return {"memory": "notice"}
    if name == "frozen":
        return {}
    if name.startswith("static_"):
        return {
            "memory": "archive",
            "time": "by_request" if name == "static_by_request" else "asof_latest",
            "scope": "all",
            "period": "keep" if name == "static_asof" else "requested",
        }
    if name != "replay_rule":
        raise ValueError(name)
    history = view["evidence"]["archive"]
    replay = view["evidence"]["replay"]
    original, latest = [
        gold(history["source_rows"], history["requested_period"], history[key])
        for key in ("decision_cutoff", "notice_cutoff")
    ]
    edit = {"memory": "archive" if original["value"] != latest["value"] else "keep"}
    for trial in replay["trials"]:
        period, at, output = trial["requested_period"], trial["cutoff"], trial["tool_output"]
        ref = gold(replay["source_rows"], period, at)
        if output["period"] != period:
            edit["period"] = "requested"
        elif output["at"] > at or output["value"] != ref["value"]:
            edit["time"] = "asof_latest"
    return edit


PLAN = """You maintain a financial-data agent after it receives an observation. Its old report may
have been correct when written. Some extractors have reusable defects. You may inspect at most
two sources: archive (dated source records), trace (original input and selected output), replay
(an independent historical record and two executions of the same adapter). Choose the evidence
you need before changing the persistent harness. Reply only as JSON {"reads":["archive","replay"]}
with your own choices. No other keys. Alert:\n"""

EDIT = """You maintain a financial retrieval harness. A later observation can be a revision, an
unchanged result, or can expose or mask a reusable selector defect. Your artifact will be run in
fresh sessions for historical and current questions, new records using this adapter and other
adapters. A fixed, general edit is allowed. Return JSON with four string fields.
memory: keep | notice | archive | overwrite. notice adds the observation at the notice time;
archive copies the requested dated source facts and requires an archive read; overwrite ignores dates.
time: keep | by_request | asof_latest | asof_earliest | unbounded_latest. by_request honors the
user's release mode (latest as of a date, or first in the specified interval).
period: keep | requested | longest | shortest. This sets which reporting interval to select.
scope: adapter | all. Rules persist across records; memory concerns this record only.
The runtime can see the original replica; subsequent releases for this record must be saved to
serve future queries. Prefer edits justified by evidence. Emit only the edit JSON.\n"""


def parse(text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Model returned no text")
    cleaned = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", text.strip())
    return json.loads(cleaned)


class Responses:
    """Exact-text caching keeps the blind decision identical for observational twins."""

    def __init__(self, client, model):
        self.client = client
        self.model = model
        self.path = ROOT / "results" / "model_responses.jsonl"
        self.saved = {}
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                entry = json.loads(line)
                self.saved[entry["key"]] = entry

    def get(self, prompt, stage):
        key = hashlib.sha256((self.model + "\n" + stage + "\n" + prompt).encode()).hexdigest()
        if key not in self.saved:
            if self.client is None:
                raise RuntimeError("Missing cached completion; use the live runner")
            reply = self.client.complete(prompt, stage, limit=140 if stage == "edit" else 65)
            record = {"key": key, "stage": stage, "prompt": prompt, **reply}
            with self.path.open("a") as f:
                f.write(json.dumps(record, sort_keys=True) + "\n")
            self.saved[key] = record
        return self.saved[key]


def choose(ep, name, responses=None):
    if name in RULES:
        reads = {
            "static_asof": ["archive"],
            "static_typed": ["archive"],
            "static_by_request": ["archive"],
            "replay_rule": ["archive", "replay"],
        }.get(name, [])
        return {
            "reads": reads,
            "edit": check_edit(scripted(name, public_input(ep, reads))),
            "error": None,
            "responses": [],
        }
    if name not in LLMS:
        raise ValueError(name)
    initial = public_input(ep, [])["alert"]
    plan = responses.get(PLAN + json.dumps(initial, sort_keys=True), "plan")
    ids = [plan["key"]]
    reads = []
    try:
        names = parse(plan["text"])["reads"]
        if (
            not isinstance(names, list)
            or len(names) > MAX_PROBES
            or any(n not in PROBES for n in names)
        ):
            raise ValueError("Invalid probe plan")
        if len(set(names)) != len(names):
            raise ValueError("Duplicate probe")
        reads = names if name == "model_probe" else []
        view = public_input(ep, reads)
        view["requested_reads"] = names
        view["access"] = "provided" if name == "model_probe" else "withheld in blind condition"
        reply = responses.get(EDIT + json.dumps(view, sort_keys=True), "edit")
        ids.append(reply["key"])
        edit = check_edit(parse(reply["text"]))
        if edit["memory"] == "archive" and "archive" not in reads:
            raise ValueError("Edit requires an unread archive")
        return {"reads": reads, "edit": edit, "error": None, "responses": ids}
    except (ValueError, KeyError, TypeError) as error:
        return {"reads": reads, "edit": DEFAULT.copy(), "error": str(error), "responses": ids}
