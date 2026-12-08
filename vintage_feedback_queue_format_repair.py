"""Recover a valid model submission from a synthetic-only queue policy menu."""

import argparse
from itertools import product
import json

from campus_api import Campus, FLASH, cost
import vintage_feedback_queue_experiment as study

OUT = study.RESPONSES.with_name("vintage_feedback_queue_format_repair.json")


def menu(cfg, fitted):
    candidates = {}
    for key, (advance, probe) in zip("ABCDEF", product(cfg["advance_options"], (False, True)), strict=True):
        totals = {p: rows[f"a{advance}/p{int(probe)}"][:2] for p, rows in fitted["development"].items()}
        candidates[key] = dict(advance=advance, allow_probe=probe, synthetic_cost_and_probes=totals)
    return candidates


def replay(client=None):
    cfg, frozen = study.files.load(study.PROTOCOL), study.files.load(study.FIT)
    assert not any(frozen["parsed"].values())
    candidates = menu(cfg, frozen)
    prompt = (
        "Pick one candidate to minimize total synthetic costs across the four conditions. "
        "This is a selection task, not code generation. Reply with one capital letter from A through F. "
        "Do not return JSON, options, explanations or a list. Each observation is [cost, probes]. "
        + json.dumps(candidates, separators=(",", ":"), sort_keys=True)
    )
    if OUT.exists():
        raw = study.files.load(OUT)
        if raw["prompt"] != prompt:
            raise ValueError("The saved menu response belongs to a different synthetic experiment")
        reply = raw["response"]
    elif client is None:
        raise ValueError("A saved menu response is required")
    else:
        reply = client.complete(prompt, "vintage-feedback-queue/post-freeze-format-repair", limit=20)
    selection = (reply["text"] or "").strip()
    source = candidates.get(selection)
    program = {k: source[k] for k in ("advance", "allow_probe")} if source is not None else None
    if program is not None:
        study.parse(program, cfg)
    usage = reply["usage"]
    result = dict(prompt=prompt, response=reply, selection=selection, program=program,
                  original_fit=study.files.sha(study.FIT.read_bytes()),
                  api_rmb=cost(usage["prompt_tokens"], usage["completion_tokens"], FLASH))
    study.record(OUT, result)
    print(json.dumps({k: result[k] for k in ("selection", "program", "api_rmb")}, sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    flags = parser.parse_args()
    replay(Campus(FLASH) if flags.live else None)
