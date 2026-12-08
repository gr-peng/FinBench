"""Replay a compact, decision-equivalent menu for the model acquisition control."""

import argparse
import json

from campus_api import Campus, FLASH, cost
import vintage_queue_tariff_microflow_experiment as study

REQUESTS = study.REQUESTS.with_name(f"{study.NAME}_compact_requests.json")
RESPONSES = study.RESPONSES.with_name(f"{study.NAME}_compact_responses.json")
OUT = study.SUMMARY.with_name(f"{study.NAME}_compact_model.json")


def frontier(rows):
    pairs = set((r["paid"], r["regret"]) for r in rows)
    return [list(pair) for pair in sorted(pair for pair in pairs if not any(
        other != pair and other[0] >= pair[0] and other[1] >= pair[1] for other in pairs
    ))]


def compact(original):
    _, input_data = original.split("Stop regret: ", 1)
    stop, options = input_data.split(". Possible acquisitions and reply-dependent losses: ", 1)
    candidates = [dict(i=choice["index"], outcomes=frontier(choice["outcomes"])) for choice in json.loads(options)]
    choice = ("Return only compact JSON with key invoice and integer index, or null. No explanation. "
              "Each candidate has possible pairs [fee, regret]. Its score is the largest fee + regret "
              "from any of its pairs. Choose the candidate with lowest score if strictly less than stop, "
              "otherwise choose null. Stop=" + stop + ". Candidates=" + json.dumps(candidates, separators=(",", ":")))
    return dict(prompt=choice, stop=float(stop), candidates=candidates)


def prepare():
    study.record(REQUESTS, {key: compact(prompt) for key, prompt in study.files.load(study.REQUESTS).items()})


def live():
    requests = study.files.load(REQUESTS)
    answers = study.files.load(RESPONSES) if RESPONSES.exists() else {}
    client = Campus(FLASH)
    for key, entry in requests.items():
        if key not in answers:
            response = client.complete(entry["prompt"], "vintage-queue-tariff-microflow-compact", limit=512)
            answers[key] = dict(prompt=entry["prompt"], response=response)
            study.files.save(RESPONSES, answers)
            print(f"Archived compact pilot choices {len(answers)}/{len(requests)}", flush=True)


def parse(answer):
    try:
        parsed = json.loads(answer)
    except (ValueError, TypeError):
        return False, None
    if not isinstance(parsed, dict) or set(parsed) != {"invoice"}:
        return False, None
    value = parsed["invoice"]
    return (True, value) if value is None or type(value) is int else (False, None)


def run():
    cfg = study.files.load(study.PROTOCOL)
    manifest = study.files.load(study.MANIFEST)
    main = study.files.load(study.SUMMARY)["profiles"]
    requests = study.files.load(REQUESTS)
    responses = study.files.load(RESPONSES)
    full = study.files.load(study.RESPONSES)
    if requests != {key: compact(item["prompt"]) for key, item in full.items()} or set(requests) != set(responses):
        raise ValueError("Compact queries do not match all sealed long-form decisions")
    choices = {}
    for key, entry in requests.items():
        if entry["prompt"] != responses[key]["prompt"]:
            raise ValueError("Compact request and archived answer are mismatched")
        old_valid, old_choice = parse(full[key]["response"]["text"])
        valid, choice = parse(responses[key]["response"]["text"])
        scores = [max(paid + regret for paid, regret in candidate["outcomes"]) for candidate in entry["candidates"]]
        best = min(range(len(scores)), key=lambda i: scores[i])
        expected = best if scores[best] < entry["stop"] else None
        if choice is not None and not 0 <= choice < len(scores):
            valid, choice = False, None
        usage = responses[key]["response"]["usage"]
        choices[key] = dict(full_valid=old_valid, full_choice=old_choice, compact_valid=valid, compact_choice=choice,
                            stop=entry["stop"], expected=expected,
                            decision_loss=(entry["stop"] if choice is None else scores[choice]) - min(entry["stop"], scores[best]),
                            api_rmb=cost(usage["prompt_tokens"], usage["completion_tokens"], FLASH))
    matched = {}

    def ask(prompt):
        key = study.files.sha(prompt.encode())
        return choices[key]["compact_choice"], key

    for name, term, *panel in study.panel_data(cfg, manifest):
        for style in cfg["tariffs"]:
            waiver, setup = max(cfg["waivers"]), cfg["trial_setups"][0]
            key = f"{name}/{term}/{style}/waiver{waiver}/setup{setup}"
            if "model" not in main[key]:
                continue
            price = study.micro.Pricing(setup, cfg["trial_per_task"], cfg["trial_rate"])
            stats, trace, _ = study.rollout(panel, study.previous.TRUTH[style], waiver, cfg, "model", price, ask)
            called = [row["request"] for row in trace if row["request"] is not None]
            matched[key] = dict(request=next(iter(called), None), compact=stats, full=main[key]["model"],
                                exact_selector=main[key]["scoped"])
    return dict(choices=choices, profiles=matched, source=study.files.sha(study.SEAL.read_bytes()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    for mode in ("prepare", "live", "record"):
        modes.add_argument(f"--{mode}", action="store_true")
    args = parser.parse_args()
    if args.prepare:
        prepare()
    elif args.live:
        live()
    else:
        replay = run()
        if args.record:
            study.record(OUT, replay)
        elif replay != study.files.load(OUT):
            raise ValueError("Compact model replay did not reproduce")
        print(f"Verified {len(replay['choices'])} paired pilot menus")
