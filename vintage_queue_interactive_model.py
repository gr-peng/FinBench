"""Run a live model at claim decisions over the ordinary JSONL client protocol."""

import argparse
import json
import subprocess
import sys

from campus_api import Campus, FLASH, cost
import vintage_queue_interactive_experiment as environment

BASE = environment.SUMMARY
REQUESTS = BASE.with_name(f"{environment.NAME}_model_cases.json")
RESPONSES = BASE.with_name(f"{environment.NAME}_model_responses.json")
REPORT = BASE.with_name(f"{environment.NAME}_model_report.json")


def choose_cases():
    archive = environment.files.load(environment.TRACE)
    result = {}
    for condition, direction in (("price", 1), ("joint", -1)):
        matches = []
        for key, cases in archive.items():
            index, world, tariff = key.split("/")
            if world == condition and tariff == "product":
                a, f = (cases[x]["metrics"]["net"] for x in ("adaptive", "frozen"))
                if direction * (a - f) > 0:
                    matches.append(int(index))
        result[condition] = dict(index=min(matches), condition=condition, tariff="product")
    return result


def request(observation, claims):
    rows = [{k: offer[k] for k in ("fee", "focus_cost", "mean_after", "worst_after", "fields")}
            for offer in claims]
    return ("You control paid decoder evidence in a financial sandbox. The next shadow action is "
            "already scheduled. You may skip or buy one ready attachment. All costs are ticks. "
            "A purchase is affordable only if its fee plus worst_after is within remaining. "
            "Prefer lower expected current evidence cost (fee plus mean_after). Lower than focus_cost "
            "is required. Return only a one-element JSON array: [0] to skip, [1] for the first claim, "
            f"and so on. Remaining {observation['remaining']}. Offers in order: {json.dumps(rows)}")


def parse(text, count):
    for line in reversed((text or "").strip().splitlines()):
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if type(row) is list and len(row) == 1 and type(row[0]) is int and 0 <= row[0] <= count:
            return row[0]
    return None


def episode(name, fixture, query):
    args = [sys.executable, str(environment.ROOT / "vintage_queue_interactive_experiment.py"), "--serve",
            str(fixture["index"]), "--contract", fixture["condition"], "--tariff", fixture["tariff"]]
    process = subprocess.Popen(args, text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    trail, called = [], 0
    try:
        response = json.loads(process.stdout.readline())
        while not response["observation"]["done"]:
            obs = response["observation"]
            default = environment.env.scripted(obs, "never")
            action = next(a for a in obs["actions"] if a["id"] == default)
            claims = [a for a in obs["actions"] if a["kind"] == "claim" and a["new_proof"] and a["mean_after"] is not None]
            model = None
            if claims and action["kind"] in ("reconstruct", "full") and called < 4:
                question = request(obs, claims)
                key = f"{name}/{obs['revision']}"
                model = parse(query(key, question), len(claims))
                called += 1
                if model:
                    action = claims[model - 1]
            process.stdin.write(json.dumps({"id": action["id"]}) + "\n")
            process.stdin.flush()
            response = json.loads(process.stdout.readline())
            if "error" in response:
                raise ValueError(response["error"])
            trail.append(dict(chosen=action["kind"], model=model,
                              receipts=[step["kind"] for step in response["receipt"]]))
        process.stdin.close()
        if process.wait(timeout=10):
            raise RuntimeError("The JSONL provider failed to exit")
        return dict(calls=called, trace=trail, metrics=response["evaluation"])
    finally:
        if process.poll() is None:
            process.terminate()
            process.wait(timeout=10)


def measure(live):
    cases = environment.files.load(REQUESTS)
    replies = environment.files.load(RESPONSES) if RESPONSES.exists() else {}
    client = Campus(FLASH) if live else None
    used = set()

    def ask(key, question):
        if key not in replies:
            if client is None:
                raise ValueError(f"Missing archived model response {key}")
            reply = client.complete(question, "vintage-interactive-claim", limit=128)
            replies[key] = dict(prompt=question, response=reply)
            environment.files.save(RESPONSES, replies)
            print(f"Archived live economic action {key}", flush=True)
        if question != replies[key]["prompt"]:
            raise ValueError("Live economic prompt changed")
        used.add(key)
        return replies[key]["response"]["text"]

    result = {name: episode(name, fixture, ask) for name, fixture in cases.items()}
    if used != set(replies):
        raise ValueError("Archived model execution differs from real provider decisions")
    rmb = sum(cost(v["response"]["usage"]["prompt_tokens"], v["response"]["usage"]["completion_tokens"], FLASH)
              for v in replies.values())
    return dict(cases=result, rmb=rmb)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--prepare", action="store_true")
    options.add_argument("--live", action="store_true")
    options.add_argument("--record", action="store_true")
    args = parser.parse_args()
    if args.prepare:
        environment.record(REQUESTS, choose_cases())
    else:
        result = measure(args.live)
        if args.record:
            environment.record(REPORT, result)
        elif not args.live and result != environment.files.load(REPORT):
            raise ValueError("Interactive client results changed")
        print(json.dumps(result, indent=2))
