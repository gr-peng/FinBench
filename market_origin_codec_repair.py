"""Mutate the model's own writer after a retained-evidence collision and validate its proposals."""

import argparse
from itertools import combinations, product
import json

import market_origin_codec as codec
from market_origin_codec import mem

PROTOCOL = mem.data.origin.data.BASE / "origin_codec_repair_protocol.json"
RESPONSES = mem.RESULTS / "origin_codec_repair_responses.jsonl"
FROZEN = mem.RESULTS / "origin_codec_repair_programs.json"
OUT = mem.RESULTS / "origin_codec_repair_benchmark.json"
ARMS = ("retry", "score", "witness", "both")


def as_code(obj):
    if isinstance(obj, dict) and set(obj) == {"stamp", "bit"}:
        pair = (obj["stamp"], obj["bit"])
        if pair in codec.CODES:
            return pair
    return None


def collision(code):
    s = mem.NS
    t, c = 903 * s, 900 * s
    seen = {}
    for b, r in product((901 * s, 902 * s, 903 * s), (901 * s, 902 * s, 903 * s)):
        if r > b:
            continue
        saved = codec.receipt(code, b, r, t, c)
        for k in (0, 1):
            q = t - s
            key = (saved, k, q)
            truth = int((r if k else b) >= q)
            obj = dict(root=r, physical=b, truth=truth)
            if key in seen and seen[key]["truth"] != truth:
                if codec.answer(code, saved, t, k, q) != 2:
                    raise ValueError("Uncertified trace pair")
                return dict(
                    fill=t,
                    initial_cutoff=c,
                    cutoff=q,
                    ask=("physical", "root")[k],
                    saved_value=saved[0],
                    saved_bit=int(saved[1]),
                    worlds=[seen[key], obj],
                    reader="reread",
                )
            seen[key] = obj
    raise ValueError("No diagnostic collision in the training grid")


def freeze(live=False):
    previous = mem.data.files.load(codec.destination.FROZEN)
    dev = previous["development"]
    parents = [as_code(previous["programs"][f"{i}/blind"]["source"]) for i in (0, 1)]
    witness = [collision(c) for c in parents]

    def prompt(v, arm):
        base = codec.prompt(v, "blind", dev)
        old = 'Return only JSON {"stamp":"physical or root","bit":"one allowed predicate name"}.'
        if old not in base:
            raise ValueError("Changed writer prompt")
        text = base.replace(
            old,
            'Return only JSON {"candidates":[{"stamp":"physical or root","bit":"one allowed predicate name"}]}. List at most three alternative writers in preference order.',
        )
        text += (
            " Previous deployed program: "
            + json.dumps(dict(zip(("stamp", "bit"), parents[v])))
            + ". A frozen verifier can run the candidates on separate development cases; each proposed schema must be valid on its own."
        )
        if arm in ("score", "both"):
            pos = codec.CODES.index(parents[v])
            text += f" Your deployed writer required {dev['scores']['16'][pos]} rereads out of 192 independent later calls on 32 development orders."
        if arm in ("witness", "both"):
            text += (
                " Two possible sources induced exactly the same receipt in your own writer, but required opposite decisions. Replayed case: "
                + json.dumps(witness[v], sort_keys=True)
                + "."
            )
        return text

    replies = codec.campus.generate(
        live, prompt, ARMS, RESPONSES, "origin_codec_repair"
    )
    ranking = dev["scores"]["64"]
    decisions = {}
    for key, p in replies.items():
        par = parents[int(key.split("/")[0])]
        obj = p["source"]
        alternatives = []
        raw = obj.get("candidates") if isinstance(obj, dict) else None
        if isinstance(raw, list):
            for x in raw[:3]:
                code = as_code(x)
                if code and code not in alternatives:
                    alternatives.append(code)
        pool = [par, *[c for c in alternatives if c != par]]
        best = min(pool, key=lambda c: ranking[codec.CODES.index(c)])
        decisions[key] = dict(
            parent=par,
            alternatives=alternatives,
            first=alternatives[0] if alternatives else par,
            selected=best,
            under_budget=isinstance(raw, list) and len(raw) <= 3,
        )
    mem.data.files.save(
        FROZEN,
        dict(
            replies=replies,
            decisions=decisions,
            witnesses=witness,
            protocol_sha256=codec.itch.digest(PROTOCOL),
            parent_sha256=codec.itch.digest(codec.destination.FROZEN),
        ),
    )
    print("Frozen second-generation writer pools", len(decisions), flush=True)


def run():
    batch = mem.data.files.load(FROZEN)
    if batch["protocol_sha256"] != codec.itch.digest(PROTOCOL) or batch[
        "parent_sha256"
    ] != codec.itch.digest(codec.destination.FROZEN):
        raise ValueError("Second-generation writer inputs changed")
    out = mem.data.files.load(codec.OUT)
    dev = mem.data.files.load(codec.destination.FROZEN)["development"]
    ranking = dev["scores"]["64"]

    def score(c):
        return out["scores"]["/".join(c)]["total"]["reads"]

    results = {}
    for name, d in batch["decisions"].items():
        parent = tuple(d["parent"])
        selected = tuple(d["selected"])
        extras = sum(tuple(c) != parent for c in d["alternatives"])
        combined = []
        for extra in combinations((c for c in codec.CODES if c != parent), extras):
            chosen = min((parent, *extra), key=lambda x: ranking[codec.CODES.index(x)])
            combined.append(score(chosen))
        results[name] = dict(
            parent=score(parent),
            first=score(d["first"]),
            selected=score(selected),
            extra_valid_candidates=extras,
            restricted_best_held=min(map(score, [parent, *d["alternatives"]])),
            uniform_pools=len(combined),
            uniform_sum_reads=sum(combined),
            uniform_mean_reads=sum(combined) / len(combined),
            uniform_fraction_at_least_as_good=sum(
                x <= score(selected) for x in combined
            )
            / len(combined),
        )
    mem.data.files.save(
        OUT, dict(results=results, protocol_sha256=batch["protocol_sha256"])
    )
    print("Scored proposal generation and selection", len(results), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--freeze", action="store_true")
    g.add_argument("--live-campus", action="store_true")
    args = p.parse_args()
    if args.live_campus or args.freeze:
        freeze(args.live_campus)
    else:
        run()
