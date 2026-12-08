"""Elicit a source contract from the maintenance agent and compile its claimed relations."""

import argparse
from functools import lru_cache

import market_origin_memory as mem
import market_origin_synthesis as synthesis
import market_tick_policy as campus

PROTOCOL = mem.data.origin.data.BASE / "origin_relations_protocol.json"
RESPONSES = mem.RESULTS / "origin_relation_responses.jsonl"
FROZEN = mem.RESULTS / "origin_relation_graphs.json"
OUT = mem.RESULTS / "origin_relation_readers.json"
NAMES = (("root", "physical", "first"), ("gamma", "alpha", "beta"))
ARMS = ("legacy", "documentation", "trajectory", "both")


def prompt(v, arm):
    r, b, f = NAMES[v]
    text = (
        "You maintain a financial execution agent. Its reader is compiled automatically from your source contract. "
        f"A serial feed exposes three timestamps on the same reported fill. Field {r} is the start of the order's family, {b} the admission of the currently addressed reference, {f} the first observed execution of that reference in this deployment. "
        "A previously installed contract assumed the first two source columns were interchangeable. Decide which comparisons to keep after deployment. "
        f"Old source examples: ({r},{b},{f})=(17,17,25) and (58,58,61). "
        "Return only JSON with key edges. Each member of its array is a two-string array [left,right] asserting left<=right on EVERY eligible record. "
        "Use only these three field names. List enough edges for the compiler to infer all guaranteed relations by transitivity. To assert equality, supply both directions. "
        "Observations run in event-time order; distinct events can have the same clock value. Do not add relations solely because two sample values coincide. "
    )
    if arm in ("documentation", "both"):
        text += " New release documentation: ADD introduces an order family and reference. A REPLACE retires its current reference and supplies a new reference for subsequent events while retaining the family. EXEC addresses an existing live reference. "
    if arm in ("trajectory", "both"):
        text += f" Executed development trace: ADD id=7 at 12, REPLACE 7 by 9 at 19, EXEC id=9 at 22. The returned fields are {r}=12, {b}=19, {f}=22. "
    return text


def closure(edges):
    reach = set(edges)
    while True:
        implied = {(a, d) for a, b in reach for c, d in reach if b == c and a != d}
        if implied <= reach:
            return tuple(sorted(reach))
        reach.update(implied)


def decode(program, names):
    if (
        not isinstance(program, dict)
        or set(program) != {"edges"}
        or not isinstance(program["edges"], list)
    ):
        raise ValueError("Expected an edges array")
    parsed = set()
    for pair in program["edges"]:
        if (
            not isinstance(pair, list)
            or len(pair) != 2
            or any(n not in names for n in pair)
        ):
            raise ValueError("Unknown or malformed field relation")
        a, b = map(names.index, pair)
        if a != b:
            parsed.add((a, b))
    return closure(parsed)


def freeze(live=False):
    proposed = campus.generate(
        live, prompt, ARMS, RESPONSES, "origin_relation_contract"
    )
    mem.data.files.save(
        FROZEN,
        dict(
            programs=proposed, protocol_sha256=mem.data.files.sha(PROTOCOL.read_bytes())
        ),
    )
    print("Frozen model-supplied source contracts", len(proposed), flush=True)


def run():
    batch = mem.data.files.load(FROZEN)
    if batch["protocol_sha256"] != mem.data.files.sha(PROTOCOL.read_bytes()):
        raise ValueError("Changed relation protocol")
    refs = {
        "control/independent": ((0, 2), (1, 2)),
        "control/equal": closure(((0, 1), (1, 0), (1, 2))),
        "control/true": synthesis.GOLD,
    }
    err = {}
    graphs = dict(refs)
    for name, p in batch["programs"].items():
        try:
            graphs[name] = decode(p["source"], NAMES[int(name.split("/")[0])])
        except ValueError as exc:
            graphs[name] = None
            err[name] = str(exc)

    @lru_cache(maxsize=None)
    def compiled(edges):
        return synthesis.synthesize(edges)

    result = {}
    gold = set(synthesis.GOLD)
    for name, g in graphs.items():
        if g is None:
            result[name] = dict(
                graph=None,
                compile_error=err[name],
                program={"write": "physical", "read": "2"},
            )
            continue
        made = compiled(g)
        result[name] = dict(
            graph=g,
            missing=sorted(gold - set(g)),
            spurious=sorted(set(g) - gold),
            finite_states=made["unique_public_states"],
            compile_error=None,
            program={"write": "physical", "read": made["sql"]},
        )
    mem.data.files.save(
        OUT, dict(results=result, protocol_sha256=batch["protocol_sha256"])
    )
    print("Compiled model and reference graphs", len(result), flush=True)


def submissions():
    record = mem.data.files.load(OUT)
    return {
        "relation/" + name: item["program"] for name, item in record["results"].items()
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    flags = p.add_mutually_exclusive_group()
    flags.add_argument("--live-campus", action="store_true")
    flags.add_argument("--freeze", action="store_true")
    args = p.parse_args()
    if args.live_campus or args.freeze:
        freeze(args.live_campus)
    else:
        run()
