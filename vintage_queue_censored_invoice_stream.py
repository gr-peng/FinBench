"""Record only the invoice actually emitted by an ordinary benchmark continuation."""

import argparse
from collections import Counter, defaultdict
import json

import vintage_queue_interactive_path_likelihood_experiment as prior

bench, method, cal = prior.bench, prior.method, prior.cal
OUT = prior.BASE.with_name("vintage_queue_censored_invoice_stream.json")


def action_task(action):
    return action["arm"], action["job"], action["policy"]


def spent(reply, clock):
    return round(sum(row["charge"] for row in reply["receipt"]) * clock)


def prepare():
    if bench.hashes() != bench.files.load(bench.SEAL):
        raise ValueError("The live invoice environment changed")
    archive = bench.files.load(prior.PATHS)
    by_state = defaultdict(list)
    for serial, row in enumerate(archive):
        if row["contract"] == "train":
            by_state[row["index"], row["tariff"], row["revision"]].append(serial)
    cfg = bench.files.load(bench.PROTOCOL)["conditions"]["train"]
    recorded, count = [], Counter()
    for fixture in bench.fixtures():
        for tariff in fixture.fees:
            session = fixture.session(cfg, tariff, (fixture.index, tariff, "ordinary"))
            while not session.done:
                observation = session.observe()
                identifier = bench.env.scripted(observation, "adaptive")
                action = next(a for a in observation["actions"] if a["id"] == identifier)
                serials = by_state.get((fixture.index, tariff, observation["revision"]))
                if not serials:
                    session.step(identifier)
                    continue
                default, task = cal.first_paid(session, observation)
                if task is None:
                    raise ValueError("Expected the registered paid shadow at the recorded prefix")
                target = next(a for a in observation["actions"] if a["id"] == default)
                before = cal.world_costs(session, task, session.state, session._mask)
                offers = []
                for available in (a for a in observation["actions"] if a["kind"] == "claim"):
                    cells = method.cells(session, task, available, before)
                    if cells is not None:
                        offers.append((available, cells))
                aliases = {}
                for serial, (offer, cells) in zip(serials, offers, strict=True):
                    registered = archive[serial]
                    if [list(row) for row in cells] != registered["cells"]:
                        raise ValueError("The public query tree no longer matches its reference")
                    aliases[offer["id"]] = serial
                data = dict(group=archive[serials[0]]["group"], release=archive[serials[0]]["release"],
                            index=fixture.index, tariff=tariff, revision=observation["revision"])
                outcome = session.step(identifier)
                if action["kind"] == "claim":
                    follow = outcome["observation"]
                    advance = bench.env.scripted(follow, "adaptive")
                    after = next(a for a in follow["actions"] if a["id"] == advance)
                    # A second claim or a different task would make attribution ambiguous.
                    if (identifier not in aliases or after["kind"] not in ("full", "reconstruct")
                            or action_task(after) != action_task(target)):
                        count["censored"] += 1
                        continue
                    factual = spent(session.step(advance), session.clock)
                    ids, side = [aliases[identifier]], 1
                else:
                    if action["kind"] not in ("full", "reconstruct") or action_task(action) != action_task(target):
                        count["censored"] += 1
                        continue
                    factual = spent(outcome, session.clock)
                    ids, side = list(aliases.values()), 0
                if any(archive[i]["invoice"][side] != factual for i in ids):
                    raise ValueError("Actually observed invoice differs from its paired reference")
                recorded.append(dict(**data, side=side, paid=factual, offers=ids))
                count.update(prefixes=1, claim=side == 1, skip=side == 0, offers=len(ids))
    return dict(prefixes=recorded, counts=count, source=bench.files.sha(prior.PATHS.read_bytes()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    result = prepare()
    if args.record:
        bench.record(OUT, result)
    elif result != bench.files.load(OUT):
        raise ValueError("The single-invoice training stream did not reproduce")
    print(json.dumps(result["counts"], indent=2))
