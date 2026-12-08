"""Run controllers through the interactive financial benchmark and serve JSONL episodes."""

import argparse
from collections import Counter
from dataclasses import dataclass
import json
import sys

import vintage_queue_byproduct_evidence_experiment as parent
import vintage_queue_interactive as env

ROOT, files, record = parent.ROOT, parent.files, parent.record
NAME = "vintage_queue_interactive"
PROTOCOL = parent.PROTOCOL.with_name(f"{NAME}_protocol.json")
SUMMARY = parent.SUMMARY.with_name(f"{NAME}_summary.json")
TRACE = parent.TRACE.with_name(f"{NAME}_traces.json.gz")
SEAL = parent.SEAL.with_name(f"{NAME}_sha256.json")


@dataclass
class Fixture:
    index: int
    scope: tuple
    planner: object
    compiler: object
    exact: object
    tools: object
    fees: dict
    gains: dict
    cfg: dict

    def session(self, contract, tariff, key=None):
        provider = parent.run.Source(self.scope, self.tools, contract["visibility"], contract["delay"])
        return env.Session(self.planner, self.compiler, self.planner.new(tuple(self.fees.values())), self.exact,
                           lambda q: self.fees[tariff].fee(q.delay), provider, self.cfg["budget"],
                           self.cfg["shadow_ticks"], self.cfg["clock"], contract["fee"], key)

    def grade(self, session, tariff, exposed):
        row = parent.parent.summarize(self.planner.pair, self.exact, session.result(), self.gains[tariff], exposed)
        events = session.result()["steps"]
        if any(row[field] for field in ("wrong_signature", "bad_interval", "rejected")):
            raise ValueError(f"Interactive verifier contradicted canonical financial execution at {self.scope}")
        row.update(claim=sum(r["kind"] == "byproduct" for r in events),
                   claim_paid=sum(r["charge"] for r in events if r["kind"] == "byproduct"),
                   invalid=session.invalid, decisions=session.turn)
        return row


def fixtures():
    if parent.hashes() != files.load(parent.SEAL):
        raise ValueError("The registered byproduct benchmark changed")
    cfg = files.load(parent.PROTOCOL)
    data = parent.parent.parent.parent.old.prior
    assets = files.load(data.MANIFEST)
    chain = data.prior
    fees = chain.methods.tariffs_for(cfg)
    sequence = 0
    for name, layout, receiver, market, slots, groups, _ in chain.methods.prior.prior.panel_data(cfg, assets):
        for local, case in enumerate(market):
            if not chain.methods.prior.forecast(case, tuple(fees.values()))[0]:
                continue
            scope = (name, layout, case.day, case.authority)
            pair = chain.new_pair(receiver, slots[local], groups)
            batch = receiver.batches[local]
            exact = chain.methods.prior.make_reader(batch)
            planner = parent.run.joint.Planner(pair, cfg["shadow_ticks"] / cfg["clock"], cfg["binding_price"],
                                               cfg["budget"], "menu", 1, cfg["seed"] + local)
            compiler = parent.parent.anchor.Compiler(pair, cfg["receipt_ticks"], cfg["verification_ticks"],
                                                     {"parity": cfg["relation_ticks"]}, ("parity",))
            phase = int(files.sha(repr(scope).encode())[-1], 16)
            tools = parent.parent.tools_for(batch, scope, parent.parent.placement(pair.slots, "striped4", phase))
            gains = parent.parent.parent.parent.old.run_costs(pair, exact, tuple(fees.values()))
            try:
                yield Fixture(sequence, scope, planner, compiler, exact, tools,
                              fees, dict(zip(fees, gains, strict=True)), cfg)
            finally:
                compiler.close()
                pair.close()
            sequence += 1


def play(session, controller):
    history = []
    observation = session.observe()
    # Every admitted action either refines a finite task or consumes an available quote or claim.
    for _ in range(128):
        if observation["done"]:
            return history
        identifier = controller(observation)
        choice = next(item for item in observation["actions"] if item["id"] == identifier)
        reply = session.step(identifier)
        public_choice = {k: value for k, value in choice.items() if k != "id"}
        history.append(dict(choice=public_choice, receipt=reply["receipt"]))
        observation = reply["observation"]
    raise ValueError("The reference policy did not terminate")


def replay(protocol):
    totals, archive = {}, {}
    for fixture in fixtures():
        exposed = {}
        for condition, contract in protocol["conditions"].items():
            for tariff in fixture.fees:
                rows = archive.setdefault(f"{fixture.index}/{condition}/{tariff}", {})
                for variant in protocol["controllers"]:
                    session = fixture.session(contract, tariff, (fixture.index, condition, tariff, variant))
                    trace = play(session, lambda obs: env.scripted(obs, variant))
                    result = fixture.grade(session, tariff, exposed)
                    totals.setdefault(condition, {}).setdefault(variant, Counter()).update(rows=1, **result)
                    rows[variant] = dict(metrics=result, trace=trace)
        if (fixture.index + 1) % 25 == 0:
            print(f"Replayed {fixture.index + 1} financial jobs", flush=True)
    return totals, archive


def hashes():
    paths = (PROTOCOL, parent.SEAL, ROOT / f"{NAME}.py", ROOT / f"{NAME}_experiment.py", SUMMARY, TRACE)
    return {str(path.relative_to(ROOT)): files.sha(path.read_bytes()) for path in paths}


def serve(session, stdin, stdout, grade=None):
    def send(value):
        print(json.dumps(value), file=stdout, flush=True)

    send({"observation": session.observe()})
    for line in stdin:
        try:
            request = json.loads(line)
            if type(request) is not dict or set(request) != {"id"}:
                raise env.InvalidAction("Expected an object with exactly one action id")
        except (env.InvalidAction, json.JSONDecodeError) as error:
            session.invalid += 1
            send(dict(error=str(error), observation=session.observe()))
            continue
        try:
            reply = session.step(request["id"])
        except env.InvalidAction as error:
            send(dict(error=str(error), observation=session.observe()))
            continue
        if session.done and grade is not None:
            reply["evaluation"] = grade(session)
        send(reply)
        if session.done:
            return
    if grade is not None:
        keep = next(a for a in session.observe()["actions"] if a["kind"] == "keep")
        reply = session.step(keep["id"])
        reply.update(termination="client_eof", evaluation=grade(session))
        send(reply)


def serve_case(index, condition, tariff):
    contract = files.load(PROTOCOL)["conditions"][condition]
    stream = fixtures()
    try:
        for fixture in stream:
            if fixture.index == index:
                serve(fixture.session(contract, tariff), sys.stdin, sys.stdout,
                      lambda session: fixture.grade(session, tariff, {}))
                return
    finally:
        stream.close()
    raise ValueError("Case index is outside the offered cohort")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--record", action="store_true")
    options.add_argument("--serve", type=int, metavar="CASE_INDEX")
    parser.add_argument("--contract", choices=tuple(files.load(PROTOCOL)["conditions"]), default="train")
    parser.add_argument("--tariff", choices=("product", "mixed"), default="product")
    args = parser.parse_args()
    if args.serve is not None:
        serve_case(args.serve, args.contract, args.tariff)
    else:
        if not args.record and hashes() != files.load(SEAL):
            raise ValueError("Registered interactive results changed")
        totals, archive = json.loads(json.dumps(replay(files.load(PROTOCOL))))
        if args.record:
            record(SUMMARY, totals)
            record(TRACE, archive)
            record(SEAL, hashes())
        elif (totals, archive) != (files.load(SUMMARY), files.load(TRACE)):
            raise ValueError("Interactive continuations failed to reproduce")
        print(f"Verified {sum(row['adaptive']['rows'] for row in totals.values())} matched interactive conditions")
