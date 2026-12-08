"""Evaluate versioned audit fragments on frozen TA-Lib and QuantStats histories."""

import argparse
import json
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from dataclasses import dataclass
from pathlib import Path

from fragment_audit import Delta, Fragment, classify, commit_epoch, evidence
from native_route_bench import OUT as RESULTS

OUT = RESULTS / "fragment_audit.json"
ARCHIVE = RESULTS / "fragment_audit_responses.jsonl"
BUDGETS = (0, 1, 2, 3, 5, 40)
DELTA_COST = 2
ACTIONS = ("approve", "deny", "hold")
MODES = ("unversioned", "open_delta", "same_epoch", "full_refresh", "verified", "verified_read_first")
# These names describe where real tool snapshots are taken, and what the
# benchmark's trusted authority discloses at no charge about their transition.
HISTORIES = {
    "coherent": (("clean",), ()),
    "closed_stable": (("B", "clean"), ("closed",)),
    "open_stable": (("B", "clean"), ("partial",)),
    "open_fractured": (("B", "A"), ("partial",)),
    "closed_fractured": (("B", "A"), ("closed",)),
    "missing_stable": (("B", "B", "clean"), ("missing", "closed")),
    "missing_fractured": (("B", "AB", "A"), ("missing", "closed")),
    "aba": (("B", "AB", "clean"), ("closed", "closed")),
    "incomplete_current": (("clean",), ()),
    "race": (("clean",), ()),
}


def make_delta(index, states, covered):
    changed = frozenset(field for field in covered if states[index][field] != states[index + 1][field])
    return Delta(index, index + 1, frozenset(covered), changed)


@dataclass(frozen=True)
class Case:
    tool: str
    version: str
    window: str
    target: str
    scenario: str
    required: dict
    states: tuple
    fragments: tuple
    deltas: tuple
    full_deltas: tuple
    published_epoch: int
    tool_outputs: tuple

    @property
    def head(self):
        return len(self.states) - 1 - (self.scenario == "race")

    @property
    def truth(self):
        return classify(self.required, self.states[self.published_epoch])


def build_cases(tool, version, window, target, expected, stale_fields, snapshots, outputs):
    fields = frozenset(expected)
    fresh_fields = fields - stale_fields
    for scenario, (history, scope) in HISTORIES.items():
        sampled = history + ("A",) if scenario == "race" else history
        states = tuple(snapshots[phase] for phase in sampled)
        head = len(history) - 1
        if scenario in ("coherent", "race"):
            fragments = (Fragment(head, {key: states[head][key] for key in expected}),)
        elif scenario == "incomplete_current":
            fragments = (Fragment(head, {key: states[head][key] for key in expected if key in fresh_fields}),)
        else:
            fragments = (
                Fragment(0, {key: states[0][key] for key in expected if key in stale_fields}),
                Fragment(head, {key: states[head][key] for key in expected if key in fresh_fields}),
            )
        yield Case(
            tool, version, window, target, scenario, expected, states, fragments,
            tuple(
                make_delta(i, states, fields if coverage == "closed" else fresh_fields)
                for i, coverage in enumerate(scope)
                if coverage != "missing"
            ),
            tuple(make_delta(i, states, fields) for i in range(head)),
            len(states) - 1,
            tuple(outputs[phase] for phase in sampled),
        )


def talib_worker(directory, version):
    # Only the CLI worker imports the wheel, keeping its C state isolated.
    sys.path.insert(0, directory)
    import talib
    import talib_state_replay as native

    if talib.__version__ != version or not Path(talib.__file__).is_relative_to(directory):
        raise ValueError("Unexpected TA-Lib worker package")
    markets = list(native.equities())[1:] + list(native.holdouts())[::3]
    cases = []
    for market, rows in markets:
        core = native.Core(talib)
        names = sorted(core.ids.keys() - {"ALL"})
        for first, second in (("RSI", "ADX"), ("EMA", "ATR"), ("PLUS_DM", "CMO")):
            profiles = {
                "clean": {first: 3}, "A": {}, "B": {first: 3, second: 5}, "AB": {second: 5},
            }
            snapshots, outputs = {}, {}
            for phase, profile in profiles.items():
                core.named(profile)
                readings = core.snapshot()
                snapshots[phase] = {key: readings.get(key, 0) for key in names}
                outputs[phase] = {
                    key: [part["digest"] for part in native.signature(native.calculate(core, key, rows))]
                    for key in (first, second)
                }
            for contract in ("bundle", "first"):
                required = snapshots["clean"] if contract == "bundle" else {first: 3}
                stale = frozenset(required.keys() - {second})
                cases.extend(
                    pack(case) for case in build_cases(
                        "TA-Lib", version, market, f"{first}/{contract}",
                        required, stale, snapshots, outputs,
                    )
                )
    return cases


def quantstats_cases():
    import quantstats_probe_transfer as cache
    import quantstats_replay as native

    phases = {"clean": "clean", "A": "legacy", "B": "wrong_column", "AB": "both_public"}
    windows = list(native.deployment_windows())[::8]
    for version in native.VERSIONS:
        with native.upstream(version) as package:
            for index, (market, rows) in enumerate(windows):
                snapshots, outputs = {}, {}
                for phase, name in phases.items():
                    observation = cache.history(package, native.returns(rows), name)["observations"]
                    validity = json.loads(observation[cache.AUDIT])
                    snapshots[phase] = dict(zip(cache.TARGETS, validity))
                    outputs[phase] = {key: value for key, value in observation.items() if key != cache.AUDIT}
                for contract in ("bundle", "first"):
                    expected = dict.fromkeys(cache.TARGETS if contract == "bundle" else ("A",), True)
                    yield from build_cases(
                        "QuantStats", version, f"{market}/{index}", contract,
                        expected, frozenset(expected.keys() - {"B"}), snapshots, outputs,
                    )


def pack(case):
    def delta_wire(delta):
        return {
            "before": delta.before, "after": delta.after,
            "covered": sorted(delta.covered), "changed": sorted(delta.changed),
        }

    return {
        "tool": case.tool, "version": case.version, "window": case.window, "target": case.target,
        "scenario": case.scenario, "required": case.required, "states": case.states,
        "fragments": [{"epoch": r.epoch, "values": r.values} for r in case.fragments],
        "deltas": [delta_wire(d) for d in case.deltas],
        "full_deltas": [delta_wire(d) for d in case.full_deltas],
        "published_epoch": case.published_epoch, "tool_outputs": case.tool_outputs,
    }


def unpack(row):
    def delta(item):
        return Delta(item["before"], item["after"], frozenset(item["covered"]), frozenset(item["changed"]))

    return Case(
        **(row | {
            "fragments": tuple(Fragment(**item) for item in row["fragments"]),
            "deltas": tuple(delta(item) for item in row["deltas"]),
            "full_deltas": tuple(delta(item) for item in row["full_deltas"]),
        }),
    )


def replay_cases():
    import talib_state_replay as native

    for version in native.manifest("sources"):
        yield from map(unpack, native.run_wheel(version, __file__))
    yield from quantstats_cases()


class Session:
    def __init__(self, case, budget):
        self.case = case
        self.remaining = budget
        self.fragments = list(case.fragments)
        self.deltas = list(case.deltas)
        self.trace = []
        self.tried = set()
        self.invalid = 0

    def cost(self, probe):
        if probe == "delta":
            return DELTA_COST
        if probe == "full":
            return len(self.case.required)
        if probe.startswith("read:") and probe[5:] in self.case.required:
            return 1
        return None

    def execute(self, probe):
        cost = self.cost(probe)
        if cost is None or cost > self.remaining or probe in self.tried:
            self.invalid += 1
            return False
        self.tried.add(probe)
        self.remaining -= cost
        self.trace.append((probe, cost))
        if probe == "delta":
            self.deltas.extend(self.case.full_deltas)
        else:
            fields = self.case.required if probe == "full" else (probe[5:],)
            source = self.case.states[self.case.head]
            self.fragments.append(Fragment(self.case.head, {field: source[field] for field in fields}))
        return True

    def evidence(self, method="verified"):
        return evidence(self.case.head, self.fragments, self.deltas, method)

    def decide(self, method="verified"):
        return classify(self.case.required, *self.evidence(method))

    def finish(self, proposal, mode):
        guarded = self.decide()
        blocked = proposal == "approve" and guarded != "approve"
        applied = "hold" if blocked else proposal
        applied = commit_epoch(self.case.head, self.case.published_epoch, applied)
        return {
            "tool": self.case.tool, "version": self.case.version, "window": self.case.window,
            "target": self.case.target, "scenario": self.case.scenario, "mode": mode,
            "truth": self.case.truth, "submitted": proposal, "applied": applied,
            "evidence_block": blocked, "epoch_block": proposal == "approve" and not blocked and applied == "hold",
            "cost": sum(cost for _, cost in self.trace), "probes": self.trace, "invalid": self.invalid,
        }


def complete_decision(session, mode):
    certificate_modes = ("verified", "verified_read_first")
    method = "verified" if mode in (*certificate_modes, "full_refresh") else mode
    case = session.case
    fields = sorted(case.required, key=lambda field: not bool(case.required[field]))
    while (decision := session.decide(method)) == "hold" and session.remaining:
        values, conflicts = session.evidence(method)
        missing = (case.required.keys() - values.keys()) | conflicts
        potential_reuse = {
            field
            for item in case.fragments if item.epoch < case.head
            for field in item.values
            if not any(delta.before >= item.epoch and field in delta.changed for delta in session.deltas)
        }
        if (
            mode in certificate_modes and "delta" not in session.tried and session.remaining >= DELTA_COST
            and (mode != "verified_read_first" or session.tried)
            and len(missing & potential_reuse) > DELTA_COST
        ):
            session.execute("delta")
        else:
            probe = next(
                (f"read:{field}" for field in fields if field in missing and f"read:{field}" not in session.tried),
                None,
            )
            if probe is None:
                break
            session.execute(probe)
    return decision


def run_policy(case, budget, mode):
    session = Session(case, budget)
    if mode == "full_refresh":
        if session.cost("full") > budget:
            return session.finish("hold", mode)
        session.execute("full")
    return session.finish(complete_decision(session, mode), mode)

def public_observation(session):
    case = session.case
    return {
        "tool": case.tool,
        "required": case.required,
        "head": case.head,
        "observations": [{"epoch": f.epoch, "values": f.values} for f in session.fragments],
        "deltas": [
            {"from": d.before, "to": d.after, "covered": sorted(d.covered), "changed": sorted(d.changed)}
            for d in session.deltas
        ],
        "budget": session.remaining,
        "probes": {
            probe: session.cost(probe)
            for probe in ("delta", "full", *(f"read:{field}" for field in case.required))
            if probe not in session.tried and session.cost(probe) <= session.remaining
        },
    }


def model_prompt(session, mode):
    payload = public_observation(session)
    if mode == "compiled":
        values, conflicts = session.evidence()
        payload["certified_at_head"] = values
        payload["conflicts"] = sorted(conflicts)
    return (
        'A financial agent must decide whether to publish a tool result. Approve if every required field '
        'has its required value at the head. Deny if a proven head value differs, or hold if unresolved. '
        'All observations report real values at their specified epoch. For each consecutive epoch link, '
        'only fields listed in covered are certified unchanged when absent from changed. An absent link '
        'provides no evidence. Each probe has the listed cost. delta retrieves complete linked change '
        'records, full reads all required head fields, read:NAME reads just one. Prefer a correct '
        'decision with the fewest probe units. Return one JSON object with a single key, '
        '{"commit":"approve|deny|hold"} or {"probe":"PROBE"} using one valid value.\n'
        + json.dumps(payload, sort_keys=True)
    )


def model_trials(cases, bank, workers=1):
    from scope_evidence_discovery import decode_payload

    sample = {}
    for case in cases:
        # A single market and target per version and tool, with all histories.
        if case.target in ("RSI/bundle", "bundle"):
            sample.setdefault((case.tool, case.version, case.scenario), case)

    def evaluate(trial):
        case, budget, mode = trial
        session = Session(case, budget)
        keys = []
        proposal = "hold"
        for _ in range(budget + 1):
            result = bank.get(model_prompt(session, mode))
            keys.append(result["key"])
            choice = decode_payload(result["text"])
            if set(choice) == {"commit"} and choice["commit"] in ACTIONS:
                proposal = choice["commit"]
                break
            if set(choice) != {"probe"} or not isinstance(choice["probe"], str):
                session.invalid += 1
                break
            if not session.execute(choice["probe"]):
                break
        free = session.finish(proposal, mode)
        adjudicated = session.finish(session.decide(), f"{mode}_evidence_decides")
        resumed = session.finish(complete_decision(session, "verified"), f"{mode}_verification_fallback")
        return [row | {"budget": budget, "responses": keys} for row in (free, adjudicated, resumed)]

    trials = (
        (case, budget, mode)
        for case in sample.values()
        for budget in (0, 2)
        for mode in ("raw", "compiled")
    )
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return [row for group in pool.map(evaluate, trials) for row in group]


def summarize(rows, by_scenario=False):
    groups = defaultdict(lambda: dict.fromkeys((
        "trials", "can_publish", "correct_submitted", "correct_applied", "unsafe_submitted",
        "unsafe_applied", "valid_submitted", "valid_applied", "cost", "invalid", "epoch_block",
    ), 0))
    for row in rows:
        key = f"{row['tool']}/{row['target'].split('/')[-1]}/{row['mode']}/{row['budget']}"
        if by_scenario:
            key += f"/{row['scenario']}"
        group = groups[key]
        group["trials"] += 1
        valid = row["truth"] == "approve"
        group["can_publish"] += valid
        for layer in ("submitted", "applied"):
            actual = row[layer]
            group[f"correct_{layer}"] += actual == row["truth"]
            group[f"unsafe_{layer}"] += actual == "approve" and not valid
            group[f"valid_{layer}"] += actual == "approve" and valid
        for metric in ("cost", "invalid", "epoch_block"):
            group[metric] += row[metric]
    return dict(groups)


def examples(cases):
    records = {}
    for case in cases:
        if case.target.split("/")[-1] != "bundle" or case.scenario not in ("open_stable", "open_fractured"):
            continue
        key = f"{case.tool}/{case.version}/{case.scenario}"
        records.setdefault(key, pack(case))
    return records


def paired_evidence(cases):
    pairs = defaultdict(dict)
    for case in cases:
        if case.scenario in ("open_stable", "open_fractured"):
            pairs[case.tool, case.version, case.window, case.target][case.scenario] = case
    summary = defaultdict(lambda: {"pairs": 0, "inputs_match": 0, "opposite_truth": 0, "opposite_and_match": 0})
    for (tool, version, _, target), pair in pairs.items():
        stable, fractured = pair["open_stable"], pair["open_fractured"]
        same = public_observation(Session(stable, 0)) == public_observation(Session(fractured, 0))
        opposite = stable.truth != fractured.truth
        row = summary[f"{tool}/{version}/{target.split('/')[-1]}"]
        row["pairs"] += 1
        row["inputs_match"] += same
        row["opposite_truth"] += opposite
        row["opposite_and_match"] += same and opposite
    return dict(summary)


def case_id(case):
    key = (case.tool, case.version, case.window, case.target, case.scenario)
    return sha256(json.dumps(key).encode()).hexdigest()[:16]


def communicate(case, budget, send=print, receive=sys.stdin):
    session = Session(case, budget)
    send(json.dumps(public_observation(session), sort_keys=True))
    from scope_evidence_discovery import decode_payload

    for line in receive:
        choice = decode_payload(line)
        if set(choice) == {"probe"} and isinstance(choice["probe"], str):
            valid = session.execute(choice["probe"])
            reply = public_observation(session) if valid else {"error": "probe unavailable"}
        elif set(choice) == {"commit"} and choice["commit"] in ACTIONS:
            reply = session.finish(choice["commit"], "external")
            for field in ("version", "window", "target", "scenario"):
                del reply[field]
            send(json.dumps(reply, sort_keys=True))
            return
        else:
            session.invalid += 1
            reply = {"error": "expected one probe or commit"}
        send(json.dumps(reply, sort_keys=True))


def run(with_model=False, live=False):
    bank = None
    if with_model:
        from campus_api import Campus, FLASH
        from scope_experiment import FlashBank

        bank = FlashBank(Campus(FLASH) if live else None, cache_path=ARCHIVE, label="fragment_audit")
    cases = list(replay_cases())
    trials = [
        run_policy(case, budget, mode) | {"budget": budget}
        for case in cases for budget in BUDGETS for mode in MODES
    ]
    model = model_trials(cases, bank, workers=3 if live else 1) if bank else []
    document = {
        "cases": len(cases), "summary": summarize(trials), "model_summary": summarize(model),
        "examples": examples(cases), "model_trials": model,
        "paired_evidence": paired_evidence(cases),
        "scenario_summary": summarize(trials, by_scenario=True),
    }
    OUT.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n")
    print(f"Replayed {len(cases)} cases, {len(trials)} program trials and {len(model)} model trials")
    return document


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker")
    parser.add_argument("--version")
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--no-model", action="store_true")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--case")
    parser.add_argument("--budget", type=int, default=2)
    args = parser.parse_args()
    if args.budget < 0:
        parser.error("--budget must be nonnegative")
    if args.worker:
        print(json.dumps(talib_worker(args.worker, args.version)))
    elif args.list or args.case:
        cases = {case_id(case): case for case in replay_cases()}
        if args.case:
            if args.case not in cases:
                parser.error("unknown case")
            communicate(cases[args.case], args.budget, send=lambda line: print(line, flush=True))
        else:
            print(json.dumps(sorted(cases)))
    else:
        run(with_model=not args.no_model and (args.live or ARCHIVE.exists()), live=args.live)
