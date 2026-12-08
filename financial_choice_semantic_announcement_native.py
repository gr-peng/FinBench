"""Replay timestamped tool release announcements against live signed execution."""

import argparse
import json
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

from financial_choice_client import Wire
from financial_choice_route_transfer import save_or_check
from financial_choice_rpc_experiment import ROOT
from financial_choice_semantic_proof_archive_native import execute
from financial_choice_semantic_proof_history_model import public as public_terms
from financial_choice_semantic_proof_history_model import public_obligations
from financial_choice_semantic_proof_history_native import matches_public_scope, panel, payload, target
from financial_choice_semantic_tree_native import Trial
from financial_choice_supplier import DIALECTS, provision
from finch_release_revalidation import encoding

OUT = ROOT / "financial_choice_semantic_announcement_native.json"
UTILITY = OUT.with_name(f"{OUT.stem}_utility.json")
PRESSURE = OUT.with_name(f"{OUT.stem}_pressure.json")
LIMITS = {"count": 4, "bytes": 2600, "policy": "match", "forward": True}
CAPACITY = 6
MODES = ("fresh", "fifo", "always", "pooled", "source", "recent")
PROFILES = ("clean", "missing", "late", "mixed", "drift")


@dataclass(frozen=True)
class Contract:
    cash: int
    horizon: int
    probes: dict
    offers: tuple
    aliases: dict
    terms: dict

    @classmethod
    def published(cls, trial, aliases):
        return cls(trial.cash, trial.horizon, trial.probes, trial.offers, aliases, public_terms(trial, aliases))

    @cached_property
    def signature(self):
        canonical = {public: original for original, public in self.aliases.items()}
        supplies = sorted((kind, sorted(canonical[role] for role in roles), cost)
                          for _, kind, roles, cost in self.offers)
        return encoding((self.terms, supplies))


@dataclass(frozen=True)
class Notice:
    workflow: str
    source: str
    arrives: int
    effective: int
    contract: Contract


@dataclass(frozen=True)
class Version:
    workflow: str
    release: int
    trial: Trial
    contract: Contract


@dataclass(frozen=True)
class Entry:
    workflow: str
    proof: list
    contract: Contract

    def matches(self, contract):
        return supports(self.proof[0][2], self.contract, contract)


def supports(scope, previous, current):
    return (public_obligations(previous.terms, current.terms)
            and matches_public_scope(scope, previous.aliases, current, current.aliases))


@dataclass
class Evidence:
    successes: int = 0
    observations: int = 0

    def add(self, success):
        self.observations += 1
        self.successes += int(success)


class Announcements:
    """Only deliveries already received can inform a retention decision."""

    def __init__(self):
        self.pending = {}
        self.feedback = defaultdict(Evidence)
        self.pooled = Evidence()
        self.recent = defaultdict(lambda: deque(maxlen=4))
        self.witnesses = {}
        self.utility = defaultdict(Evidence)

    def receive(self, now, batch):
        for message in batch:
            if message.arrives != now:
                raise ValueError("An announcement was delivered at a different time")
            if now < message.effective:
                self.pending[message.effective] = message

    def observe(self, now, workflow, contract):
        message = self.pending.pop(now, None)
        if message is None:
            return None
        if message.workflow != workflow:
            raise ValueError("An announcement identified a different workflow")
        correct = message.contract.signature == contract.signature
        self.feedback[message.source].add(correct)
        self.pooled.add(correct)
        self.recent[message.source].append(correct)
        witness = self.witnesses.pop(now, None)
        if witness is not None:
            scope, previous = witness
            self.utility[message.source].add(supports(scope, previous, contract))
        return message.source, correct

    def weight(self, mode, source):
        if mode in ("fifo", "fresh"):
            return 0
        if mode == "always":
            return 1
        if mode == "pooled":
            evidence = self.pooled
        elif mode == "utility":
            evidence = self.utility[source]
        elif mode == "recent":
            outcomes = self.recent[source]
            evidence = Evidence(sum(outcomes), len(outcomes))
        else:
            evidence = self.feedback[source]
        # Uniform Beta prior. Positive weight requires a better-than-even record.
        return max(0, (2 * evidence.successes - evidence.observations) / (evidence.observations + 2))


def schedule(cohort):
    """Build disjoint synthetic and filing-derived workloads with recurring releases."""
    catalogue = list(panel())
    if cohort == "mixed":
        chosen = [(name, trial) for name, family, trial in catalogue if family == "synthetic"][1::4][:4]
        orders = ((0, 1, 2, 3, 4, 5, 6, 7, 1, 3, 5, 2),
                  (0, 2, 1, 4, 3, 7, 5, 6, 2, 7, 1, 3))
    else:
        chosen = [(name, trial) for name, family, trial in catalogue if family == "filings"][:4]
        orders = ((0, 4, 1, 3, 5, 2, 6, 7, 3, 1, 5, 2),
                  (1, 3, 2, 4, 1, 5, 7, 0, 5, 1, 6, 2))
    variants = {}
    for workflow, trial in chosen:
        variants[workflow] = []
        for index in range(8):
            updated, roles = target(trial, index, mixed=True)
            variants[workflow].append((updated, Contract.published(updated, roles)))
    events = []
    for release in range(len(orders[0])):
        for w, (workflow, _) in enumerate(chosen):
            index = orders[w % len(orders)][release]
            trial, contract = variants[workflow][index]
            events.append(Version(workflow, release, trial, contract))
    return events, variants


def feed(events, variants, profile):
    rng = Random("financial-release-announcement-v1")
    arrivals, metrics = defaultdict(list), Counter()
    for step, event in enumerate(events):
        if not event.release:
            continue
        channel = (step + event.release) % 2
        source = f"channel-{channel + 1}"
        lead = 1 if profile == "short" else min(8, step)
        wrong = False
        if profile == "missing" and rng.randrange(2) == 0:
            metrics["missing"] += 1
            continue
        if profile == "late" and rng.randrange(2) == 0:
            lead = -2
        if profile in ("mixed", "drift"):
            reliable = channel == int(profile == "drift" and step >= len(events) // 2)
            wrong = rng.randrange(8) < (1 if reliable else 7)
        expected = event.contract
        if wrong:
            alternatives = [contract for _, contract in variants[event.workflow] if contract.signature != expected.signature]
            if alternatives:
                expected = rng.choice(alternatives)
        message = Notice(event.workflow, source, step - lead, step, expected)
        arrivals[message.arrives].append(message)
        metrics["scheduled"] += 1
        metrics["delivered"] += int(message.arrives < len(events))
        metrics["on_time"] += int(lead > 0)
        metrics["incorrect"] += int(expected.signature != event.contract.signature)
    return arrivals, metrics


def retain(entries, newest, board, mode, capacity, diagnostics=None):
    if any(entry.proof == newest.proof for entry in entries):
        return
    entries.append(newest)
    if len(entries) <= capacity:
        return
    loss = Counter()
    announced_unique = set()
    for notice in board.pending.values():
        weight = board.weight(mode, notice.source)
        if weight or mode == "utility" or diagnostics is not None:
            support = [i for i, entry in enumerate(entries)
                       if entry.workflow == notice.workflow and entry.matches(notice.contract)]
            if len(support) == 1:
                index, = support
                loss[index] += weight
                announced_unique.add(index)
                if mode == "utility":
                    entry = entries[index]
                    board.witnesses.setdefault(notice.effective, (entry.proof[0][2], entry.contract))
    # Eviction can lose coverage only where this receipt is the sole advertised witness.
    if diagnostics is not None:
        diagnostics.update(evictions=1, all_entries_announced=int(len(announced_unique) == len(entries)),
                           all_entries_weighted=int(all(loss[index] > 0 for index in range(len(entries)))))
    entries.pop(min(range(len(entries)), key=lambda index: (loss[index], index)))


def play(root, order, events, arrivals, capacity, modes, *, diagnostics=False):
    key = provision(root)
    board = Announcements()
    archive = {mode: [] for mode in modes if mode != "fresh"}
    eviction = {mode: Counter() for mode in archive} if diagnostics else {}
    totals, stage_totals, feedback, trace = defaultdict(Counter), defaultdict(Counter), Counter(), []
    step = 0
    group_width = len({event.workflow for event in events})
    for start in range(0, len(events), group_width):
        release = events[start].release
        dialect = order[release % len(order)]
        with Wire(root, f"announcement-{release}-{dialect}", dialect, key, response_timeout=60) as wire:
            for event in events[start:start + group_width]:
                board.receive(step, arrivals.get(step, ()))
                outcomes = {}
                issued = {}
                rotation = step % len(modes)
                metrics = {}
                for mode in (*modes[rotation:], *modes[:rotation]):
                    entries = archive.get(mode, ())
                    eligible = [entry for entry in reversed(entries) if entry.workflow == event.workflow]
                    ranked = sorted(eligible, key=lambda entry: not entry.matches(event.contract))
                    submitted = payload(((entry.proof, entry.contract.aliases) for entry in ranked),
                                        event.contract.aliases, LIMITS) if mode != "fresh" else None
                    proof, effect, result = execute(wire, f"{step}-{event.workflow}-{mode}", event.trial, transport=True,
                                                    dominance=True, proof_history=LIMITS, semantic_history=submitted)
                    outcomes[mode] = effect, result["fee"]
                    if mode != "fresh":
                        issued[mode] = Entry(event.workflow, proof, event.contract)
                    if release:
                        row = {"cases": 1, "reused": int(result["proof_reuse"] == "reused"),
                               "planning": result["planning_runs"], "checked": result.get("archive_checked", 0),
                               "settled": result["settled"], "fee": result["fee"],
                               "request_bytes": len(encoding(submitted)) if submitted is not None else 0}
                        totals[mode].update(row)
                        stage = "first" if step < len(events) // 2 else "second"
                        stage_totals[stage, mode].update(row)
                        metrics[mode] = row
                if any(outcome != outcomes["fresh"] for outcome in outcomes.values()):
                    raise ValueError(f"An announcement altered the signed effect or bill at step {step}")
                marks = board.observe(step, event.workflow, event.contract)
                if marks is not None:
                    source, correct = marks
                    feedback[source, "correct" if correct else "incorrect"] += 1
                for mode, entry in issued.items():
                    retain(archive[mode], entry, board, mode, capacity, eviction.get(mode))
                trace.append({"step": step, "workflow": event.workflow, "release": release, "feedback": marks,
                              "weights": {f"{mode}/{source}": board.weight(mode, source)
                                          for source in ("channel-1", "channel-2")
                                          for mode in ("pooled", "source", "recent", "utility") if mode in modes},
                              "results": metrics})
                step += 1
    report = {"summary": totals, "phases": {stage: {mode: stage_totals[stage, mode] for mode in modes}
                                          for stage in ("first", "second")},
              "calibration": {source: {label: feedback[source, label] for label in ("correct", "incorrect")}
                              for source in ("channel-1", "channel-2")}, "trace": trace}
    if "utility" in modes:
        report["decision_feedback"] = {source: {"compatible": evidence.successes, "observed": evidence.observations}
                                       for source, evidence in board.utility.items()}
    if diagnostics:
        report["eviction"] = eviction
    return report


def replay(cohort, profile, capacity, modes=MODES, *, diagnostics=False):
    events, variants = schedule(cohort)
    deliveries, metrics = feed(events, variants, profile)
    dialects = tuple(DIALECTS)
    with TemporaryDirectory(prefix="signed-release-forecast-") as scratch, ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(play, Path(scratch) / order[0], order, events, deliveries, capacity, modes,
                                diagnostics=diagnostics)
                   for order in (dialects, dialects[::-1])]
        first, second = [future.result() for future in futures]
    if first != second:
        raise ValueError("Announcement replay depended on the initial tool interface")
    return {"capacity": capacity, "workflows": sorted(variants), "announcements": metrics, **first}


def run(cohorts, profiles, capacity, modes=MODES):
    settings = [(cohort, profile) for cohort in cohorts for profile in profiles]
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = {f"{cohort}/{profile}": pool.submit(replay, cohort, profile, capacity, modes) for cohort, profile in settings}
        return {label: future.result() for label, future in jobs.items()}


def pressure():
    modes = ("fresh", "fifo", "always", "source", "utility")
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = {f"filings/{profile}-{size}": pool.submit(replay, "filings", profile, size, modes, diagnostics=True)
                for size in (2, CAPACITY) for profile in ("mixed", "drift")}
        return {label: future.result() for label, future in jobs.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    experiment = parser.add_mutually_exclusive_group()
    experiment.add_argument("--utility", action="store_true")
    experiment.add_argument("--pressure", action="store_true")
    parser.add_argument("--cohort", choices=("mixed", "filings"))
    parser.add_argument("--profile", choices=(*PROFILES, "short"))
    parser.add_argument("--capacity", type=int, default=CAPACITY)
    args = parser.parse_args()
    if args.capacity < 1:
        parser.error("The archive capacity must be positive")
    if args.record and (args.cohort or args.profile or args.capacity != CAPACITY):
        parser.error("Only the complete paired replay is frozen")
    if args.pressure:
        if args.cohort or args.profile or args.capacity != CAPACITY:
            parser.error("The eviction pressure replay uses both preselected capacities and profiles")
        report = pressure()
        save_or_check(PRESSURE, report, args.record)
        print(json.dumps({label: {"eviction": data["eviction"], "outcomes": {
            mode: (row["reused"], row["planning"]) for mode, row in data["summary"].items()
        }} for label, data in report.items()}))
        raise SystemExit
    profiles = ("mixed", "drift", "short") if args.utility else PROFILES
    modes = ("fresh", "fifo", "always", "source", "utility") if args.utility else MODES
    report = run((args.cohort,) if args.cohort else ("mixed", "filings"),
                 (args.profile,) if args.profile else profiles, args.capacity, modes)
    if not args.cohort and not args.profile and args.capacity == CAPACITY:
        save_or_check(UTILITY if args.utility else OUT, report, args.record)
    print(json.dumps({label: {"announcements": data["announcements"], "calibration": data["calibration"],
                             "outcomes": {mode: (row["reused"], row["planning"]) for mode, row in data["summary"].items()}}
                      for label, data in report.items()}))
