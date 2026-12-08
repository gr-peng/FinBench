"""Deterministic thread interleavings over the real frozen QuantStats cache."""

import argparse
from collections import Counter
from contextvars import ContextVar
from dataclasses import dataclass
from threading import Event, Thread
import json

import native_dependency_contracts as study


NATIVE = study.NATIVE
OUTPUT = study.receipts.REPORT.with_name("native_cache_interleaving.json")
STAGES = ("vector", "table")
FRAME_COLUMN = "risk"
SCENARIOS = ("same_epoch", "after_clear", "other_key", "same_label", "evict", "quiet")
WRITE_TIMEOUT = 15


class MeasuredCache(dict):
    """Track successful mutations while the native package owns its cache lock."""

    def __init__(self, *, fence):
        super().__init__()
        self.fence = fence
        self.generation = 0
        self.clock = 0
        self.revisions = {}
        self.mutations = []
        self.start_generation = ContextVar("quantstats_generation", default=None)
        self.read_only = ContextVar("quantstats_read_only", default=False)

    def __setitem__(self, key, result):
        if self.read_only.get():
            return
        start = self.start_generation.get()
        if self.fence and start is not None and start != self.generation:
            self.mutations.append(("rejected_late_publish", start, self.generation))
            return
        super().__setitem__(key, result)
        self.clock += 1
        self.revisions[key] = self.clock
        self.mutations.append(("publish", start, self.generation))

    def __delitem__(self, key):
        super().__delitem__(key)
        self.clock += 1
        self.revisions[key] = self.clock
        self.mutations.append(("evict", self.generation))

    def clear(self):
        super().clear()
        self.clock += 1
        self.generation += 1
        self.revisions.clear()
        self.mutations.append(("clear", self.generation))

    def version(self, key):
        return self.generation, self.revisions.get(key, 0)


@dataclass(frozen=True)
class Target:
    stage: str
    rows: tuple
    request: dict
    key: str


def request(shape, *, scale=1, column=FRAME_COLUMN):
    return NATIVE.DEFAULT | {"shape": shape, "scale": scale, "column": column}


def target_keys(package, rows):
    # Capture the installed key function as it is called by volatility, including defaults.
    utility = package.utils
    original = utility._generate_cache_key
    observed = []

    def observe(*args, **kwargs):
        key = original(*args, **kwargs)
        observed.append(key)
        return key

    utility._generate_cache_key = observe
    try:
        targets = {}
        for stage in STAGES:
            start = len(observed)
            plan = request(stage)
            NATIVE.native_call(package, "volatility", rows, plan)
            seen = set(observed[start:])
            if len(seen) != 1 or None in seen:
                raise ValueError("Expected exactly one resident key for each volatility target")
            key, = seen
            targets[stage] = Target(stage, rows, plan, key)
        return targets
    finally:
        utility._generate_cache_key = original


def owner(value):
    if value is None:
        return "empty"
    if isinstance(value, NATIVE.pd.Series):
        return "vector"
    if tuple(value.columns) == (FRAME_COLUMN,):
        return "table"
    return "other_table"


def eligibility(target, cache):
    kind = owner(cache.get(target.key))
    return kind in ("empty", target.stage)


def audited(package, cache, target):
    flag = cache.read_only.set(True)
    try:
        actual = NATIVE.native_call(package, "volatility", target.rows, target.request)
    finally:
        cache.read_only.reset(flag)
    expected = NATIVE.reference("volatility", target.rows, {"target": target.request})
    verdict = NATIVE.equal(actual, expected)
    if verdict != eligibility(target, cache):
        raise ValueError("Native output disagrees with the registered slot semantics")
    return verdict


def status_ticket(scope, stage, version, outcome):
    body = ("cache-stage-at-version/v1", scope, stage, version, outcome)
    return body, study.receipts.r.sign(study.receipts.KEY, body)


def checked(scope, stage, proof):
    raw, signature = proof
    version, outcome = study.receipts.r.verify(study.receipts.KEY, (tuple(raw), signature),
                                                "cache-stage-at-version/v1", scope, stage)
    return tuple(version), outcome


def cache_state(cache, targets):
    return dict(versions=tuple(cache.version(targets[s].key) for s in STAGES),
                eligibility=tuple(eligibility(targets[s], cache) for s in STAGES))


def run_case(package, rows, targets, scope, scenario, *, fenced=False, transaction=None):
    utilities = package.utils
    old_cache = utilities._PREPARE_RETURNS_CACHE
    old_trim = utilities._clear_cache_if_full
    cache = MeasuredCache(fence=fenced)
    utilities._PREPARE_RETURNS_CACHE = cache
    pending, resume = Event(), Event()
    failures = []
    parked = ContextVar("quantstats_pause_at_publish", default=False)

    def pause():
        if parked.get():
            pending.set()
            if not resume.wait(WRITE_TIMEOUT):
                raise RuntimeError("The scheduled native write did not resume")
        old_trim()

    def native_write(plan, *, pause_before_publish=False):
        with utilities._cache_lock:
            start = cache.generation
        flag = parked.set(pause_before_publish)
        generation = cache.start_generation.set(start)
        try:
            return NATIVE.native_call(package, "volatility", rows, plan)
        finally:
            cache.start_generation.reset(generation)
            parked.reset(flag)

    def worker():
        try:
            plan = request("vector", scale=2 if scenario == "other_key" else 1)
            if scenario == "same_label":
                plan = request("table")
            native_write(plan, pause_before_publish=True)
        except BaseException as error:
            failures.append(error)
            pending.set()

    def read(stage):
        target = targets[stage]
        with utilities._cache_lock:
            before = cache.version(target.key)
        value = audited(package, cache, target)
        with utilities._cache_lock:
            after = cache.version(target.key)
        if before != after:
            raise ValueError("A changing slot cannot certify an audited result")
        return status_ticket(scope, stage, after, value)

    producer = None
    utilities._clear_cache_if_full = pause
    try:
        if scenario not in ("quiet", "evict", "early_vector_steady", "early_vector_then_evict"):
            producer = Thread(target=worker, name="native-quantstats-writer", daemon=True)
            producer.start()
            if not pending.wait(WRITE_TIMEOUT) or failures:
                raise RuntimeError("Expected a real native miss before publication") from (failures[0] if failures else None)
        if scenario == "after_clear":
            with utilities._cache_lock:
                cache.clear()
        if scenario in ("early_vector_steady", "early_vector_then_evict"):
            native_write(request("vector"))
        elif scenario != "empty_then_write":
            native_write(request("table"))
        earlier_table = read("table")
        with utilities._cache_lock:
            initial_commit = tuple(cache.version(targets[s].key) for s in STAGES)
            initial_owners = tuple(owner(cache.get(targets[s].key)) for s in STAGES)
            initial_clock = cache.clock
            initiation = None if transaction is None else transaction.prepare(cache_state(cache, targets))
        resume.set()
        if producer is not None:
            producer.join(WRITE_TIMEOUT)
            if producer.is_alive() or failures:
                raise RuntimeError("The pinned software write did not finish") from (failures[0] if failures else None)
        if scenario in ("evict", "early_vector_then_evict"):
            with utilities._cache_lock:
                if targets["table"].key in cache:
                    del cache[targets["table"].key]
        recent_vector = read("vector")
        with utilities._cache_lock:
            finalized = None if transaction is None else transaction.commit(initiation, cache_state(cache, targets))
            latest = tuple(cache.version(targets[s].key) for s in STAGES)
            latest_owners = tuple(owner(cache.get(targets[s].key)) for s in STAGES)
            changed = cache.clock != initial_clock
        current_table = read("table")
        true_pair = checked(scope, "vector", recent_vector)[1], checked(scope, "table", current_table)[1]
        old = checked(scope, "table", earlier_table)
        new = checked(scope, "vector", recent_vector)
        if old[0][0] != new[0][0]:
            raise ValueError("The two signed reads were meant to share an epoch")
        return dict(
            scenario=scenario, fenced=fenced, earlier_table=earlier_table, recent_vector=recent_vector,
            final_table=current_table, initial_commit=initial_commit, latest_commit=latest,
            initial_owners=initial_owners, latest_owners=latest_owners, stamp_changed=changed,
            current_pair=true_pair, naive_pair=(new[1], old[1]), keys_overlap=targets["table"].key == targets["vector"].key,
            mutation_kinds=cache.mutations,
            **({"settlement": finalized} if transaction is not None else {}),
        )
    finally:
        resume.set()
        if producer is not None and producer.is_alive():
            producer.join(WRITE_TIMEOUT)
        if producer is not None and producer.is_alive():
            raise RuntimeError("Cannot detach an unfinished native cache worker")
        utilities._PREPARE_RETURNS_CACHE = old_cache
        utilities._clear_cache_if_full = old_trim


def trials():
    sources = {name: levels for name, levels in study.corpus().items() if name not in study.DEV}
    for version in NATIVE.VERSIONS:
        with NATIVE.upstream(version) as package:
            for name, levels in sources.items():
                rows = tuple(NATIVE.returns(levels))
                targets = target_keys(package, rows)
                for scenario in SCENARIOS:
                    for fenced in (False, True):
                        if fenced and scenario not in ("after_clear", "same_epoch"):
                            continue
                        scope = study.receipts.r.commitment((name, version, scenario, fenced))
                        yield version, name, scope, run_case(package, rows, targets, scope, scenario, fenced=fenced)


def evaluate():
    counters = Counter()
    by_slice = {}
    examples = {}
    for version, name, scope, row in trials():
        native = all(row["current_pair"])
        naive = all(row["naive_pair"])
        mismatch = naive != native
        expired = row["latest_commit"][1] != row["initial_commit"][1]
        scenario, fenced = row["scenario"], row["fenced"]
        total = by_slice.setdefault(f"{version}/{scenario}/{int(fenced)}", Counter())
        updates = dict(checks=1, false_approval=naive and not native, false_denial=native and not naive,
                       same_epoch_conflicts=mismatch,
                       cross_generation_publishes=sum(event[0] == "publish" and event[1] != event[2]
                                                      for event in row["mutation_kinds"]),
                       relevant_token_changes=expired, global_changes=row["stamp_changed"])
        for t in (counters, total):
            t.update(updates)
        key = version, scenario, fenced
        examples.setdefault(key, dict(source=name, scope=scope, **row))
    return study.canonical(dict(totals=counters, by_slice=by_slice,
                                examples={"/".join(map(str, args)): v for args, v in examples.items()}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    result = evaluate()
    if args.record:
        study.receipts.save(OUTPUT, result)
    elif result != study.receipts.load(OUTPUT):
        raise ValueError("Native cache interleavings changed")
    print(json.dumps({"totals": result["totals"], "by_slice": result["by_slice"]}))
