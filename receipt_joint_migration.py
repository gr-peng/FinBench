"""Learn a shared alert program from source reads while maintaining individually hidden old records."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from itertools import product

import quantlib_calendar_data as files
import receipt_financial_recurrence as reducers
import receipt_financial_regeneration as regeneration
import receipt_format_transfer as transfer
import receipt_legacy_corporate as corporate
import receipt_legacy_data as data
import receipt_legacy_scaling as scaling
import receipt_order_graph as graph
import receipt_regular_bench as bench
import receipt_regular_specs as spec

PROTOCOL = spec.PROTOCOL.parent / "joint_migration_protocol.json"
OUT = spec.FROZEN.parent / "receipt_joint_migration_benchmark.json"
SHARING = ("record_only", "legacy_seeds", "all_feedback")


@lru_cache(maxsize=8192)
def matching(n, touched, old):
    return sum(1 << m for m in range(1 << n) if m & touched == old)


@lru_cache(maxsize=128)
def counts(n, high):
    return sum(1 << m for m in range(1 << n) if m.bit_count() == high)


@lru_cache(maxsize=512)
def accepted(n, machine):
    return sum(1 << m for m in range(1 << n) if machine.flag(graph.bits(m, n)))


def update(words, n, touched, old, new):
    possible = words & matching(n, touched, old)
    delta = new - old
    return possible << delta if delta >= 0 else possible >> -delta


def choices(words, yes):
    return int(bool(words & ~yes)) | (int(bool(words & yes)) << 1)


def panel(task, frozen):
    machines, provenance = [], []
    for key, r in sorted(frozen.items()):
        if key.split("/")[0] != task:
            continue
        form, source = r["form"], r["source"]
        arm = key.split("/")[-1]
        if (
            not isinstance(source, dict)
            or form not in transfer.ARMS[:3]
            or (arm in transfer.ARMS[:3] and arm != form)
        ):
            continue
        try:
            h = (
                reducers.compile_reducer(source)
                if form == "reducer"
                else regeneration.compile_source(form, source)
            )
        except ValueError:
            continue
        idx = next(
            (i for i, other in enumerate(machines) if spec.witness(h, other) is None),
            len(machines),
        )
        if idx == len(machines):
            machines.append(h)
            provenance.append([])
        provenance[idx].append(key)
    return machines, provenance


@dataclass(frozen=True)
class Event:
    record: int
    step: int
    width: int
    seed_count: int | None
    change: tuple
    label: bool


def events(episodes, labels):
    dates = defaultdict(list)
    for r, (ep, flags) in enumerate(zip(episodes, labels, strict=True)):
        n = len(ep.rows[0])
        dates[ep.releases[0]].append(
            Event(r, 0, n, ep.mask(ep.rows[0]).bit_count(), (), flags[0])
        )
        for t, (date, change, label) in enumerate(
            zip(ep.releases[1:], ep.changes(), flags[1:], strict=True), 1
        ):
            dates[date].append(Event(r, t, n, None, change[:3], label))
    return sorted(dates.items())


def simulate(
    tape, machines, sharing, view, watch=None, *, historical_reads=None, cutoff=None
):
    if (historical_reads is None) != (cutoff is None):
        raise ValueError(
            "A historical receipt ledger and its cutoff must be supplied together"
        )
    active = set(range(len(machines)))
    records = {}
    verified = {}
    bought = defaultdict(list)
    reads = {}
    direct = {}
    prior_refutations = {}
    stats = Counter(queries=0, lookup=0, wrong=0, empty_lookups=0, crossings=0, flips=0)
    last_truth = {}
    for stamp, batch in tape:
        pending = {}
        for event in batch:
            r, t, n = event.record, event.step, event.width

            def exclude(i, reason):
                if sharing == "all_feedback" or (
                    sharing == "legacy_seeds" and reason == "legacy_seed"
                ):
                    pending.setdefault(
                        i, dict(date=stamp, record=r, step=t, reason=reason)
                    )

            if t == 0:
                # A seed's label is attested independently of every candidate.
                possible = counts(n, event.seed_count)
                records[r] = {}
                for i in sorted(active):
                    yes = accepted(n, machines[i])
                    words = possible & (yes if event.label else ~yes)
                    if words:
                        records[r][i] = words
                    else:
                        exclude(i, "legacy_seed")
                verified[r] = event.label
                last_truth[r] = event.label
                continue
            touched, old, new = event.change
            crossing = old ^ new
            if view == "crossings_only":
                touched, old, new = crossing, old & crossing, new & crossing
            if crossing:
                verified[r] = None
            next_words, vote = {}, {}
            possible_flags = 0
            for i, words in records[r].items():
                if i not in active:
                    continue
                following = update(words, n, touched, old, new)
                if following:
                    next_words[i] = following
                    vote[i] = choices(following, accepted(n, machines[i]))
                    possible_flags |= vote[i]
                else:
                    exclude(i, "public_edit")
            # The evaluator label is unavailable up to this decision.
            answer = verified[r]
            if answer is None and possible_flags in (1, 2):
                answer = possible_flags == 2
            key = (r, t)
            prefix = cutoff is not None and stamp <= cutoff
            buy = key in historical_reads if prefix else answer is None
            if buy:
                if not prefix:
                    reads[key] = dict(date=stamp, before=tuple(bought[r]), votes=vote)
                    stats.update(lookup=1, empty_lookups=not possible_flags)
                bought[r].append(t)
                answer = verified[r] = event.label
                for i in list(next_words):
                    yes = accepted(n, machines[i])
                    next_words[i] &= yes if answer else ~yes
                    if not next_words[i]:
                        del next_words[i]
                        exclude(i, "paid_flag")
            elif not prefix and watch is not None and key in watch:
                opposite = 1 if answer else 2
                evidence = {
                    i: prior_refutations[i]
                    for i, local_vote in watch[key]["votes"].items()
                    if local_vote & opposite
                    and i in prior_refutations
                    and prior_refutations[i]["record"] != r
                    and prior_refutations[i]["date"] < stamp
                }
                if evidence and tuple(bought[r]) == watch[key]["before"]:
                    direct[key] = dict(date=stamp, answer=answer, excluded=evidence)
            records[r] = next_words
            if not prefix:
                stats.update(
                    queries=1,
                    wrong=answer != event.label,
                    crossings=bool(crossing),
                    flips=last_truth[r] != event.label,
                )
            last_truth[r] = event.label
        # All records on one date face the same cross-record information.
        active.difference_update(pending)
        prior_refutations.update(pending)
    return stats, reads, direct, prior_refutations


def audit():
    n = 3
    checked = 0
    for touched in range(1 << n):
        sides = [m for m in range(1 << n) if m & ~touched == 0]
        for old, new in product(sides, repeat=2):
            for words in range(1 << (1 << n)):
                manual = {
                    ((m & ~touched) | new)
                    for m in range(1 << n)
                    if words & (1 << m) and m & touched == old
                }
                if update(words, n, touched, old, new) != sum(1 << m for m in manual):
                    raise ValueError("Bitset update differs from enumeration")
                checked += 1
    return checked


def describe(witnesses, episodes):
    if not witnesses:
        return None
    (r, t), row = min(witnesses.items(), key=lambda v: (v[1]["date"], v[0]))

    def record(i):
        ep = episodes[i]
        return dict(key=ep.key, threshold_ppm=ep.threshold)

    return dict(
        record=record(r),
        step=t,
        date=row["date"],
        answer=row["answer"],
        excluded={
            i: {**ev, "record": record(ev["record"])}
            for i, ev in row["excluded"].items()
        },
    )


def run():
    checked = audit()
    frozen = files.load(transfer.FROZEN)["models"]
    groups = {
        "corporate": list(corporate.windows({})),
        "production": list(data.history({}, groups=("production",))),
    }
    scores, coverage, group_sizes = {}, {}, {}
    for group, episodes in groups.items():
        group_sizes[group] = dict(
            records=len(episodes),
            issuers=sorted({ep.group for ep in episodes}),
            updates=sum(len(ep.rows) - 1 for ep in episodes),
        )
        for task in transfer.TASKS:
            models, origins = panel(task, frozen)
            target = transfer.reference(task)
            present = any(spec.witness(h, target) is None for h in models)
            coverage[task] = dict(
                strict_submissions=sum(map(len, origins)),
                behaviors=len(models),
                contains_truth=present,
                provenance=origins,
            )
            augmented = models if present else [*models, target]
            labels = [bench.native(task, ep, transfer.truth) for ep in episodes]
            tape = events(episodes, labels)
            for view in scaling.VIEWS:
                gold, purchases, _, _ = simulate(tape, [target], "record_only", view)
                reference_reads = {
                    (r, t)
                    for r, (ep, y) in enumerate(zip(episodes, labels, strict=True))
                    for t in bench.receiver(target, ep, view, y)[0]
                }
                if gold["wrong"] or set(purchases) != reference_reads:
                    raise ValueError(
                        "Single-program operational reads differ from independent temporal DP"
                    )
                prefix = f"{group}/{task}/{view}"
                scores[f"{prefix}/known"] = dict(stats=gold)
                for kind, machines in (("natural", models), ("realizable", augmented)):
                    baseline_reads = None
                    for scope in SHARING:
                        row, reads, witness, refuted = simulate(
                            tape, machines, scope, view, baseline_reads
                        )
                        if kind == "realizable" and row["wrong"]:
                            raise ValueError(
                                "Shared monitoring lost a realizable target"
                            )
                        if baseline_reads is None:
                            baseline_reads = reads
                        scores[f"{prefix}/{kind}/{scope}"] = dict(
                            stats=row,
                            reads_avoided=len(baseline_reads.keys() - reads.keys()),
                            reads_added=len(reads.keys() - baseline_reads.keys()),
                            witnessed_cross_record_savings=len(witness),
                            first_witness=describe(witness, episodes),
                            globally_eliminated=len(refuted),
                            refutation_reasons=Counter(
                                ev["reason"] for ev in refuted.values()
                            ),
                        )
    files.save(
        OUT,
        dict(
            protocol_sha256=files.sha(PROTOCOL.read_bytes()),
            proposals_sha256=files.sha(transfer.FROZEN.read_bytes()),
            audited_word_sets=checked,
            streams=group_sizes,
            pools=coverage,
            results=scores,
        ),
    )
    print("Joint program and record migration", group_sizes, checked, flush=True)


if __name__ == "__main__":
    run()
