"""Test whether incorrect Flash monitors reduce the teacher cost of learning an exact replacement."""

from collections import Counter
from itertools import combinations

import quantlib_calendar_data as files
import receipt_legacy_data as data
import receipt_legacy_scaling as scaling
import receipt_regular_bench as bench
import receipt_regular_specs as spec

PROTOCOL = spec.PROTOCOL.parent / "regular_learning_protocol.json"
OUT = spec.FROZEN.parent / "receipt_regular_learning_benchmark.json"
ARMS = ("cold", "constant", "flash_witness", "flash_suffixes", "swapped")


def shortlex(words):
    return sorted(words, key=lambda w: (len(w), w))


def separating_suffixes(h):
    reachable = {h.start}
    pending = [h.start]
    while pending:
        for s in h.moves[pending.pop()]:
            if s not in reachable:
                reachable.add(s)
                pending.append(s)
    suffixes = {()}
    for a, b in combinations(sorted(reachable), 2):
        word = spec.witness(
            spec.Automaton(h.moves, h.accepting, a),
            spec.Automaton(h.moves, h.accepting, b),
        )
        if word is not None:
            suffixes.update(word[i:] for i in range(len(word) + 1))
    return suffixes


def encode(h):
    return dict(
        start=h.start,
        accepting=sorted(h.accepting),
        transitions=[list(r) for r in h.moves],
    )


class Teacher:
    def __init__(self, task):
        self.task = task
        self.labels = {}
        self.cost = Counter()
        self.transcript = []

    def membership(self, w):
        if w not in self.labels:
            self.labels[w] = spec.truth(self.task, w)
            self.cost.update(membership_queries=1, membership_symbols=len(w))
            self.transcript.append(
                dict(query="membership", word=w, label=self.labels[w])
            )
        return self.labels[w]

    def equivalent(self, h):
        w = spec.witness(h, spec.reference(self.task))
        self.cost["equivalence_queries"] += 1
        entry = dict(query="equivalence", hypothesis=encode(h), counterexample=w)
        if w is not None:
            self.labels[w] = spec.truth(self.task, w)
            entry["label"] = self.labels[w]
            self.cost["counterexample_symbols"] += len(w)
        self.transcript.append(entry)
        return w


def learn(teacher, prior=None, reuse_suffixes=False):
    prefixes = {()}
    suffixes = {()}

    def add_prefixes(w):
        prefixes.update(w[:i] for i in range(len(w) + 1))

    if prior is not None:
        counterexample = teacher.equivalent(prior)
        if counterexample is None:
            return prior
        add_prefixes(counterexample)
        if reuse_suffixes:
            suffixes.update(separating_suffixes(prior))
    while True:
        experiments = shortlex(suffixes)
        stable = shortlex(prefixes)
        ext = {w + (b,) for w in stable for b in (0, 1)}
        rows = {
            w: tuple(teacher.membership(w + suffix) for suffix in experiments)
            for w in shortlex(prefixes | ext)
        }
        representatives = {}
        for w in stable:
            representatives.setdefault(rows[w], w)
        missing = next(
            (w for w in shortlex(ext) if rows[w] not in representatives), None
        )
        if missing is not None:
            prefixes.add(missing)
            continue
        suffix = None
        for w, rep in ((w, representatives[rows[w]]) for w in stable):
            for b in (0, 1):
                p, q = rows[w + (b,)], rows[rep + (b,)]
                if p != q:
                    suffix = (b,) + experiments[
                        next(
                            i
                            for i, (x, y) in enumerate(zip(p, q, strict=True))
                            if x != y
                        )
                    ]
                    break
            if suffix is not None:
                break
        if suffix is not None:
            if suffix in suffixes:
                raise ValueError("Duplicate separating experiment")
            suffixes.add(suffix)
            continue
        numbers = {row: i for i, row in enumerate(representatives)}
        moves = tuple(
            tuple(numbers[rows[w + (b,)]] for b in (0, 1))
            for w in representatives.values()
        )
        accepting = frozenset(numbers[r] for r in representatives if r[0])
        candidate = spec.Automaton(moves, accepting, numbers[rows[()]])
        counterexample = teacher.equivalent(candidate)
        if counterexample is None:
            return candidate
        oldsize = len(prefixes)
        add_prefixes(counterexample)
        if len(prefixes) == oldsize:
            raise ValueError("A closed, consistent hypothesis did not progress")


def run():
    original = files.load(spec.FROZEN)["programs"]
    trials = {}
    sums = {
        "all": {a: Counter() for a in ARMS},
        "incorrect_initial": {a: Counter() for a in ARMS},
    }
    compiled = {}
    for key, row in original.items():
        task, variant = key.split("/")
        h = spec.parse(row["initial"]["source"])
        priors = dict(
            cold=None,
            constant=spec.Automaton(((0, 0),), frozenset()),
            flash_witness=h,
            flash_suffixes=h,
            swapped=spec.Automaton(
                tuple((b, a) for a, b in h.moves), h.accepting, h.start
            ),
        )
        for arm, prior in priors.items():
            teacher = Teacher(task)
            trained = learn(teacher, prior, arm == "flash_suffixes")
            artifact = encode(trained)
            decoded = spec.parse(artifact)
            if spec.witness(decoded, spec.reference(task)) is not None:
                raise ValueError("Persisted learned monitor is incorrect")
            trials[f"{key}/{arm}"] = dict(
                source=artifact, cost=teacher.cost, transcript=teacher.transcript
            )
            for group in (
                ("all",)
                if row["initial"]["equivalent"]
                else ("all", "incorrect_initial")
            ):
                sums[group][arm].update(teacher.cost)
                sums[group][arm]["trials"] += 1
            if arm == "flash_witness" and variant == "0":
                compiled[task] = decoded
    deployment = {
        g: {v: Counter() for v in scaling.VIEWS}
        for g in files.load(bench.OUT)["migration"]
    }
    schedules_checked = 0
    for ep in data.history({}, (12, 36), (1, 7), (-5000, 0, 2500, 10000)):
        for task, h in compiled.items():
            g = f"{task}/{ep.group}/{len(ep.rows[0])}"
            labels = bench.native(task, ep)
            for v in scaling.VIEWS:
                asked, metrics = bench.receiver(h, ep, v, labels)
                independent, _ = bench.receiver(spec.reference(task), ep, v, labels)
                if asked != independent:
                    raise ValueError(
                        "Learned representation changed a paid release date"
                    )
                schedules_checked += 1
                metrics.pop("max_frontier", None)
                deployment[g][v].update(metrics)
    previous = files.load(bench.OUT)["migration"]
    for g, views in deployment.items():
        for v, metrics in views.items():
            if metrics != {
                k: x for k, x in previous[g][v].items() if k != "max_frontier"
            }:
                raise ValueError(
                    "Active learned replacement changed the exact lookup schedule totals"
                )
    files.save(
        OUT,
        dict(
            trials=trials,
            sums=sums,
            deployment=deployment,
            matched_query_schedules=schedules_checked,
            matched_receiver_cells=sum(map(len, deployment.values())),
            protocol_sha256=files.sha(PROTOCOL.read_bytes()),
            original_sha256=files.sha(spec.FROZEN.read_bytes()),
        ),
    )
    print(
        "Active learning (membership, equivalence queries)",
        {
            g: {
                a: (r["membership_queries"], r["equivalence_queries"])
                for a, r in arms.items()
            }
            for g, arms in sums.items()
        },
        flush=True,
    )


if __name__ == "__main__":
    run()
