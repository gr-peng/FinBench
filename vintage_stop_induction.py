"""Induce stopping rules from an executable caller on tiny histories and refit after counterexamples."""

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations, product
import random

import vintage_probe as bench

FEATURES = ("g", "q", "eq", "right", "diff", "lo", "hi", "n")
CAP = 12


@dataclass(frozen=True)
class Example:
    gap: int
    cutoff: int
    known: int
    differences: int
    label: object

    @property
    def public(self):
        return bench.state(self.gap, self.cutoff, self.known, self.differences, 20)


@lru_cache(maxsize=None)
def examples(g, q, one=False):
    # The teacher only executes the caller on fully specified histories.
    groups = {}
    for w in range(1 << g):
        value = bench.oracle_by_transitions(w, g, q)
        for subset in range(1 << (g - 1)):
            known = 1 | (subset << 1) | (1 << g)
            obs = w & known
            if one and w != obs:
                continue
            groups.setdefault((known, obs), set()).add(value)
    return tuple(Example(g, q, k, d, next(iter(v)) if len(v) == 1 else None)
                 for (k, d), v in sorted(groups.items()))


def rows(gaps, alert, one=False):
    return [case for g in gaps for q in (range(1, g + 1) if alert else (0,))
            for case in examples(g, q, one)]


def val(s, term):
    return s[term] if isinstance(term, str) else term


def termstr(v):
    return ":" + v if isinstance(v, str) else str(v)


def shifted(v, offset):
    return termstr(v) + (f"{offset:+d}" if offset else "")


@dataclass(frozen=True)
class Atom:
    a: object
    op: str
    b: object
    offset: int

    def __call__(self, s):
        a, b = val(s, self.a), val(s, self.b) + self.offset
        return a == b if self.op == "=" else a < b

    def sql(self):
        return termstr(self.a) + self.op + shifted(self.b, self.offset)


@dataclass(frozen=True)
class Emit:
    base: int
    feature: object = 0

    def __call__(self, s):
        return self.base + val(s, self.feature)

    def sql(self):
        return str(self.base) + ("+" + termstr(self.feature) if self.feature else "")


@dataclass(frozen=True)
class Rule:
    condition: tuple
    emit: Emit

    def __call__(self, s):
        if all(a(s) for a in self.condition):
            return self.emit(s)
        return None

    def sql(self):
        cond = " AND ".join(a.sql() for a in self.condition) or "1"
        return "WHEN " + cond + " THEN " + self.emit.sql()


def rank(text):
    return len(text), text


def condition_rank(atoms):
    text = " AND ".join(a.sql() for a in atoms)
    return len(atoms), *rank(text)


def fit(cases, alert):
    public = [r.public for r in cases]
    all_mask = (1 << len(cases)) - 1
    atomic = {}
    terms = (*FEATURES, -1, 0, 1)
    for a, b, off, op in product(terms, terms, (-1, 0, 1), ("=", "<")):
        if a == b or not (isinstance(a, str) or isinstance(b, str)):
            continue
        atom = Atom(a, op, b, off)
        mask = sum(1 << j for j, s in enumerate(public) if atom(s))
        if mask in (0, all_mask):
            continue
        if mask not in atomic or rank(atom.sql()) < rank(atomic[mask].sql()):
            atomic[mask] = atom
    conditions = {all_mask: (), **{m: (a,) for m, a in atomic.items()}}
    for (m1, a1), (m2, a2) in combinations(atomic.items(), 2):
        mask = m1 & m2
        if not mask or mask in atomic:
            continue
        conjunction = tuple(sorted((a1, a2), key=lambda a: a.sql()))
        if mask not in conditions or condition_rank(conjunction) < condition_rank(conditions[mask]):
            conditions[mask] = conjunction
    answers = ((Emit(300), Emit(301)) if alert else
               (Emit(0), *(Emit(100 + offset, f) for f in FEATURES for offset in (-1, 0, 1))))
    admitted = {}
    terminal = sum(1 << j for j, c in enumerate(cases) if c.label is not None)
    for emit in answers:
        good = sum(1 << j for j, (case, s) in enumerate(zip(cases, public))
                   if case.label is not None and emit(s) == case.label)
        for mask, cond in conditions.items():
            if mask & ~good:
                continue
            rule = Rule(cond, emit)
            order = (len(cond), *rank(rule.sql()))
            if mask not in admitted or order < admitted[mask][0]:
                admitted[mask] = order, rule
    selected = []
    uncovered = terminal
    while uncovered:
        active = [(-(mask & uncovered).bit_count(), order, mask, rule)
                  for mask, (order, rule) in admitted.items() if mask & uncovered]
        if not active:
            break
        _, _, mask, rule = min(active, key=lambda t: t[:3])
        selected.append(rule)
        uncovered &= ~mask
    return selected, uncovered.bit_count()


def answer(rules, state):
    for rule in rules:
        result = rule(state)
        if result is not None:
            return result
    return None


def repair(alert):
    initial = rows((1, 2), alert)
    pool = rows((3, 4), alert)
    train = list(initial)
    used, history = set(), []
    for step in range(CAP + 1):
        rules, missed = fit(train, alert)
        errors = [x for x in pool if answer(rules, x.public) != x.label]
        witness = next((r for r in errors if r not in used), None)
        record = dict(step=step, train=len(train), uncovered_training=missed, dev_disagreements=len(errors))
        history.append(record)
        if witness is None or step == CAP:
            break
        record["reveal"] = dict(g=witness.gap, q=witness.cutoff, known=witness.known,
                                different=witness.differences, label=witness.label)
        train.append(witness)
        used.add(witness)
    random_rows = random.Random(20261202 + int(alert)).sample(pool, len(used))
    random_rules, _ = fit(initial + random_rows, alert)
    return rules, random_rules, history


def action(rules, s):
    result = answer(rules[bool(s["kind"])], s)
    if result is not None:
        return result
    probe = s["lo"] if s["kind"] else s["hi"]
    return probe or bench.FULL


def held_state_metrics(rules, gaps):
    counts = Counter()
    for alert in (False, True):
        for g in gaps:
            for q in (range(1, g + 1) if alert else (0,)):
                for case in examples(g, q):
                    actual = answer(rules[alert], case.public)
                    counts["states"] += 1
                    counts["unknown_true"] += case.label is None
                    counts["overclaim"] += actual is not None and case.label is None
                    counts["wrong_on_determined"] += actual is not None and case.label is not None and actual != case.label
                    counts["missed_stop"] += actual is None and case.label is not None
    return counts
