"""Compile evidence from an archived version into constraints on a changed publication window."""

from collections import defaultdict
from functools import lru_cache
from itertools import product

import vintage_regime_migration as legacy
import vintage_regime_monitor as monitor

ALL = 7
LABELS = {mask: tuple(monitor.labels(mask)) for mask in range(1, ALL + 1)}


def projected(label, alphabet):
    return int(label != 0) if alphabet == 2 else label


def output(word, alphabet, q):
    return monitor.actual(tuple(projected(x, alphabet) for x in word), q)


@lru_cache(maxsize=65536)
def support(old, current, suspect, old_answer, alphabet, cutoff):
    """A state tracks both previous symbols, the old count and a bitset of new counts."""
    if len(old) > len(current):
        raise ValueError("The old range must be a prefix of the request")
    prior = {(None, None, 0): 1}
    for i, mask in enumerate(current):
        new_labels = LABELS[mask]
        if i >= len(old):
            relation = tuple((None, b) for b in new_labels)
        elif suspect & (1 << i):
            relation = tuple(product(LABELS[old[i]], new_labels))
        else:
            relation = tuple((x, x) for x in LABELS.get(old[i] & mask, ()))
        updated = defaultdict(int)
        for (last_archive, last_current, count), possibilities in prior.items():
            for archive, now in relation:
                changed_old = i > 0 and archive is not None and ((archive == 0) != (last_archive == 0))
                old_n = count + changed_old
                if old_answer is not None and old_n > old_answer:
                    continue
                changed_new = i > 0 and projected(last_current, alphabet) != projected(now, alphabet)
                updated[archive, now, old_n] |= possibilities << changed_new
        prior = updated
    results = 0
    for (_, _, old_n), counts in prior.items():
        if old_answer is None or old_n == old_answer:
            results |= counts
    return legacy.project_mask(results, cutoff)


@lru_cache(maxsize=32768)
def archive_summary(word, fee):
    total, purchased, _, _ = legacy.legacy(word, 0, fee)
    bit = int(any(word[i] != word[0] for i in purchased))
    return total, purchased, bit


@lru_cache(maxsize=256)
def old_words(left, right, gap, answer, fee, bit):
    """The bit implies a set of old histories. Reconstruct legacy probe choices for each."""
    result = []
    for inside in product(range(3), repeat=gap - 1):
        word = (left, *inside, right)
        count, _, saved = archive_summary(word, fee)
        if count == answer and saved == bit:
            result.append(word)
    return tuple(result)


@lru_cache(maxsize=32768)
def bit_support(words, current, suspect, alphabet, cutoff):
    result = 0
    for past in words:
        # An old word already encodes its proof. Couple only matching release positions.
        allowed = tuple(m if i >= len(past) or suspect & (1 << i) else m & (1 << past[i])
                        for i, m in enumerate(current))
        if all(allowed):
            result |= support((), allowed, 0, None, alphabet, cutoff)
    return result


def release_cache(old_word, fee, layout):
    total, purchased, bit = archive_summary(old_word, fee)
    retained = (0, *purchased, len(old_word) - 1) if layout == "cells" else (0, len(old_word) - 1)
    domains = tuple(1 << x if i in retained else ALL for i, x in enumerate(old_word))
    words = old_words(old_word[0], old_word[-1], len(old_word) - 1, total, fee, bit) if layout == "bit" else ()
    return total, domains, words, retained


@lru_cache(maxsize=65536)
def play(old_word, current_word, suspect, alphabet, q, fee, method, layout):
    """Price current point acquisitions; the receipt and connector contract come from the caller."""
    expected = output(current_word, alphabet, q)
    old_answer, archived, candidates, retained = release_cache(old_word, fee, layout)
    true_stale = old_answer != output(current_word[:len(archived)], 2, 0)
    cell_stale = any(old_word[i] != current_word[i] for i in retained)

    def answer(now, exact=False):
        uncertain = suspect
        if method == "cold":
            return support((), now, 0, None, alphabet, q)
        if method == "discard" and uncertain:
            domains = tuple(m & archived[i] if i < len(archived) and not uncertain & (1 << i) else m
                            for i, m in enumerate(now))
            return support((), domains, 0, None, alphabet, q) if all(domains) else 0
        if method == "ignore" and not exact:
            uncertain = 0
        if layout == "bit":
            return bit_support(candidates, now, uncertain, alphabet, q)
        return support(archived, now, uncertain, old_answer, alphabet, q)

    domains = (1 << current_word[0], *((ALL,) * (len(current_word) - 2)), 1 << current_word[-1])
    if method not in ("cold", "full"):
        domains = tuple(m & archived[i] if i < len(archived) and not suspect & (1 << i) else m
                        for i, m in enumerate(domains))
        if not all(domains):
            raise ValueError("Certified equal archive cells disagreed")
    full = method == "full"
    paid = 0
    invalid = wrong = unsupported = False
    possible = answer(domains) if not full else 0
    initial = possible.bit_count()
    while not full:
        if possible == 0:
            invalid = True
            full = True
            break
        if possible.bit_count() == 1:
            result = possible.bit_length() - 1
            wrong = result != expected
            unsupported = answer(domains, exact=True) != possible
            break
        if method not in ("cold", "ignore"):
            if not possible & (1 << expected):
                raise ValueError("Sound connector omitted the correct answer")
        unknown = [i for i, mask in enumerate(domains) if mask == ALL]
        if len(unknown) > fee:
            full = True
            break
        shape = tuple(monitor.UNKNOWN if m == ALL else m.bit_length() - 1 for m in domains)
        i = monitor.middle(shape, unknown)
        domains = domains[:i] + (1 << current_word[i],) + domains[i + 1:]
        possible = answer(domains)
        paid += 1
    return dict(requests=1, stale_answer=int(true_stale), stale_cells=int(cell_stale),
                wrong=int(wrong), unsupported=int(unsupported), invalid=int(invalid),
                point=paid, full=int(full), cost=paid + full * fee,
                initial_ambiguous=int(initial > 1), immediate=int(paid == 0 and not full))


def exact_by_enumeration(old, current, suspect, old_answer, alphabet, q):
    result = set()
    for older in product(*(LABELS[m] for m in old)):
        if output(older, 2, 0) != old_answer:
            continue
        for newer in product(*(LABELS[m] for m in current)):
            if all(suspect & (1 << i) or x == newer[i] for i, x in enumerate(older)):
                result.add(output(newer, alphabet, q))
    return result


def verify():
    """Check every coupling mask and every observable label restriction in two tiny clocks."""
    cases = 0
    masks = (1, 2, 4, 7)
    for size, new_size in ((2, 2), (2, 3), (3, 3)):
        for old, new in product(product(masks, repeat=size), product(masks, repeat=new_size)):
            for suspect, old_answer in product(range(1 << size), range(size)):
                for alphabet, q in ((2, 0), (3, 0), (3, 2)):
                    actual = support(old, new, suspect, old_answer, alphabet, q)
                    if set(monitor.labels(actual)) != exact_by_enumeration(old, new, suspect, old_answer, alphabet, q):
                        raise ValueError("Paired transition relation disagrees with enumeration")
                    cases += 1
    return cases
