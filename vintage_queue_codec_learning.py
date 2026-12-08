"""Induce a receipt decoder from scoped dual-read audits."""

from dataclasses import dataclass, replace

from vintage_active_action_evidence import MATCH, NO, YES
import vintage_queue_receipt_reconstruction as recon

FACTORS = ("constant", "risk", "cached")
PROGRAMS = tuple(range(1 << len(FACTORS)))
LEGACY = 0


@dataclass(frozen=True)
class Site:
    job: int
    field: int


@dataclass(frozen=True)
class Audit:
    edition: tuple
    site: Site
    wire: int
    canonical: int


def features(slot, field):
    return 1 | (int(bool(slot.task.risk[field])) << 1) | (int(bool(slot.task.cached[field])) << 2)


def flip(value):
    return {NO: YES, YES: NO, MATCH: MATCH}[value]


def invert(program, context):
    if program == "conjunction":
        return context & 6 == 6
    return (program & context).bit_count() % 2 == 1


def convert(program, context, value):
    return flip(value) if invert(program, context) else value


def prepare_snapshot(batch, slots, regime):
    return replace(batch, worlds=tuple(tuple(convert(regime, features(slot, i), value)
                                            for i, value in enumerate(row))
                                      for slot, row in zip(slots, batch.worlds, strict=True)))


class Registry:
    def __init__(self, candidates=PROGRAMS):
        self.candidates = tuple(candidates)
        self.edition = None
        self.audits = {}

    def open(self, edition):
        if self.edition != edition:
            self.edition = edition
            self.candidates = PROGRAMS
            self.audits.clear()

    def observe(self, reply, edition, site, context):
        if not isinstance(reply, Audit) or (reply.edition, reply.site) != (edition, site):
            raise ValueError("Dual read is not bound to the requested edition and field")
        if reply.wire not in (MATCH, NO, YES) or reply.canonical not in (MATCH, NO, YES):
            raise ValueError("Dual read returned an unsupported category")
        contradicted = any(convert(p, context, reply.wire) != reply.canonical for p in self.candidates)
        self.candidates = tuple(p for p in self.candidates if convert(p, context, reply.wire) == reply.canonical)
        # Matching uses no stale-label semantics, so it establishes no sign mapping.
        if reply.wire != MATCH:
            self.audits[context] = reply
        return contradicted


def offers(slots, programs, previous=(), challenge=False):
    seen = set()
    for job, slot in enumerate(slots):
        for i in range(len(slot.task.cached)):
            context = features(slot, i)
            votes = sum(invert(p, context) for p in programs)
            if context in seen or context in previous or (not challenge and votes in (0, len(programs))):
                continue
            seen.add(context)
            # If a dual read is stale, either sign provides the same binary split.
            balance = min(votes, len(programs) - votes)
            yield Site(job, i), context, balance


def authorization(slots, programs, points=None, whole=False):
    if points is not None:
        return {ctx: proof.wire != proof.canonical for ctx, proof in points.items()}
    if whole and len(programs) != 1:
        return {}
    result = {}
    for slot in slots:
        for field in range(len(slot.task.cached)):
            ctx = features(slot, field)
            decoded = {invert(p, ctx) for p in programs}
            if len(decoded) == 1:
                result[ctx] = next(iter(decoded))
    return result


class DecodedCompiler(recon.Compiler):
    def __init__(self, pair, fees, context_signs):
        super().__init__(pair, fees)
        self.queries = tuple(tuple(q for q in queries if q.tool == "stamp" or features(slot, q.field) in context_signs)
                             for slot, queries in zip(pair.slots, self.queries, strict=True))


def bound_receipt(batch, slots, context_signs, scope):
    def read(job, query):
        value = batch.worlds[job][query.field]
        if query.tool == "quote":
            context = features(slots[job], query.field)
            if context not in context_signs:
                raise ValueError("An exact receipt was not authorized by the live decoder")
            value = flip(value) if context_signs[context] else value
        return recon.Reply(scope, job, query, recon.observation(value, query.tool))
    return read


def singleton_slot_count(slots, context_signs):
    return sum(features(slot, i) in context_signs for slot in slots for i in range(len(slot.task.cached)))


def published_program(mask):
    if type(mask) is not list or len(set(mask)) != len(mask) or any(x not in FACTORS for x in mask):
        raise ValueError("Use a list of distinct approved XOR features")
    return sum(1 << FACTORS.index(x) for x in mask)
