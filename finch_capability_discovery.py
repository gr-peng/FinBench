"""Learn negative support from operations when no capability directory is trusted."""

from collections import Counter
from fractions import Fraction
from functools import lru_cache
from itertools import groupby

import finch_effect_rules as receipts


OK = "OK"
TEMPORARY = {"error": "gateway:timeout"}
KEY = b"finch-fixture-live-operation-evidence-v1"


def status(value):
    if value == TEMPORARY:
        return None
    return "!" + value["error"] if receipts.failed(value) else OK


class DiagnosticPlan:
    """An exact finite-horizon policy that can postpone tests to a required reply."""

    def __init__(self, signatures, demands, priors, price, probe_price, *, minimax=False, direct=False):
        self.signatures, self.demands, self.priors = signatures, tuple(demands), priors
        self.price, self.probe_price, self.minimax, self.direct = price, probe_price, minimax, direct
        self.families = tuple(next(iter(signatures.values())))
        self.optimum = lru_cache(None)(self._optimum)

    def partition(self, worlds, tested):
        def code(world):
            return tuple(self.signatures[world][family] for family in tested)

        return tuple(tuple(group) for _, group in groupby(sorted(worlds, key=code), key=code))

    def negative(self, worlds, family):
        evidence = {self.signatures[world][family] for world in worlds}
        if len(evidence) == 1 and OK not in evidence:
            return next(iter(evidence))
        return None

    def skip(self, worlds, index):
        return bool(worlds) and all(self.negative(worlds, family) is not None for family in self.demands[index])

    def updated(self, proved, families, world):
        if not self.direct:
            return ()
        negative = {f for f in families if self.signatures[world][f] != OK}
        return tuple(sorted(set(proved) | negative))

    def outcome_cost(self, branches, index, left, proved, families):
        futures = [self.optimum(index, branch, left, self.updated(proved, families, branch[0]))[0]
                   for branch in branches]
        if self.minimax:
            return max(futures)
        weights = [sum(self.priors[w] for w in branch) for branch in branches]
        return sum(w * cost for w, cost in zip(weights, futures, strict=True)) / sum(weights)

    def _optimum(self, index, worlds, left, proved=()):
        if index == len(self.demands):
            return Fraction(0), "done"
        group = self.demands[index]
        settled = set(group) <= set(proved) if self.direct else self.skip(worlds, index)
        if settled:
            return self.optimum(index + 1, worlds, left, proved)[0], "reuse"
        branch = self.partition(worlds, group)
        best = self.price + self.outcome_cost(branch, index + 1, left, proved, group), "bundle"
        if left:
            for family in self.families:
                probe = (family,)
                branch = self.partition(worlds, probe)
                if len(branch) < 2 and self.updated(proved, probe, worlds[0]) == proved:
                    continue
                cost = self.probe_price + self.outcome_cost(branch, index, left - 1, proved, probe)
                if cost < best[0]:
                    best = cost, family
        return best

    def eager(self, worlds):
        weights = {world: self.priors[world] for world in worlds}
        choices = [(sum(sum(weights[w] for w in group) ** 2 for group in branches), family)
                   for family in self.families if len(branches := self.partition(worlds, (family,))) > 1]
        return min(choices)[1] if choices else "bundle"


class Provider:
    """Replay the measured operation tables and meter signed point probes and bundles."""

    def __init__(self, name, signatures, demands, worlds, values, prices, *, registered=None, pin=True, timeout=False):
        self.name, self.signatures = name, signatures
        self.registered = signatures if registered is None else registered
        self.demands, self.worlds = demands, worlds
        self.values, self.prices, self.pin, self.timeout = values, prices, pin, timeout
        self.attempts, self.billed = Counter(), Counter()
        self.serial = 0

    def open(self):
        registry = receipts.commitment(self.registered) if self.pin is True else None
        body = ("scope", self.name, self.pin, len(self.demands), registry)
        return body, receipts.sign(KEY, body)

    def request(self, index, kind, families):
        if not 0 <= index < len(self.demands) or kind not in ("probe", "bundle"):
            raise ValueError("The requested operation is outside the active workflow")
        if (kind == "bundle" and families != self.demands[index]
                or kind == "probe" and (len(families) != 1 or families[0] not in self.signatures[self.worlds[index]])):
            raise ValueError("The requested receipt does not match an advertised quote")
        scope = index, kind, families
        self.attempts[scope] += 1
        self.billed[kind] += self.prices[kind]
        self.serial += 1
        retryable = self.timeout and index == 0 and self.attempts[scope] == 1
        if retryable:
            answers = tuple(TEMPORARY.copy() for _ in families)
            effects = tuple(None for _ in families)
        else:
            world = self.worlds[index]
            answers = tuple(self.values[world][index][family] for family in families) if kind == "bundle" else ()
            effects = tuple(self.signatures[world][family] for family in families)
        evidence = ("receipt", self.name, index, kind, families, self.serial, effects, answers)
        return evidence, receipts.sign(KEY, evidence)


class Ledger:
    """Track the finite set compatible with real operations inside one declared pin."""

    def __init__(self, identity, signatures, opening, *, unsafe_unpinned=False, prior_worlds=None):
        self.identity, self.signatures = identity, signatures
        pinned, self.horizon, registry = receipts.verify(KEY, opening, "scope", identity)
        if pinned is True and registry != receipts.commitment(signatures):
            raise ValueError("The profile table does not belong to the signed session")
        self.scoped = pinned is True or unsafe_unpinned
        self.stable = self.scoped or pinned == "stable"
        self.witnesses = {}
        self.worlds = tuple(prior_worlds if prior_worlds is not None else signatures)
        self.conflicts, self._last = 0, 0

    def admit(self, attestation, index, kind, families):
        serial, reported, answers = receipts.verify(KEY, attestation, "receipt", self.identity, index, kind, families)
        if serial <= self._last or not 0 <= index < self.horizon or len(reported) != len(families):
            raise ValueError("Repeated or invalid diagnostic receipt")
        self._last = serial
        if kind == "bundle" and tuple(status(a) for a in answers) != reported:
            raise ValueError("The response vector contradicts its signed support statuses")
        if not self.stable or any(code is None for code in reported):
            return reported, answers
        observed = dict(zip(families, reported, strict=True))
        if any(f in self.witnesses and self.witnesses[f] != code for f, code in observed.items()):
            self.scoped = self.stable = False
            self.conflicts += 1
            self.witnesses.clear()
            return reported, answers
        self.witnesses.update(observed)
        if self.worlds:
            self.worlds = tuple(w for w in self.worlds
                                if tuple(self.signatures[w][family] for family in families) == reported)
            if not self.worlds:
                self.scoped = False
                self.conflicts += 1
        return reported, answers

    def proved(self):
        return tuple(sorted(f for f, code in self.witnesses.items() if code != OK)) if self.stable else ()

    def derive(self, families):
        if not self.stable:
            return None
        if not self.scoped or not self.worlds:
            if not set(families) <= set(self.proved()):
                return None
            return {family: {"error": self.witnesses[family][1:]} for family in families}
        values = {}
        for family in families:
            compatible = {self.signatures[w][family] for w in self.worlds}
            if len(compatible) != 1 or OK in compatible:
                return None
            code, = compatible
            values[family] = {"error": code[1:]}
        return values


def run(source, planner, budget, *, mode, unsafe_unpinned=False, prior_worlds=None, admission=()):
    book = Ledger(source.name, planner.signatures, source.open(), unsafe_unpinned=unsafe_unpinned,
                  prior_worlds=prior_worlds)
    reports, decisions = Counter(), []

    def paid(index, kind, family):
        response, values = book.admit(source.request(index, kind, family), index, kind, family)
        if any(x is None for x in response):
            reports["retried"] += 1
            response, values = book.admit(source.request(index, kind, family), index, kind, family)
            if any(x is None for x in response):
                raise RuntimeError("The registered bounded transport retry did not resolve")
        return response, values

    for diagnostic in admission:
        if budget <= 0:
            raise ValueError("Admission probe budget exceeded")
        effects, _ = paid(0, "probe", (diagnostic,))
        decisions.append(dict(view=0, action="preflight", probe=diagnostic, observed=effects))
        budget -= 1

    for index, group in enumerate(source.demands):
        while True:
            observed = book.derive(group) if mode != "fresh" else None
            if observed is not None:
                reports["avoided_bundles"] += 1
                decisions.append(dict(view=index, action="derive", worlds=book.worlds))
                break
            next_action = "bundle"
            if book.stable and book.worlds and budget:
                if mode == "eager":
                    next_action = planner.eager(book.worlds)
                elif mode in ("optimal", "robust", "direct_optimal"):
                    _, next_action = planner.optimum(index, book.worlds, budget, book.proved() if planner.direct else ())
            if next_action == "bundle":
                _, known = paid(index, "bundle", group)
                observed = dict(zip(group, known, strict=True))
                decisions.append(dict(view=index, action="bundle", worlds=book.worlds))
                break
            effects, _ = paid(index, "probe", (next_action,))
            decisions.append(dict(view=index, action="probe", probe=next_action, observed=effects, worlds=book.worlds))
            budget -= 1
        true = source.values[source.worlds[index]][index]
        for family in group:
            reports.update(answers=1, wrong=observed[family] != true[family],
                           suppressed_success=receipts.failed(observed[family]) and not receipts.failed(true[family]))
    reports.update(source.billed)
    reports.update(lease_conflicts=book.conflicts)
    reports["total_cost"] = sum(source.billed.values())
    return reports, decisions
