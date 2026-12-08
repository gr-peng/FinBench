"""Bound stale negative reuse with typed observations and per-profile exposure."""

from collections import Counter
from dataclasses import dataclass
from itertools import combinations

import finch_capability_discovery as discovery

r = discovery.receipts
KEY = b"finch-renewal-workflow-fixture"


def distinct(group):
    return tuple(dict.fromkeys(group))


class Provider:
    """Offer one atomic backend view at a time without revealing the active route."""

    def __init__(self, key, signatures, demands, actual, corpus, bundle, point, attachment):
        self.identity, self.signatures, self.demands = key, signatures, demands
        self.actual, self.corpus = tuple(actual), corpus
        self.bundle, self.point, self.attachment = bundle, point, attachment
        self.meter = Counter()
        self.serial, self.position = 0, -1

    def open(self):
        body = ("renewal-workflow", self.identity, r.commitment(self.signatures), len(self.demands))
        return body, r.sign(KEY, body)

    def current(self, position):
        if not 0 <= position < len(self.demands) or position < self.position:
            raise ValueError("View is outside the active workflow")
        self.position = position

    def quote(self, operation, addon=None):
        return self.bundle + (addon is not None) * self.attachment if operation == "bundle" else self.point

    def request(self, index, operation, probe=None, addon=None):
        self.current(index)
        required = distinct(self.demands[index])
        possible = self.signatures[self.actual[index]]
        if operation == "bundle":
            if probe is not None or (addon is not None and (addon not in possible or addon in required)):
                raise ValueError("A reply exposes only requested operations and one new challenge")
            tested = (*required, addon) if addon is not None else required
        elif operation == "point" and probe in possible and addon is None:
            tested = (probe,)
        else:
            raise ValueError("Unknown or incompatible renewal quote")
        demand_values = self.corpus[self.actual[index]][index]
        answers = {f: demand_values[f] for f in required} if operation == "bundle" else {}
        statuses = {f: possible[f] for f in tested}
        price = self.quote(operation, addon)
        self.meter.update({operation: 1, "attachments": addon is not None, "ticks": price})
        self.serial += 1
        receipt = ("observation", self.identity, index, self.serial, operation, statuses, answers, price)
        return receipt, r.sign(KEY, receipt)


@dataclass
class View:
    plausible: tuple
    exposure: dict
    signatures: dict
    current: dict

    @property
    def compatible(self):
        return tuple(w for w, table in self.signatures.items()
                     if all(table[f] == status for f, status in self.current.items()))

    def adapt(self, observed):
        if any(f in self.current and self.current[f] != code for f, code in observed.items()):
            raise ValueError("The provider violated within-view atomicity")
        self.current.update(observed)
        inside = self.compatible
        if not inside:
            self.plausible = ()
            return True
        previous = self.plausible
        narrowed = tuple(w for w in previous if w in inside)
        contradicted = bool(previous) and not narrowed
        self.plausible = narrowed or inside
        for world in self.signatures:
            if world not in inside:
                self.exposure[world] = 0
        return contradicted

    def predicted(self, group):
        if not self.plausible:
            return None
        data = {}
        for f in distinct(group):
            outcomes = {self.signatures[w][f] for w in self.plausible}
            if len(outcomes) != 1 or discovery.OK in outcomes:
                return None
            data[f], = outcomes
        return data

    def increments(self, group, expected):
        return {world: sum(self.signatures[world][f] != expected[f] for f in group)
                for world in self.compatible}

    def overwhelmed(self, group, cap, expected=None):
        expected = self.predicted(group) if expected is None else expected
        if expected is None:
            return ()
        return tuple(w for w, n in self.increments(group, expected).items()
                     if self.exposure[w] + n > cap)

    def count(self, group, expected):
        for w, n in self.increments(group, expected).items():
            self.exposure[w] += n

    def branch(self, world, families):
        shadow = View(self.plausible, self.exposure.copy(), self.signatures, {})
        shadow.adapt({family: self.signatures[world][family] for family in families})
        return shadow


class Ledger:
    """Authorize reuse only against the registered exposure limit."""

    def __init__(self, name, opening, signatures):
        schema, self.horizon = r.verify(KEY, opening, "renewal-workflow", name)
        if schema != r.commitment(signatures):
            raise ValueError("The registered backend profiles do not match the workflow")
        self.name, self.position, self.serial = name, -1, 0
        self.state = View(tuple(signatures), dict.fromkeys(signatures, 0), signatures, {})
        self.metrics = Counter()

    def start(self, position):
        if not 0 <= position < self.horizon or position != self.position + 1:
            raise ValueError("Unexpected workflow view")
        self.position = position
        self.state.current.clear()

    def check(self, ticket):
        serial, operation, observed, values, quote = r.verify(KEY, ticket, "observation", self.name, self.position)
        if serial <= self.serial:
            raise ValueError("Observation receipt was already used")
        if any(discovery.status(val) != observed[k] for k, val in values.items()):
            raise ValueError("Business replies disagree with the signed status vector")
        self.serial = serial
        self.metrics.update(contradictions=self.state.adapt(observed))
        return operation, observed, values, quote

    def reuse(self, group, cap=None):
        projected = self.state.predicted(group)
        if projected is None or (cap is not None and self.state.overwhelmed(group, cap, projected)):
            raise ValueError("The current evidence cannot authorize this reuse")
        self.state.count(group, projected)
        self.metrics["reuse"] += 1
        return {f: {"error": status[1:]} for f, status in projected.items()}


def distinguishing_points(state, threats, point, bundle):
    """Find a cheapest set of fewer quotes that separates every threatening profile."""
    choices = sorted(set(next(iter(state.signatures.values()))) - state.current.keys())
    nominal = state.plausible
    for size in range(1, len(choices) + 1):
        if point * size >= bundle:
            return ()
        for candidates in combinations(choices, size):
            def vector(w):
                return tuple(state.signatures[w][f] for f in candidates)
            safe = {vector(w) for w in nominal}
            if all(vector(w) not in safe for w in threats):
                return candidates
    return ()


def next_guard(state, position, future, cap):
    """Predict an urgent check before the next known paid business reply."""
    local = View(state.plausible, state.exposure.copy(), state.signatures, {})
    for age, group in enumerate(future, 1):
        predicted = local.predicted(group)
        if predicted is None:
            break
        if local.overwhelmed(group, cap, predicted):
            return position + age
        local.count(group, predicted)
    return None


def select_addon(state, position, group, future, cap, point, marginal):
    if not future or not state.plausible or marginal >= point:
        return None
    target = distinct(group)
    candidates = sorted(set(next(iter(state.signatures.values()))) - set(target))
    beneficial = []
    for extra in candidates:
        gains = []
        for nominal in state.plausible:
            regular = next_guard(state.branch(nominal, target), position, future, cap)
            widened = next_guard(state.branch(nominal, (*target, extra)), position, future, cap)
            gains.append((len(future) + position + 1 if widened is None else widened) - regular
                         if regular is not None else 0)
        if gains and min(gains) > 0:
            beneficial.append((min(gains), extra))
    return max(beneficial)[1] if beneficial else None


def run(source, *, kind, cap, cadence, lookahead, opening):
    ledger = Ledger(source.identity, source.open(), source.signatures)
    width = len(source.actual)
    if opening == "fingerprint":
        for family in ("sheet_here", "filename", "system_metadata"):
            ledger.metrics["warm_calibration"] += 1
        # The initial verified fingerprint is acquired in the first atomic view.
    errors, used, active, start = {}, [], None, 0
    wrong_in_spell, suppressed_in_spell = 0, 0
    global_exposure = 0
    closed = []

    def paid(index, action, name=None, extra=None):
        nonlocal global_exposure
        reply = source.request(index, action, name, extra)
        _, found, known, quote = ledger.check(reply)
        if len(ledger.state.compatible) == 1:
            global_exposure = 0
        used.append(dict(view=index, action=action, probe=name, addon=extra, observed=found,
                         cost=quote, exposure=ledger.state.exposure.copy(), plausible=ledger.state.plausible))
        return known

    since_reply = -cadence
    for index, group in enumerate(source.demands):
        ledger.start(index)
        if source.actual[index] != active:
            if active is not None:
                closed.append(dict(start=start, end=index, profile=active, wrong=wrong_in_spell,
                                   suppressed=suppressed_in_spell))
            active, start = source.actual[index], index
            wrong_in_spell, suppressed_in_spell = 0, 0
        if opening == "fingerprint" and index == 0:
            for family in ("sheet_here", "filename", "system_metadata"):
                paid(index, "point", family)

        if kind == "rotating_probe" and index % cadence == 0:
            discriminators = ("sheet_here", "filename", "system_metadata")
            paid(index, "point", discriminators[(index // cadence) % len(discriminators)])
        force = kind == "fresh" or (kind == "periodic" and index % cadence == 0)
        force |= kind == "last_reply" and index - since_reply >= cadence
        prediction = ledger.state.predicted(group)
        constrained = kind in ("directional", "piggyback")
        exposed = (max(ledger.state.increments(group, prediction).values(), default=0)
                   if prediction is not None and kind == "global_exposure" else 0)
        if kind == "global_exposure":
            force |= global_exposure + exposed > cap
        while not force and prediction is not None and constrained:
            danger = ledger.state.overwhelmed(group, cap, prediction)
            if not danger:
                break
            tests = distinguishing_points(ledger.state, danger, source.point, source.bundle)
            if not tests:
                force = True
                break
            # Recompute after the first paid challenge because an actual contradiction changes the plan.
            paid(index, "point", tests[0])
            prediction = ledger.state.predicted(group)
        if force or prediction is None:
            bonus = None
            if kind == "piggyback":
                ahead = source.demands[index + 1:min(width, index + lookahead + 1)]
                bonus = select_addon(ledger.state, index, group, ahead, cap, source.point, source.attachment)
            answers = paid(index, "bundle", extra=bonus)
            since_reply = index
        else:
            answers = ledger.reuse(group, cap if constrained else None)
            global_exposure += exposed
            used.append(dict(view=index, action="reuse", exposure=ledger.state.exposure.copy(),
                             plausible=ledger.state.plausible))
        truth = source.corpus[active][index]
        wrong = sum(answers[f] != truth[f] for f in group)
        suppressed = sum(r.failed(answers[f]) and not r.failed(truth[f]) for f in group)
        wrong_in_spell += wrong
        suppressed_in_spell += suppressed
        errors[index] = wrong
        ledger.metrics.update(requests=len(group), wrong=wrong, suppressed_success=suppressed)
    closed.append(dict(start=start, end=width, profile=active, wrong=wrong_in_spell, suppressed=suppressed_in_spell))
    ledger.metrics["worst_spell"] = max(s["wrong"] for s in closed)
    ledger.metrics["worst_suppressed_spell"] = max(s["suppressed"] for s in closed)
    if kind in ("directional", "piggyback", "global_exposure") and ledger.metrics["worst_spell"] > cap:
        raise ValueError("The registered drift exposure bound was violated")
    return dict(ledger.metrics, **source.meter), dict(actions=used, spells=closed, errors=errors)
