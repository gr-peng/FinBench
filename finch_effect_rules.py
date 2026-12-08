"""Discover, falsify, and apply scoped spreadsheet read dependencies."""

from collections import Counter
from dataclasses import dataclass
from itertools import combinations

from finch_release_revalidation import commitment, encoding, sign, verify


PROVIDERS = ("calc", "hyperformula")
FIXTURE_KEYS = {name: f"finch-study-authority:{name}".encode() for name in PROVIDERS}
RULE_KEY = b"finch-study-evolution-verifier"


def failed(value):
    return isinstance(value, dict) and "error" in value


def value_from(row, family, provider):
    origin = row.get("route", {}).get(provider, provider)
    return row["answers"][origin][family]


def fields_changed(left, right, fields):
    return frozenset(k for k in fields if left["context"][k] != right["context"][k])


def hypotheses(families, fields):
    choices = [frozenset(combo) for size in range(len(fields) + 1) for combo in combinations(fields, size)]
    return {family: choices.copy() for family in families}


def minimize(choices, preferred=None):
    if not choices:
        raise ValueError("No dependency rule can explain the audited observations")
    if preferred is None:
        return min(choices, key=lambda rule: (len(rule), tuple(sorted(rule))))
    return min(choices, key=lambda rule: (len(rule ^ preferred), len(rule), tuple(sorted(rule))))


def trusted_support(development, families):
    """Admit only measured providers and only align successful same-semantics outputs."""
    classes = {}
    for family in families:
        allowed = [p for p in PROVIDERS if all(not failed(value_from(row, family, p)) for row in development)]
        compatible = len(allowed) == 2 and all(
            value_from(row, family, allowed[0]) == value_from(row, family, allowed[1]) for row in development)
        classes[family] = {provider: "aligned_numeric" if compatible else provider for provider in allowed}
    return classes


@dataclass(frozen=True)
class Comparison:
    a: str
    b: str
    delta: frozenset


class Auditor:
    """Bind observed effects to a development-only paid counterfactual interface."""

    def __init__(self, rows, families, fields):
        self._outcomes = {row["id"]: row for row in rows}
        self._support = trusted_support([r for r in rows if r["name"] in ("base", "correlated")], families)
        self.families, self.fields = families, fields
        self.public = {row["id"]: row["context"] for row in rows}
        self.receipts = {}
        self.paid = 0

    def compare(self, pair, family, historical=False):
        a, b = (self._outcomes[k] for k in (pair.a, pair.b))
        if pair.delta != fields_changed(a, b, self.fields):
            raise ValueError("Invalid public contexts")
        if family not in self.families:
            raise ValueError("Unregistered dependency family")
        key = (pair.a, pair.b, family)
        if key not in self.receipts:
            effect = any(value_from(a, family, p) != value_from(b, family, p)
                         for p in self._support[family])
            self.receipts[key] = effect
            self.paid += not historical
        return self.receipts[key]


    def batch(self, pair):
        if any((pair.a, pair.b, f) not in self.receipts for f in self.families):
            self.paid += 1
        return {f: self.compare(pair, f, historical=True) for f in self.families}


def pairs(development, fields):
    return [Comparison(a["id"], b["id"], fields_changed(a, b, fields))
            for a, b in combinations(development, 2)]


def seed(auditor, menus, families, fields):
    options = hypotheses(families, fields)
    historical = [p for p in menus if
                  (p.a.endswith("/base") and p.b.endswith("/base"))
                  or (p.a.split("/")[0] == p.b.split("/")[0]
                      and p.a.endswith("/base") and p.b.endswith("/correlated"))]
    for family in families:
        for p in historical:
            if auditor.compare(p, family, historical=True):
                options[family] = [key for key in options[family] if key & p.delta]
    return options


def improve(auditor, menus, family, candidates, preferred, maximum, rule="decision"):
    seen = [(p.a, p.b) for p in menus if (p.a, p.b, family) in auditor.receipts]
    seen = set(seen)
    coverage = Counter()
    rules, queries = {}, []
    for step in range(maximum + 1):
        chosen = minimize(candidates, preferred)
        rules[step] = tuple(sorted(chosen))
        if step == maximum:
            break
        # Outcomes remain in the auditor until one comparison is authorized.
        available = [p for p in menus if (p.a, p.b) not in seen and p.delta and not (chosen & p.delta)]
        if not available:
            break
        if rule == "decision":
            selected = max(available, key=lambda p: (len(p.delta) == 1, -coverage[p.delta],
                                                      sum(bool(other & p.delta) for other in candidates),
                                                      -len(p.delta), p.a, p.b))
        elif rule == "shuffle":
            selected = min(available, key=lambda p: commitment(["finch-effects-comparison/1", family, p.a, p.b]))
        else:
            raise ValueError("Unregistered audit policy")
        seen.add((selected.a, selected.b))
        coverage[selected.delta] += 1
        different = auditor.compare(selected, family)
        if different:
            candidates = [key for key in candidates if key & selected.delta]
        queries.append(dict(a=selected.a, b=selected.b, changed=sorted(selected.delta), output_changed=different))
    return rules, queries


def batch_improve(auditor, menus, families, fields, maximum):
    space = seed(auditor, menus, families, fields)
    history = {(p.a, p.b) for p in menus if (p.a, p.b, families[0]) in auditor.receipts}
    coverage = Counter()
    rules, reads, witness = {}, {}, []
    for i in range(maximum + 1):
        selected = {f: minimize(choices) for f, choices in space.items()}
        rules[i] = {f: tuple(sorted(k)) for f, k in selected.items()}
        reads[i] = auditor.paid
        if i == maximum:
            break
        moving = [p for p in menus if p.delta and (p.a, p.b) not in history
                  and any(not (k & p.delta) for k in selected.values())]
        if not moving:
            break
        comparison = max(moving, key=lambda p: (len(p.delta) == 1, -coverage[p.delta],
                                                sum(not (k & p.delta) for k in selected.values()),
                                                -len(p.delta), p.a, p.b))
        history.add((comparison.a, comparison.b))
        coverage[comparison.delta] += 1
        effects = auditor.batch(comparison)
        for f, different in effects.items():
            if different:
                space[f] = [key for key in space[f] if key & comparison.delta]
        witness.append(dict(a=comparison.a, b=comparison.b, changed=sorted(comparison.delta),
                            output_changed=effects))
    return rules, reads, witness


def freeze(family, projection, classes, epochs, *, bind_epoch=True):
    claims = tuple(sorted((provider, name, epochs[provider] if bind_epoch else None)
                          for provider, name in classes.items()))
    body = ("rule", family, tuple(sorted(projection)), claims)
    return body, sign(RULE_KEY, body)


def scope_key(credential, family, provider, epoch, context):
    keys, claims = verify(RULE_KEY, credential, "rule", family)
    expected = {label: (domain, edition) for label, domain, edition in claims}.get(provider)
    if expected is None or (expected[1] is not None and expected[1] != epoch):
        return None
    return family, expected[0], encoding([context[k] for k in keys])


class Source:
    """Issue a provider-scoped answer. Old results never escape as a fresh error."""

    def __init__(self, corpus, epochs):
        self._rows = {row["id"]: row for row in corpus}
        self._epochs = epochs
        self.paid = 0

    def epoch(self, identity, provider):
        actual = self._rows[identity].get("route", {}).get(provider, provider)
        return self._epochs[actual]

    def context(self, identity, provider):
        epoch = self.epoch(identity, provider)
        body = ("context", provider, identity, epoch, self._rows[identity]["context"].copy())
        return body, sign(FIXTURE_KEYS[provider], body)

    def read(self, identity, provider, family):
        row = self._rows[identity]
        response = value_from(row, family, provider)
        body = ("read", provider, self.epoch(identity, provider), identity, family, commitment(row["context"]), response)
        self.paid += 1
        return body, sign(FIXTURE_KEYS[provider], body)


class Cache:
    """Transfer successful observed answers only via a signed compatibility rule."""

    def __init__(self, source, catalogue):
        self.source, self.catalogue, self.data = source, catalogue, {}
        self.stats = Counter()

    def run(self, identity, provider, family, public_context):
        declaration = self.catalogue.get(family)
        receipt = self.source.context(identity, provider)
        epoch, signed_public = verify(FIXTURE_KEYS[provider], receipt, "context", provider, identity)
        if signed_public != public_context:
            raise ValueError("The requested context does not match the current provider receipt")
        key = scope_key(declaration, family, provider, epoch, public_context) if declaration else None
        if key is not None and key in self.data:
            origin, previous_epoch, context, envelope = self.data[key]
            body, _ = envelope
            response, = verify(FIXTURE_KEYS[origin], envelope, "read", origin, previous_epoch,
                               body[3], family, commitment(context))
            if scope_key(declaration, family, origin, previous_epoch, context) != key:
                raise ValueError("Receipt was moved into a different dependency scope")
            self.stats.update(reused=1, cross_provider=origin != provider)
            return response
        ticket = self.source.read(identity, provider, family)
        response, = verify(FIXTURE_KEYS[provider], ticket, "read", provider, epoch, identity, family,
                           commitment(public_context))
        self.stats["fresh"] += 1
        if failed(response):
            self.stats["unsupported"] += 1
        elif key is not None:
            self.data[key] = provider, epoch, public_context.copy(), ticket
        return response


def replay(held, training, rules, specs, families, epochs, *, bind_epoch=True):
    registry = {family: freeze(family, fields, specs[family], epochs, bind_epoch=bind_epoch)
                for family, fields in rules.items()}
    source = Source(training + held, epochs)
    cache = Cache(source, registry)
    # Prewarm only the two development base contexts for all ablations, outside holdout costs.
    for row in training:
        if row["name"] == "base":
            for family in families:
                for provider in PROVIDERS:
                    cache.run(row["id"], provider, family, row["context"])
    cache.stats.clear()
    source.paid = 0
    stats, failures = {}, []
    for row in held:
        for family in families:
            for provider in PROVIDERS:
                before = source.paid
                value = cache.run(row["id"], provider, family, row["context"])
                wanted = value_from(row, family, provider)
                minted = before != source.paid
                counts = stats.setdefault(family, Counter())
                counts.update(queries=1, fresh=minted, wrong=value != wanted,
                              unsafe_capability=failed(wanted) and not failed(value))
                if value != wanted and len(failures) < 20:
                    failures.append(dict(row=row["id"], provider=provider, family=family,
                                         wanted=wanted, delivered=value, fresh=minted))
    return dict(total=cache.stats, by_family=stats, wrong=sum(s["wrong"] for s in stats.values())), failures
