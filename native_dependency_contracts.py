"""Learn executable, reviewable eligibility dependencies from real financial tool receipts."""

from collections import Counter
from dataclasses import dataclass
from functools import cache
from itertools import combinations, product
import json

import native_receipt_quantstats as receipts


NATIVE = receipts.native
STAGES = ("drawdown", "vector", "table")
FIELDS = {
    "drawdown": ("legacy", "low_level", "missing"),
    "vector": ("legacy", "collision", "prior_table"),
    "table": ("legacy", "collision", "prior_vector", "different_label"),
}
HISTORIES = ("cold", "vector_same", "table_same", "table_other_column", "vector_other_values", "table_other_values")
DEV = ("equity/AAPL", "equity/MSFT")


@dataclass(frozen=True)
class Setting:
    version: str
    low: bool
    missing: bool
    history: str

    def __post_init__(self):
        if self.version not in NATIVE.VERSIONS or self.history not in HISTORIES:
            raise ValueError("Unknown native release or history")

    def atoms(self):
        return dict(legacy=self.version == NATIVE.VERSIONS[0], low_level=self.low, missing=self.missing,
                    collision=self.history != "cold" and not self.history.endswith("other_values"),
                    prior_table=self.history.startswith("table"), prior_vector=self.history.startswith("vector"),
                    different_label=self.history == "table_other_column")

    @property
    def key(self):
        return f'{self.version}/{int(self.low)}/{int(self.missing)}/{self.history}'

    def check(self, stage, levels):
        if stage == "drawdown":
            scale = (.55 if self.low else 150.) / max(v for _, v in levels)
            target = NATIVE.DEFAULT | {"scale": scale, "omit": [len(levels)//2] if self.missing else []}
            return receipts.Check("drawdown", levels, {"target": target, "before": []})
        target = NATIVE.DEFAULT | {"shape": stage, "column": "risk"}
        if self.history == "cold":
            before = []
        else:
            previous = NATIVE.DEFAULT | {
                "shape": "table" if self.history.startswith("table") else "vector",
                "column": "old" if self.history == "table_other_column" else "risk",
                "scale": 2 if self.history.endswith("other_values") else 1,
            }
            before = [previous]
        return receipts.Check("volatility", tuple(NATIVE.returns(levels)), {"target": target, "before": before})


SETTINGS = tuple(Setting(*args) for args in product(NATIVE.VERSIONS, (False, True), (False, True), HISTORIES))
BY_KEY = {s.key: s for s in SETTINGS}


def corpus():
    dev, hold = receipts.datasets()
    full = dict(dev)
    for family in hold.values():
        full.update(family[i] for i in (0, len(family) // 2, len(family) - 1))
    return full


def capture(scenarios):
    """Execute each distinct native context once per source and physical release."""
    facts = {name: {} for name in scenarios}
    for version in NATIVE.VERSIONS:
        with NATIVE.upstream(version) as library:
            for name, levels in scenarios.items():
                data = facts[name]
                observed = {}
                for setting in SETTINGS:
                    if setting.version != version:
                        continue
                    bundle = {}
                    for stage in STAGES:
                        probe = (stage, setting.low, setting.missing) if stage == "drawdown" else (stage, setting.history)
                        if probe not in observed:
                            check = setting.check(stage, levels)
                            observed[probe] = receipts.test_value(check, receipts.evaluate(library, check))
                        bundle[stage] = observed[probe]
                    data[setting.key] = bundle
    return facts


def parse_patch(raw):
    """A patch maps stages to a short list of conjunctive failure conditions."""
    if not isinstance(raw, dict) or set(raw) != set(STAGES):
        raise ValueError("Give a rule list for each registered stage")
    patch = {}
    for stage in STAGES:
        rules = raw[stage]
        if not isinstance(rules, list) or len(rules) > 2:
            raise ValueError("Use at most two failure conditions per stage")
        stable = []
        for rule in rules:
            if not isinstance(rule, dict) or not 1 <= len(rule) <= 3 or not set(rule) <= set(FIELDS[stage]):
                raise ValueError("Each failure condition uses one to three public flags")
            if any(type(value) is not bool for value in rule.values()):
                raise ValueError("Only Boolean guard values are accepted")
            stable.append(tuple(sorted(rule.items())))
        patch[stage] = tuple(stable)
    return patch


def accepts(rules, atoms):
    return not any(all(atoms[name] == value for name, value in clause) for clause in rules)


@cache
def views(stage):
    signatures = sorted({tuple(s.atoms()[f] for f in FIELDS[stage]) for s in SETTINGS})
    return {signature: 1 << n for n, signature in enumerate(signatures)}


def flag(stage, setting):
    return views(stage)[tuple(setting.atoms()[f] for f in FIELDS[stage])]


@cache
def candidates(stage):
    """Index distinct behavior in the finite, published family of input contexts."""
    fields = FIELDS[stage]
    cubes = [tuple(zip(names, values)) for k in (1, 2, 3) for names in combinations(fields, k)
             for values in product((False, True), repeat=k)]
    signs = {}
    for cube in cubes:
        failed = 0
        for values, bit in views(stage).items():
            if not accepts((cube,), dict(zip(fields, values))):
                failed |= bit
        if failed:
            signs.setdefault(failed, cube)
    formula = {0: (), **{key: (rule,) for key, rule in signs.items()}}
    for (a, x), (b, y) in combinations(signs.items(), 2):
        formula.setdefault(a | b, (x, y))
    return formula


def patch_mask(stage, patch):
    fields = FIELDS[stage]
    return sum(bit for vals, bit in views(stage).items() if not accepts(patch[stage], dict(zip(fields, vals))))


class Ledger:
    """Release a prediction only where every surviving dependency agrees."""

    def __init__(self):
        self.versions = {stage: set(candidates(stage)) for stage in STAGES}
        self.conflicts = 0

    def observe(self, stage, setting, passed):
        target = flag(stage, setting)
        self.versions[stage] = {m for m in self.versions[stage] if bool(m & target) != passed}
        self.conflicts += not self.versions[stage]

    def predict(self, stage, setting):
        target = flag(stage, setting)
        group = {not bool(m & target) for m in self.versions[stage]}
        return next(iter(group)) if len(group) == 1 else None

    def choose(self, menu, preferred=None, mode="split"):
        best, key = (0, 0, 0), None
        for setting, stage in menu:
            possibilities = self.versions[stage]
            target = flag(stage, setting)
            fail = sum(bool(target & choice) for choice in possibilities)
            passed = len(possibilities) - fail
            if not fail or not passed:
                continue
            effort = 1 + (stage != "drawdown" and setting.history != "cold")
            hazard = 0 if preferred is None or preferred[stage] & target else fail / len(possibilities)
            score = (hazard, min(fail, passed) / len(possibilities) / effort, -effort)
            if mode != "preferred":
                score = (score[1], score[0], score[2])
            if score > best:
                best, key = score, (setting, stage)
        return key


SEED = tuple(Setting(version, low, missing, history) for version, specs in zip(NATIVE.VERSIONS, (
    ((False, False, "cold"), (True, True, "table_other_column"), (False, False, "table_other_column")),
    ((False, False, "cold"), (True, True, "table_other_column"), (False, False, "table_other_values")),
)) for low, missing, history in specs)


def training(facts, view_mode):
    evidence = []
    for i, setting in enumerate(SEED):
        source = DEV[0]
        order = STAGES if i % 2 == 0 else (STAGES[1], STAGES[2], STAGES[0])
        ticket, calls = receipts.issued("dependency-training", i, setting.key, STAGES, order, view_mode,
                                        facts[source][setting.key].__getitem__)
        decision, observed = receipts.consumed(ticket, "dependency-training", i, setting.key, STAGES, order, view_mode)
        evidence.append(dict(setting=setting.key, flags=setting.atoms(), order=order, decision=decision,
                             observed=dict(observed), native_calls=calls))
    return evidence


def menu():
    seen = set()
    probes = []
    for stage in STAGES:
        options = sorted((s for s in SETTINGS if s.version != NATIVE.VERSIONS[2]),
                         key=lambda s: (stage != "drawdown" and s.history != "cold", s.key))
        for setting in options:
            key = stage, flag(stage, setting)
            if key not in seen:
                probes.append((setting, stage))
                seen.add(key)
    return tuple(probes)


def assess(facts, names, predict):
    total, transitions, protected = Counter(), Counter(), Counter()
    per_version = {}
    subsets = {"+".join(needed): Counter() for size in (1, 2) for needed in combinations(STAGES, size)}
    for name in names:
        for setting in SETTINGS:
            row = facts[name][setting.key]
            native = {stage: target["ok"] for stage, target in row.items()}
            calls = sum(row[stage]["native_calls"] for stage in STAGES)
            elected, checked = {}, set()
            forecast = {stage: predict(stage, setting) for stage in STAGES}
            for stage in STAGES:
                value = forecast[stage]
                if value is None:
                    value = native[stage]
                    checked.add(stage)
                elected[stage] = value
            expected = all(native.values())
            result = all(elected.values())
            stop = 0
            if False not in forecast.values():
                for stage in sorted(checked, key=lambda k: (row[k]["native_calls"], STAGES.index(k))):
                    stop += row[stage]["native_calls"]
                    if not native[stage]:
                        break
            native_bundle = 0
            for stage in sorted(STAGES, key=lambda k: (row[k]["native_calls"], STAGES.index(k))):
                native_bundle += row[stage]["native_calls"]
                if not native[stage]:
                    break
            stats = dict(tasks=1, release_calls=sum(row[s]["native_calls"] for s in checked),
                         short_release_calls=stop, short_native_calls=native_bundle,
                         full_calls=calls, wrong_publish=int(result and not expected),
                         wrong_hold=int(expected and not result), resolved_without_checks=int(not checked),
                         status_errors=sum(elected[k] != native[k] for k in STAGES), status_savings=len(STAGES)-len(checked))
            total.update(stats)
            for size in (1, 2):
                for need in combinations(STAGES, size):
                    e = all(native[s] for s in need)
                    a = all(elected[s] for s in need)
                    subsets["+".join(need)].update(tasks=1, wrong_publish=int(a and not e), wrong_hold=int(e and not a))
            per_version.setdefault(setting.version, Counter()).update(stats)
            if setting.version != NATIVE.VERSIONS[0]:
                ancestor = Setting(NATIVE.VERSIONS[0], setting.low, setting.missing, setting.history)
                prior = {stage: target["ok"] for stage, target in facts[name][ancestor.key].items()}
                if prior != native:
                    transitions.update(stats)
                else:
                    protected.update(stats)
    return dict(total=total, per_version=per_version, changed=transitions, protected=protected, subsets=subsets)


@dataclass(frozen=True)
class Method:
    name: str
    view: str
    budget: int
    preferred: object = None


def run(method, facts, held):
    engine = Ledger()
    seeded = training(facts, method.view)
    for row in seeded:
        for stage, status in row["observed"].items():
            engine.observe(stage, BY_KEY[row["setting"]], status)
    query_traces = []
    available = list(menu())
    spent = 0
    while spent < method.budget:
        selected = engine.choose(available, method.preferred, "preferred" if method.preferred is not None else "split")
        if selected is None:
            break
        setting, stage = selected
        check = facts[DEV[1]][setting.key][stage]
        price = check["native_calls"]
        available.remove(selected)
        if spent + price > method.budget:
            continue
        scope = receipts.r.commitment((DEV[1], setting.key))
        proof, billed = receipts.issued("dependency-probe/" + method.name, len(query_traces),
                                        scope, (stage,), (stage,), "witness", lambda _: check)
        observed, _ = receipts.consumed(proof, "dependency-probe/" + method.name, len(query_traces),
                                        scope, (stage,), (stage,), "witness")
        query_traces.append(dict(stage=stage, setting=setting.key, before=len(engine.versions[stage]),
                                 observed=observed, cost=billed, receipt=proof))
        spent += billed
        engine.observe(stage, setting, observed)
    results = assess(facts, held, engine.predict)
    learned = {}
    for stage, scopes in engine.versions.items():
        if len(scopes) == 1:
            only, = scopes
            learned[stage] = tuple(dict(condition) for condition in candidates(stage)[only])
    return dict(name=method.name, seed_calls=sum(r["native_calls"] for r in seeded), probe_calls=spent,
                candidate_counts={k: len(v) for k, v in engine.versions.items()}, conflicts=engine.conflicts,
                proved_on_language=learned, query_traces=query_traces, **results)


def canonical(data):
    return json.loads(receipts.r.encoding(data))
