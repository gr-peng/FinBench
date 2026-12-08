"""Learn conditional cache invalidation rules from controlled native replays."""

import argparse
import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import cache
from hashlib import sha256
from itertools import combinations
from pathlib import Path

from native_route_bench import OUT as RESULTS

OUT = RESULTS / "conditional_invalidation.json"
ARCHIVE = RESULTS / "conditional_invalidation_responses.jsonl"
WIDTH = 4
ALL = tuple(range(1 << WIDTH))
MAX_TERMS = 2
BUDGETS = (0, 1, 2, 3, 4, 6, 15)
STYLES = ("RSI", "PLUS_DM", "NATR")
ORDERS = {"TA-Lib": ("0.6.8", "0.7.1", "0.8.3"), "QuantStats": ("0.0.81", "0.0.82", "0.0.84")}
FEATURES = {
    "TA-Lib": (
        "Request uses the managed indicator instead of its plain SMA control",
        "Nonzero warm-up setting applied through the public Python setter",
        "Nonzero warm-up setting applied directly to the named native C setting",
        "An unrelated indicator's setting was also written",
    ),
    "QuantStats": (
        "Earlier request uses the target's exact return series and cache key",
        "Earlier request uses a different container (Series versus DataFrame)",
        "Earlier request uses a different Series name or DataFrame column label",
        "An unrelated request warmed a different cache key after the earlier request",
    ),
}


def predicates():
    """Canonical monotone DNFs with up to two terms of at most two flags."""
    terms = [x for x in ALL if 1 <= x.bit_count() <= 2]
    yield ()
    yield from ((term,) for term in terms)
    yield from (
        (a, b) for a, b in combinations(terms, 2) if a & b not in (a, b)
    )


def effect(rule, mask):
    return any(mask & term == term for term in rule)


RULES = tuple(predicates())


@dataclass(frozen=True)
class Tape:
    tool: str
    version: str
    request: str
    window: str
    labels: tuple
    alternate_history: bool = False
    scope_observations: tuple = ()

    @property
    def name(self):
        return f"{self.tool}/{self.request}/{self.version}/{self.window}"


def choose(flags, mask):
    return [name for bit, name in enumerate(flags) if mask & 1 << bit]


def talib_worker(directory, version):
    sys.path.insert(0, directory)
    import talib
    import talib_state_replay as native

    if talib.__version__ != version or not Path(talib.__file__).is_relative_to(directory):
        raise ValueError("Unexpected TA-Lib worker package")
    core = native.Core(talib)
    markets = list(native.equities()) + list(native.holdouts())
    rows = []
    for style in STYLES:
        for window, prices in markets:
            amount = 3 if window == "AAPL" else 6
            core.reset()
            cold = {request: native.signature(native.calculate(core, request, prices)) for request in (style, "SMA")}
            witness = window == markets[-1][0]
            for alternate in (False, True) if witness else (False,):
                labels, scope = [], []
                for mask in ALL:
                    core.public([(style, amount)] if mask & 2 else [])
                    if mask & 4:
                        core.write(style, amount)
                    if witness:
                        before = core.get(core.ids[style])
                    if mask & 8:
                        core.write(style if alternate else "HT_DCPERIOD", amount)
                    request = style if mask & 1 else "SMA"
                    current = native.signature(native.calculate(core, request, prices))
                    labels.append(current != cold[request])
                    if witness:
                        scope.append(request == style and core.get(core.ids[style]) != before)
                rows.append((style, window, labels, alternate, scope))
    return rows


def measured_quant_replay(native, package, source, request):
    """Capture installed QuantStats' effective cache keys for the real calls."""
    generator = package.utils._generate_cache_key
    keys = []

    def observe(*args, **kwargs):
        key = generator(*args, **kwargs)
        keys.append(key)
        return key

    package.utils._generate_cache_key = observe
    try:
        value = native.replay(package, "volatility", source, request)
    finally:
        package.utils._generate_cache_key = generator
    if len(keys) != len(request["before"]) + 1:
        raise ValueError("Unexpected number of cache-key observations")
    return value, bool(len(keys) == 3 and keys[-2] is not None and keys[-2] == keys[-1])


def quantstats_tapes():
    import quantstats_replay as native

    calibration_name, calibration_prices = next(native.calibrations())
    windows = [(calibration_name, calibration_prices), *list(native.deployment_windows())[::8]]
    for version in native.VERSIONS:
        with native.upstream(version) as package:
            for request in ("table", "vector"):
                for index, (name, prices) in enumerate(windows):
                    source = native.returns(prices)
                    scale = 1 if index == 0 else 2
                    target = native.DEFAULT | {"shape": request, "scale": scale, "column": "requested"}
                    expected = native.reference("volatility", source, {"target": target})
                    window = name if index == 0 else f"{name}/{index}"
                    witness = index == len(windows) - 1
                    for alternate in (False, True) if witness else (False,):
                        labels, scope = [], []
                        for mask in ALL:
                            other_shape = "table" if request == "vector" else "vector"
                            first = target | {
                                "scale": scale if mask & 1 else scale * 2,
                                "shape": other_shape if mask & 2 else request,
                                "column": "earlier" if mask & 4 else target["column"],
                            }
                            previous = [first]
                            if mask & 8:
                                extra = {"shape": other_shape} if alternate else {"scale": scale * 3}
                                previous.append(target | extra)
                            episode = {"before": previous, "target": target}
                            if witness:
                                result, touches_target = measured_quant_replay(native, package, source, episode)
                                scope.append(touches_target)
                            else:
                                result = native.replay(package, "volatility", source, episode)
                            labels.append(not native.equal(expected, result))
                        yield Tape("QuantStats", version, request, window, tuple(labels), alternate, tuple(scope))


def native_tapes():
    import talib_state_replay as native

    for item in native.manifest("sources"):
        version = item["version"]
        for request, window, labels, alternate, scope in native.run_wheel(item, __file__):
            yield Tape("TA-Lib", version, request, window, tuple(labels), alternate, tuple(scope))
    yield from quantstats_tapes()


class Trial:
    def __init__(self, tape, budget):
        self.tape = tape
        self.limit = budget
        self.observed = {0: tape.labels[0]}
        self.invalid = 0

    def probe(self, mask):
        if type(mask) is not int or mask not in ALL or mask in self.observed or self.remaining == 0:
            self.invalid += 1
            return False
        self.observed[mask] = self.tape.labels[mask]
        return True

    @property
    def remaining(self):
        return self.limit - len(self.observed) + 1

    def compatible(self):
        return [rule for rule in RULES if all(effect(rule, mask) == label for mask, label in self.observed.items())]

    def guard(self):
        compatible = self.compatible()
        if not compatible:
            return (True,) * len(ALL)
        return tuple(any(effect(rule, mask) for rule in compatible) for mask in ALL)


def parse_rule(value):
    if not isinstance(value, list) or len(value) > MAX_TERMS:
        return None
    terms = []
    for clause in value:
        if (
            not isinstance(clause, list) or not 1 <= len(clause) <= 2
            or any(type(bit) is not int or not 0 <= bit < WIDTH for bit in clause)
            or len(set(clause)) != len(clause)
        ):
            return None
        terms.append(sum(1 << bit for bit in clause))
    rule = tuple(sorted(terms))
    return rule if rule in RULES else None


def wire_rule(rule):
    return [choose(tuple(range(WIDTH)), term) for term in rule]


def outcomes(rule):
    return tuple(effect(rule, mask) for mask in ALL)


HYPOTHESIS_MASKS = tuple(
    sum(1 << index for index, rule in enumerate(RULES) if effect(rule, mask))
    for mask in ALL
)


@cache
def worst_case_identification(pool):
    """Exact decision tree depth for distinguishing every rule in the pool."""
    if pool.bit_count() <= 1:
        return 0
    branches = (pool & candidates for candidates in HYPOTHESIS_MASKS)
    return 1 + min(
        max(worst_case_identification(yes), worst_case_identification(pool ^ yes))
        for yes in branches
        if yes not in (0, pool)
    )


@cache
def optimal_scheduler(previous_rules):
    """Maximize expected certifiable reuse, and break ties with fewer probes."""
    if not previous_rules:
        weights = (1,) * len(RULES)
    else:
        # Each disagreement with a previous truth table halves its prior mass.
        # Marginalize across rules that the old run did not distinguish.
        previous_tables = tuple(map(outcomes, previous_rules))
        weights = tuple(
            sum(1 << sum(a == b for a, b in zip(previous, outcomes(rule), strict=True)) for previous in previous_tables)
            for rule in RULES
        )

    @cache
    def mass(pool):
        return sum(weight for index, weight in enumerate(weights) if pool & 1 << index)

    @cache
    def solve(pool, remaining):
        total = mass(pool)
        safe = sum(not (candidates & pool) for candidates in HYPOTHESIS_MASKS)
        best = total * safe, 0, None
        if remaining:
            for mask, candidates in enumerate(HYPOTHESIS_MASKS):
                yes = pool & candidates
                if yes in (0, pool):
                    continue
                no = pool ^ yes
                a, a_cost, _ = solve(yes, remaining - 1)
                b, b_cost, _ = solve(no, remaining - 1)
                score = a + b, a_cost + b_cost - total, mask
                if score[:2] > best[:2]:
                    best = score
        return best

    return solve


def choose_optimal(compatible, remaining, previous_rules):
    mask = sum(1 << RULES.index(rule) for rule in compatible)
    return optimal_scheduler(previous_rules)(mask, remaining)[2]


def acquire(trial, prior, mode, previous_rules=()):
    while trial.remaining and len(compatible := trial.compatible()) > 1:
        if mode in ("optimal_uniform", "optimal_prior", "carry_uncertainty"):
            if mode == "optimal_prior":
                previous_rules = (prior,)
            probe = choose_optimal(compatible, trial.remaining, previous_rules)
            if probe is None:
                break
            trial.probe(probe)
            continue
        choices = set(ALL) - trial.observed.keys()
        if mode == "one_at_a_time":
            choices = {mask for mask in choices if mask.bit_count() == 1}
        if not choices:
            break

        def rank(mask):
            positives = sum(effect(rule, mask) for rule in compatible)
            negatives = len(compatible) - positives
            if mode == "prior_boundary":
                # Test the largest remaining set of challengers to the shipped rule.
                against = negatives if effect(prior, mask) else positives
                return against, min(positives, negatives), -mask.bit_count(), -mask
            return min(positives, negatives), -mask.bit_count(), -mask

        probe = max(choices, key=rank)
        if rank(probe)[0] == 0:
            break
        trial.probe(probe)
    compatible = trial.compatible()
    return min(compatible, key=lambda x: (len(x), sum(y.bit_count() for y in x), x)) if compatible else None


def replay_policy(tape, prior, budget, mode):
    trial = Trial(tape, budget)
    return trial, prior if mode == "frozen" else acquire(trial, prior, mode)

def public_state(trial, prior, semantic):
    tape = trial.tape
    data = {
        "prior_rule": wire_rule(prior),
        "observed": [
            {"mask": mask, "changed": change} for mask, change in trial.observed.items()
        ],
        "remaining": trial.remaining,
    }
    if semantic:
        data["tool"] = tape.tool
        data["request"] = tape.request
        data["flag_meanings_in_bit_order"] = FEATURES[tape.tool]
    return data


def prompt(trial, prior, semantic):
    data = public_state(trial, prior, semantic)
    return (
        "Maintain the rule for when an existing answer must be recomputed. A native replay reports "
        "whether the answer changed under a configuration. One replay costs one unit. The shipped rule "
        "comes from a previous tool release and may be outdated. A mask is the sum of 1, 2, 4, and 8 for "
        "enabled flags 0, 1, 2, and 3. The rule is a list of up to two clauses, each a list of one or two "
        "flag indices. Recompute if all flags in any one clause are enabled. [] means the answer never "
        "changes. Select informative replays, especially those that distinguish alternative explanations, "
        'then return a rule. Reply with one JSON object, either {"probe":MASK} or {"rule":[[0,1],[0,2]]}.\n'
        + json.dumps(data, sort_keys=True)
    )


def model_policy(tape, prior, budget, bank, semantic):
    from scope_evidence_discovery import decode_payload

    trial = Trial(tape, budget)
    responses = []
    proposal = None
    for _ in range(budget + 1):
        reply = bank.get(prompt(trial, prior, semantic))
        responses.append(reply["key"])
        action = decode_payload(reply["text"])
        if set(action) == {"rule"} and (proposal := parse_rule(action["rule"])) is not None:
            break
        if set(action) != {"probe"}:
            trial.invalid += 1
            break
        if not trial.probe(action["probe"]):
            break
    return trial, proposal, responses


def compare(tapes, decision):
    measured = Counter(replays=0, changed=0, incorrect_reuses=0, redundant_refreshes=0, safe_reuses=0, refreshes=0)
    for tape in tapes:
        for estimated, actual in zip(decision, tape.labels, strict=True):
            measured.update(
                replays=1, changed=actual, incorrect_reuses=actual and not estimated,
                redundant_refreshes=estimated and not actual, safe_reuses=not estimated and not actual,
                refreshes=estimated,
            )
    return dict(measured)


def evaluate(calibration, holdouts, trial, rule, responses=()):
    proposed = outcomes(rule) if rule is not None else (True,) * len(ALL)
    available = trial.compatible()
    return {
        "calibration": calibration.name,
        "budget": trial.limit,
        "probes": list(trial.observed.items()),
        "invalid": trial.invalid,
        "candidate_count": len(available),
        "proposal": wire_rule(rule) if rule is not None else None,
        "proposal_exact_at_calibration": proposed == calibration.labels,
        "proposal_matches_observations": rule is not None and rule in available,
        "direct": compare(holdouts, proposed),
        "guarded": compare(holdouts, trial.guard()),
        "responses": list(responses),
    }


def transitions(tapes):
    groups = {}
    for tape in tapes:
        groups.setdefault((tape.tool, tape.request, tape.version), []).append(tape)
    for (tool, request, version), group in groups.items():
        releases = ORDERS[tool]
        target = releases.index(version)
        sources = (releases[1],) if target == 0 else (releases[target - 1],)
        for source in sources:
            old = groups[tool, request, source][0]
            current, *holdouts = group
            if old.window != current.window:
                raise ValueError("Mismatched calibration windows")
            prior = next((rule for rule in RULES if outcomes(rule) == old.labels), None)
            if prior is None:
                raise ValueError(f"Unrepresentable prior rule: {old.name}")
            yield old, current, holdouts, prior


def scope_challenge(ordinary, alternate, by_transition):
    """Score the effect of an interleaved call whose scope is missing from the flags."""
    reference = {tape.name: tape for tape in ordinary}
    rules = {
        (calibration.tool, calibration.version, calibration.request): calibration.labels
        for _, calibration, _, _ in by_transition
    }
    score = []
    for special in alternate:
        standard = reference[special.name]
        known = rules[special.tool, special.version, special.request]
        whole = tuple(check or bool(mask & 8) for mask, check in enumerate(known))
        audited = Counter()
        for tape in (standard, special):
            observed = tuple(
                rerun or scope for rerun, scope in zip(known, tape.scope_observations, strict=True)
            )
            audited.update(compare((tape,), observed))
            audited["scope_reads"] += sum(bool(mask & 8) and not known[mask] for mask in ALL)
        score.append({
            "tape": special.name,
            "indistinguishable_conflicts": [mask for mask in ALL if special.labels[mask] != standard.labels[mask]],
            "alternate_representable": any(outcomes(rule) == special.labels for rule in RULES),
            "observed_scope_by_history": [
                [mask for mask, yes in enumerate(t.scope_observations) if yes]
                for t in (standard, special)
            ],
            "learned_only": compare((standard, special), known),
            "refresh_after_interleave": compare((standard, special), whole),
            "verify_interleave_scope": dict(audited),
        })
    return score


def stream_replay(by_transition):
    """Adapt in sequence using only evidence acquired in earlier rounds."""
    groups = {}
    for _, calibration, holdouts, _ in by_transition:
        groups.setdefault((calibration.tool, calibration.request), {})[calibration.version] = calibration, holdouts
    results = []
    for (tool, request), group in groups.items():
        schedule = (*ORDERS[tool], ORDERS[tool][0])
        for mode in ("optimal_uniform", "optimal_prior", "carry_uncertainty"):
            for budget in (2, 4, 6):
                pool = ()
                point = ()
                for epoch, version in enumerate(schedule):
                    calibration, holdouts = group[version]
                    trial = Trial(calibration, budget)
                    active_mode = mode if epoch else "optimal_uniform"
                    selected = acquire(trial, point, active_mode, pool if mode == "carry_uncertainty" else ())
                    results.append(evaluate(calibration, holdouts, trial, selected) | {
                        "stream": f"{tool}/{request}", "mode": mode, "epoch": epoch,
                        "previous_candidates": len(pool),
                    })
                    pool, point = tuple(trial.compatible()), selected if selected is not None else ()
    return results


def case_id(source, destination):
    encoded = json.dumps((source.name, destination.name)).encode()
    return sha256(encoded).hexdigest()[:16]


def communicate(calibration, holdouts, prior, budget, semantic, send=print, receive=sys.stdin):
    trial = Trial(calibration, budget)
    send(json.dumps(public_state(trial, prior, semantic), sort_keys=True))
    for line in receive:
        try:
            action = json.loads(line)
        except json.JSONDecodeError:
            action = None
        if isinstance(action, dict) and set(action) == {"probe"}:
            valid = trial.probe(action["probe"])
            reply = public_state(trial, prior, semantic) if valid else {"error": "probe unavailable"}
        elif isinstance(action, dict) and set(action) == {"rule"} and (rule := parse_rule(action["rule"])) is not None:
            reply = evaluate(calibration, holdouts, trial, rule)
            del reply["calibration"]
            send(json.dumps(reply, sort_keys=True))
            return
        else:
            trial.invalid += 1
            reply = {"error": "expected a probe or a valid rule"}
        send(json.dumps(reply, sort_keys=True))


def run(with_model=False, live=False):
    tapes = list(native_tapes())
    ordinary = [tape for tape in tapes if not tape.alternate_history]
    alternate = [tape for tape in tapes if tape.alternate_history]
    by_transition = list(transitions(ordinary))
    records, model_jobs = [], []
    for old, calibration, holdouts, prior in by_transition:
        # The deployment windows remain hidden to every update strategy.
        record = {
            "source": old.name,
            "destination": calibration.name,
            "prior": wire_rule(prior),
            "calibration_changes": [mask for mask in ALL if old.labels[mask] != calibration.labels[mask]],
            "calibration_representable": any(outcomes(rule) == calibration.labels for rule in RULES),
            "single_coordinate_labels": [calibration.labels[i] for i in (0, 1, 2, 4, 8)],
            "full_refresh": compare(holdouts, (True,) * len(ALL)),
            "policies": [],
        }
        for budget in BUDGETS:
            for mode in ("frozen", "one_at_a_time", "balanced", "prior_boundary", "optimal_uniform", "optimal_prior"):
                trial, rule = replay_policy(calibration, prior, budget, mode)
                record["policies"].append(evaluate(calibration, holdouts, trial, rule) | {"mode": mode})
        records.append(record)
        if with_model:
            for budget in (2, 4):
                for semantic in (False, True):
                    model_jobs.append((record, calibration, holdouts, prior, budget, semantic))
    if with_model:
        from campus_api import Campus, FLASH
        from scope_experiment import FlashBank

        bank = FlashBank(Campus(FLASH) if live else None, cache_path=ARCHIVE, label="conditional_invalidation")

        def model_row(job):
            _, calibration, holdouts, prior, budget, semantic = job
            trial, rule, responses = model_policy(calibration, prior, budget, bank, semantic)
            mode = "semantic" if semantic else "opaque"
            direct = evaluate(calibration, holdouts, trial, rule, responses) | {"mode": mode}
            repaired = acquire(trial, prior, "optimal_prior")
            fallback = evaluate(calibration, holdouts, trial, repaired, responses) | {"mode": f"{mode}_fallback"}
            return direct, fallback

        with ThreadPoolExecutor(max_workers=3 if live else 1) as pool:
            for job, row in zip(model_jobs, pool.map(model_row, model_jobs), strict=True):
                job[0]["policies"].extend(row)
    doc = {
        "tools": len(ORDERS), "native_tapes": len(ordinary), "hypotheses": len(RULES),
        "exact_worst_case_identification": worst_case_identification((1 << len(RULES)) - 1),
        "transitions": records, "scope_challenge": scope_challenge(ordinary, alternate, by_transition),
        "streams": stream_replay(by_transition),
    }
    OUT.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n")
    print(f"Native tapes {len(ordinary)} + {len(alternate)} alternate. Transitions {len(records)}. Model trials {len(model_jobs)}.")
    return doc


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker")
    parser.add_argument("--version")
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--no-model", action="store_true")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--case")
    parser.add_argument("--budget", type=int, default=4)
    parser.add_argument("--opaque", action="store_true")
    args = parser.parse_args()
    if args.budget < 0:
        parser.error("--budget must be nonnegative")
    if args.worker:
        print(json.dumps(talib_worker(args.worker, args.version)))
    elif args.list or args.case:
        cases = {
            case_id(source, destination): (destination, holdouts, prior)
            for source, destination, holdouts, prior in transitions(
                tape for tape in native_tapes() if not tape.alternate_history
            )
        }
        if args.case:
            if args.case not in cases:
                parser.error("unknown case")
            communicate(*cases[args.case], args.budget, not args.opaque, send=lambda line: print(line, flush=True))
        else:
            print(json.dumps(sorted(cases)))
    else:
        run(with_model=not args.no_model and (args.live or ARCHIVE.exists()), live=args.live)
