"""Fit dispatch rules on known releases and compare genuine connected release lifecycles."""

import argparse
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import product
import sqlite3

from receipt_interface_repair import scalar
import vintage_budget_learning as transfer
import vintage_lifecycle_engine as lifecycle
import vintage_lifecycle_writer as author
import vintage_notice_bench as notice
import vintage_paired_experiment as paired
import vintage_stream_data as data

writers = author.files
MANIFEST = writers.PROTOCOL.with_name("vintage_lifecycle_sources.json")
FROZEN = writers.OUT / "vintage_lifecycle_selection.json"
OUT = writers.OUT / "vintage_lifecycle_evaluation.json.gz"
SUMMARY = writers.OUT / "vintage_lifecycle_summary.json"
SEAL = writers.OUT / "vintage_lifecycle_sha256.json"
DEMANDS = {
    "repeat_local": ("repeat", "concentrated", "repeat", "concentrated", "repeat", "concentrated"),
    "widening": ("concentrated", "spread", "spread", "concentrated", "spread", "spread"),
    "switching": ("spread", "repeat", "concentrated", "spread", "repeat", "spread"),
}
CONTRACTS = {
    "cheap": (16, 16, 16, 16, 16, 16, 16),
    "steady": (64, 64, 64, 64, 64, 64, 64),
    "restrict": (64, 160, 0, 16, 64, 160, 0),
    "relief": (64, 16, 64, 160, 16, 0, 16),
}
HORIZONS = {"repeat": 12, "concentrated": 16, "spread": 32}


class SqlPolicy:
    def __init__(self, output):
        self.db = sqlite3.connect(":memory:")
        self.error = None
        try:
            if not isinstance(output, dict) or set(output) != {"action"}:
                raise ValueError("Expected one lifecycle action expression")
            return_sql = "".join(scalar(output["action"], {":" + f for f in author.FIELDS}))
            self.query = "SELECT (" + return_sql + ")"
            self.db.execute("EXPLAIN " + self.query, dict.fromkeys(author.FIELDS, 0))
        except (ValueError, sqlite3.Error) as exc:
            self.error = str(exc)

    def __call__(self, view):
        if self.error is None:
            try:
                return self.db.execute(self.query, view).fetchone()[0]
            except sqlite3.Error:
                pass
        return None

    def close(self):
        self.db.close()


def index_or_local(s):
    return int(s["retained"] * data.POINT >= 2 * s["notice"] and s["first_overlap"] >= 2)


def condition(current, memory, exposure):
    def decide(s):
        price, advertised = s["price"], s["next_price"]
        if 0 < price <= current:
            return 2
        uncertain = advertised == -1
        expensive = advertised == 0 or advertised >= 128
        uncovered = s["retained"] * 100 <= memory * s["available"]
        if (0 < price <= 64 and uncovered and (expensive or uncertain)
                and max(s["first_span"], s["prior_span"]) >= exposure):
            return 2
        if s["retained"] * 2 >= s["available"] or not price:
            return index_or_local(s)
        return 3
    return decide


def candidates():
    yield "regional", lambda _: 0
    yield "change_index", lambda _: 1
    yield "snapshot", lambda s: 2 if s["price"] else 0
    yield "local_break_even", lambda s: 3 if s["price"] else 0
    for price, memory, exposure in product((16, 32), (20, 40, 60), (8, 16, 32, 64)):
        yield f"threshold/{price}/{memory}/{exposure}", condition(price, memory, exposure)


def source_editions(held):
    if held:
        manifest = writers.files.load(MANIFEST)
        if (manifest["selection_sha256"] != writers.files.sha(FROZEN.read_bytes())
                or manifest["model_programs_sha256"] != writers.files.sha(author.FROZEN.read_bytes())):
            raise ValueError("Receiver acquisition did not follow the frozen policy selection")
        for code, entries in manifest["sources"].items():
            yield code.lower(), [transfer.available_series(item, code) for item in entries]
    else:
        manifest = writers.files.load(paired.source.MANIFEST)
        yield "ihyq", [paired.source.qna(piece) for piece in manifest["qna"]]
        business = writers.files.load(notice.MANIFEST)
        yield "a25m", [notice.business(piece) for piece in business["editions"]]


def prepare_lifecycle(snapshots, demand, seed, tariff):
    schedule = DEMANDS[demand]
    offers = CONTRACTS[tariff]
    phases = []
    initial = None
    for i, (older, current) in enumerate(zip(snapshots, snapshots[1:])):
        prev = {k: x.value for k, x in next(iter(older.series.values())).items()}
        visible = {k: x.value for k, x in next(iter(current.series.values())).items()}
        candidates_ = []
        for _, keys, _, _, extension in paired.windows(older, current):
            candidates_.append((keys, keys))
            if extension:
                candidates_.append((keys, keys + (keys[-1] + 1,)))
        family = schedule[i]
        requests, legacy = data.schedule(candidates_, family, seed)
        if initial is None:
            initial = data.earlier_reads(prev, legacy)
        phases.append(lifecycle.Phase(older.release, current.release, prev, visible,
                                      tuple(requests[:HORIZONS[family]]), offers[i]))
    return lifecycle.Lifecycle(phases, initial, offers[len(phases)])


def cases(held):
    for alias, snapshots in source_editions(held):
        for demand, seed, tariff in product(DEMANDS, data.SEEDS, CONTRACTS):
            yield f"{alias}/{demand}/{seed}/{tariff}", prepare_lifecycle(snapshots, demand, seed, tariff)


def fit(models):
    fitters = dict(candidates())
    options = {**fitters, **{"model/" + k: m for k, m in models.items()}}
    regret = defaultdict(Fraction)
    for _, world in cases(False):
        truth = world.solve()
        for explain in ("hidden", "announced"):
            for label, fn in options.items():
                out = world.play(fn, explain)["prefix_cost"]
                for n, value in out.items():
                    optimal = truth[n][0]
                    regret[label] += Fraction(value - optimal, max(1, optimal))
    threshold_only = [x for x in fitters if x.startswith("threshold/")]
    learned = min(threshold_only, key=lambda k: (regret[k], k))
    legal_models = [k for k, m in models.items() if m.error is None]
    selected_model = min(legal_models, key=lambda k: (regret["model/" + k], k)) if legal_models else None
    answer = dict(fitted=learned, selected_model=selected_model,
                  exact_development_regret={k: str(v) for k, v in regret.items()},
                  protocol_sha256=writers.files.sha(author.PROTOCOL.read_bytes()))
    if FROZEN.exists() and writers.files.load(FROZEN) != answer:
        raise ValueError("Policy selection differs from its frozen record")
    writers.files.save(FROZEN, answer)
    return answer


def branch_ambiguity(scenarios):
    """Hold the first observed decision fixed while later contract prices change."""
    output = {}
    for name, world in scenarios.items():
        if not name.endswith("/restrict"):
            continue
        alt = scenarios[name.removesuffix("/restrict") + "/relief"]
        now = world.public(0, world.start, "hidden")
        if now != alt.public(0, alt.start, "hidden"):
            raise ValueError("The matched initial observation was not held fixed")
        last = len(world.phases)
        labels = {}
        for branch, replay in (("restrict", world), ("relief", alt)):
            rewards = {}
            for a in lifecycle.legal(replay.phases[0]):
                after = replay.transition(0, replay.start, a)
                rewards[str(a)] = after.cash + replay.optimum(1, last, after.observed)[0]
            low = min(rewards.values())
            labels[branch] = dict(costs=rewards, optimum=low,
                                  optimal_actions=[k for k, amount in rewards.items() if amount == low])
        alternatives = ("restrict", "relief")
        worst_regret = min(max(labels[p]["costs"][str(a)] - labels[p]["optimum"] for p in alternatives)
                           for a in lifecycle.legal(world.phases[0]))
        output[name] = dict(hidden_observation=now, forked=labels, minimax_excess=worst_regret)
    return output


def replay(models, selection):
    fixed = dict(candidates())
    policies = {k: fixed[k] for k in ("regional", "change_index", "snapshot", "local_break_even")}
    policies["fitted"] = fixed[selection["fitted"]]
    policies.update({"model/" + k: m for k, m in models.items()})
    if selection["selected_model"]:
        policies["promoted"] = models[selection["selected_model"]]
    scenarios = dict(cases(True))
    totals, schema, scores = defaultdict(Counter), {}, {}
    for name, world in scenarios.items():
        opt = world.solve()
        for n in (1, 2):
            slow = lifecycle.small_oracle(world, n, product(*(lifecycle.legal(p) for p in world.phases[:n])))
            if slow != opt[n]:
                raise ValueError("Independent enumeration disagrees with dynamic programming")
        code, demand, _, tariff = name.split("/")
        schema[name] = dict(releases=[p.current_version for p in world.phases],
                            queries=[len(p.requests) for p in world.phases],
                            snapshot_tariffs=[p.price for p in world.phases],
                            legacy_cost=world.initial.cost)
        scores[name] = dict(oracle=opt, treatments={})
        for explain in lifecycle.OBSERVATION:
            result = {k: world.play(fn, explain) for k, fn in policies.items()}
            scores[name]["treatments"][explain] = result
            for n, (minimum, _) in opt.items():
                for key in (f"{code}/{explain}/{n}", f"all/{explain}/{n}",
                            f"tariff/{tariff}/{explain}/{n}", f"demand/{demand}/{explain}/{n}"):
                    b = totals[key]
                    b["walks"] += 1
                    b["oracle_cost"] += minimum
                    for method, cell in result.items():
                        observed = cell["prefix_cost"][n]
                        if observed < minimum:
                            raise ValueError("An online action escaped the certified oracle menu")
                        b[method] += observed
                        b[method + "/snapshots"] += sum(step["ledger"].get("snapshot", 0) for i, step in cell["trace"].items() if i <= n)
                        b[method + "/invalid"] += sum(e["invalid"] for i, e in cell["trace"].items() if i <= n)
    return dict(paths=scores, totals=totals, schedules=schema, causal_forks=branch_ambiguity(scenarios))


def fingerprints():
    manifest = writers.files.load(MANIFEST)
    docs = [paired.source.RAW / p["file"] for group in manifest["sources"].values() for p in group]
    paths = [MANIFEST, author.PROTOCOL, author.CACHE, author.FROZEN, FROZEN, OUT, SUMMARY,
             transfer.SEAL, *docs, *(writers.ROOT / x for x in ("vintage_lifecycle_writer.py",
                                                                 "vintage_lifecycle_engine.py", "vintage_lifecycle_experiment.py",
                                                                 "vintage_lifecycle_download.py"))]
    return {str(p.relative_to(writers.ROOT)): writers.files.sha(p.read_bytes()) for p in paths}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--fit", action="store_true")
    mode.add_argument("--record", action="store_true")
    args = parser.parse_args()
    author.freeze(False)
    edited = writers.files.load(author.FROZEN)["proposals"]
    models = {k: SqlPolicy(v["source"]) for k, v in edited.items()}
    try:
        selected = fit(models)
        print(f"Frozen {selected['fitted']} and model {selected['selected_model']}", flush=True)
        if not args.fit:
            result = replay(models, selected)
            writers.files.save(OUT, dict(selection=selected, **result))
            writers.files.save(SUMMARY, dict(selection=selected, totals=result["totals"],
                                             causal_forks=result["causal_forks"]))
            hashes = fingerprints()
            if args.record:
                if SEAL.exists():
                    raise ValueError("Lifecycle reference already exists")
                writers.files.save(SEAL, hashes)
            elif SEAL.exists() and writers.files.load(SEAL) != hashes:
                raise ValueError("Lifecycle offline reproduction changed")
            print(f"Verified {len(result['paths'])} lifecycles and {len(result['causal_forks'])} matched-price forks")
    finally:
        for model in models.values():
            model.close()
