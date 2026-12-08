"""Score frozen acquisition policies and trained decision trees on independent archive publishers."""

import argparse
from collections import Counter, defaultdict
from functools import lru_cache

import vintage_probe as sim
import vintage_probe_data as data
import vintage_probe_repair as second
import vintage_probe_writer as writers

OUT = writers.OUT / "vintage_probe_evaluation.json.gz"
SUMMARY = writers.OUT / "vintage_probe_summary.json"
SEAL = writers.OUT / "vintage_probe_sha256.json"
FEES = tuple(writers.files.load(writers.PROTOCOL)["prices"])


def counts(target, observation, multiplicity):
    for key, number in observation.items():
        target[key] += number * multiplicity


def evaluate(policy, g, w, q, fee, guard=False):
    if policy == "exact_for_all":
        trace = []
        result = sim.run(sim.exact_or_probe, g, w, 0, fee, trace=trace)
        action = trace[-1]["action"]
        if result["full"] or result["unsupported"] or result["wrong"]:
            raise ValueError("Clock-first control failed to recover a certified date")
        tick = action - 100 if action else 0
        if q:
            result["wrong"] = int(300 + int(tick >= q) != sim.oracle_by_transitions(w, g, q))
        return result
    if policy == "minimum":
        cells = sim.minimum_cost(g, w, q, g + 1)
        full = int(cells > fee)
        return dict(requests=1, wrong=0, unsupported=0, invalid=0, protected=0,
                    cells=0 if full else cells, full=full, cost=min(cells, fee))
    return sim.run(policy, g, w, q, fee, guard=guard)


def score_one(policy, datasets, *, guard=False, verification=False):
    @lru_cache(maxsize=None)
    def play(g, w, q, fee):
        return evaluate(policy, g, w, q, fee, guard)

    panels = {}
    for name, panel in datasets.items():
        totals = defaultdict(Counter)
        for (g, w), n in panel.patterns().items():
            for q in sim.cutoffs(g):
                caller = "alert" if q else "exact"
                for fee in FEES:
                    counts(totals[f"{fee}/{caller}"], play(g, w, q, fee), n)
        panels[name] = dict(totals)
    synthetic = {}
    if verification:
        for g in data.GAPS:
            totals = Counter()
            for w in range(1 << g):
                for q in range(g + 1):
                    for fee in FEES:
                        counts(totals, play(g, w, q, fee), 1)
            synthetic[str(g)] = totals
    return dict(error=getattr(policy, "error", None), panels=panels, synthetic=synthetic)


def cluster_comparisons(panels, trained, uniform):
    methods = {"clock": "exact_for_all", "descending": sim.exact_or_probe,
               "ascending": lambda s: sim.exact_or_probe(s, ascending=True),
               "trained": trained, "uniform": uniform,
               "fee_gate": lambda s: sim.exact_or_probe(s, limit=True)}
    @lru_cache(maxsize=None)
    def costs(g, w, method):
        return sum(evaluate(methods[method], g, w, q, 4)["cost"] for q in sim.cutoffs(g) if q)

    output = {}
    for name, panel in panels.items():
        pairs = {}
        for left, right in (("descending", "clock"), ("ascending", "descending"),
                            ("trained", "uniform"), ("trained", "fee_gate")):
            stats = Counter()
            for hist in panel.periods.values():
                delta = sum(n * (costs(g, w, left) - costs(g, w, right)) for (g, w), n in hist.items())
                stats["cheaper" if delta < 0 else "costlier" if delta > 0 else "tied"] += 1
                stats["delta_cost"] += delta
            pairs[left + "_vs_" + right] = stats
        output[name] = pairs
    return output


def experiment():
    panels = data.datasets()
    raw = writers.files.load(writers.FROZEN)
    repaired = writers.files.load(second.FROZEN)
    if raw["protocol_sha256"] != writers.files.sha(writers.PROTOCOL.read_bytes()):
        raise ValueError("Changed first-stage protocol")
    if (repaired["parents_sha256"] != writers.files.sha(writers.FROZEN.read_bytes()) or
            repaired["registration_sha256"] != writers.files.sha(second.REGISTRATION.read_bytes())):
        raise ValueError("Changed second-stage protocol or parent")
    candidates = {f"initial/{k}": v["source"] for k, v in raw["proposals"].items()}
    candidates.update({f"second/{k}": v["source"] for k, v in repaired["proposals"].items()})
    trained = sim.LearnedTree(panels["dev_cpi"].patterns())
    uniform = sim.LearnedTree({})
    controls = {"full": lambda s: sim.FULL, "exact_for_all": "exact_for_all",
                "descending": sim.exact_or_probe, "ascending": lambda s: sim.exact_or_probe(s, ascending=True),
                "fee_gate": lambda s: sim.exact_or_probe(s, limit=True), "minimum": "minimum",
                "cpi_tree": trained, "uniform_tree": uniform}
    scores = {k: score_one(policy, panels) for k, policy in controls.items()}
    for key, obj in {"parent": {"action": writers.PARENT}, **candidates}.items():
        policy = sim.SqlPolicy(obj)
        try:
            scores[key] = score_one(policy, panels, verification=True)
            if key.startswith("initial/"):
                scores["guard/" + key] = score_one(policy, panels, guard=True, verification=True)
        finally:
            policy.close()
    coverage = {k: v.coverage() for k, v in panels.items()}
    audit = sim.check_certificates(data.GAPS)
    comparison = cluster_comparisons(panels, trained, uniform)
    result = dict(coverage=coverage, certificate_checks=audit, scores=scores, paired_periods=comparison)
    writers.files.save(OUT, result)
    compact = {}
    # Restricted to post-test-estimate periods, with the same display precision for each archive.
    for key, rec in scores.items():
        agg = {scope: Counter() for scope in ("exact", "alert")}
        for panel in ("eu/published_display", "ea/published_display"):
            for scope in agg:
                agg[scope].update(rec["panels"][panel]["4/" + scope])
        synthetic = sum((Counter(x) for x in rec["synthetic"].values()), Counter())
        compact[key] = dict(exact=agg["exact"], alert=agg["alert"],
                            synthetic_wrong=synthetic.get("wrong", 0) if rec["synthetic"] else None,
                            synthetic_unsupported=synthetic.get("unsupported", 0) if rec["synthetic"] else None)
    writers.files.save(SUMMARY, dict(post_test_display_fee4=compact, coverage=coverage, certificate_checks=audit,
                                    paired_fee4=comparison))
    return result


def signatures():
    paths = [writers.PROTOCOL, data.MANIFEST, second.REGISTRATION, writers.FROZEN, writers.CACHE, second.FROZEN,
             second.RESPONSES, *data.vint.MANIFESTS, *(data.vint.RAW / p for p in data.vint.NAMES.values()),
             *(data.vint.RAW / p["file"] for p in writers.files.load(data.MANIFEST)["panels"].values()),
             *(writers.ROOT / p for p in ("vintage_probe.py", "vintage_probe_writer.py", "vintage_probe_repair.py",
                                          "vintage_probe_data.py", "vintage_probe_experiment.py")), OUT, SUMMARY]
    return {str(p.relative_to(writers.ROOT)): data.vint.codec.itch.digest(p) for p in paths}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--record", action="store_true")
    args = p.parse_args()
    writers.freeze(False)
    second.freeze(False)
    result = experiment()
    sig = signatures()
    if args.record:
        if SEAL.exists():
            raise ValueError("Reference already exists")
        writers.files.save(SEAL, sig)
    elif SEAL.exists() and sig != writers.files.load(SEAL):
        raise ValueError("Vintage-probe replay fingerprints differ")
    print(f"Verified {len(result['scores'])} policies on {len(result['coverage'])} archive panels; {len(sig)} fingerprints")
