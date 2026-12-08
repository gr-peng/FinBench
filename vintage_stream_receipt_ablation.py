"""Test proof-directed version probes and old-cache layouts using public ONS release traces."""

import argparse
from collections import Counter, defaultdict
from dataclasses import replace
from itertools import islice, product

import vintage_budget_learning as transfer
import vintage_stream_data as data
import vintage_stream_engine as engine
import vintage_stream_experiment as experiment

writers = data.writers
PROTOCOL = writers.PROTOCOL.with_name("vintage_stream_receipt_ablation.json")
OUT = writers.OUT / "vintage_stream_receipt_ablation.json"
SEAL = writers.OUT / "vintage_stream_receipt_sha256.json"
LAYOUTS = ("both", "raw_only", "counts_only", "neither")


class ProofDirected(engine.Stream):
    def run(self, request):
        self.request = request
        return super().run(request)

    def best_region(self, unknown):
        conventional, available = super().best_region(unknown)
        q = self.request
        if not self.strategy.use_prior or (q.old_keys, q.band) not in self.earlier.receipts:
            return conventional, available
        best_alternative = min(data.ANSWER, len(unknown) * data.POINT)
        exact_regions = sorted({k // data.BLOCK_SIZE * data.BLOCK_SIZE for k in q.old_keys
                                if k in unknown and k not in self.verified_equal} - self.blocks)
        if self.fees.block >= best_alternative or not exact_regions:
            return conventional, available
        current = self.possible(q)
        for b in exact_regions:
            keys = set(range(b, b + data.BLOCK_SIZE))
            if any(self.raw[k] != self.old_cache[k] for k in keys & self.raw.keys() & self.old_cache.keys()):
                continue
            old_equal = self.verified_equal
            old_raw = self.raw
            self.verified_equal = old_equal | keys
            self.raw = {**{k: v for k, v in self.old_cache.items() if k in keys}, **old_raw}
            try:
                projected = self.possible(q)
                without_count = self.possible(q, use_prior=False)
            finally:
                self.verified_equal = old_equal
                self.raw = old_raw
            if current.bit_count() > 1 and projected.bit_count() == 1 and without_count.bit_count() > 1:
                self._proof_target = b
                return b, best_alternative // data.POINT
        return conventional, available

    def check_region(self, block, request):
        aimed = getattr(self, "_proof_target", None) == block
        if aimed:
            self._proof_target = None
            self.metrics["proof_checks"] += 1
        negative_before = self.metrics["regions_changed"]
        super().check_region(block, request)
        if aimed and self.metrics["regions_changed"] > negative_before:
            self.metrics["negative_proof_checks"] += 1


def memory(original, layout):
    return replace(original, raw=original.raw if layout in ("both", "raw_only") else {},
                   receipts=original.receipts if layout in ("both", "counts_only") else {})


def run_actor(chosen, source, earlier, requests, fees):
    if chosen == "directed":
        actor = ProofDirected(source, earlier, fees, engine.REGIONAL)
    else:
        flags = engine.REGIONAL if chosen == "old_answer" else engine.STRATEGIES["regional_no_old_answer"]
        actor = engine.Stream(source, earlier, fees, flags)
    out = {}
    for i, request in enumerate(requests, 1):
        actor.run(request)
        if i in data.PREFIXES or i == len(requests):
            out[str(i)] = dict(actor.metrics, cost=actor.cost)
    if actor.metrics["unsupported"] or actor.metrics["wrong"]:
        raise ValueError("Regional evidence did not certify the business result")
    return out


def workloads():
    yield from islice(data.editions(), 2)
    yield from transfer.receivers()


def experiment_rows():
    prices = ("main", "regional_standard", "regional_expensive")
    for native, old, new, windows in workloads():
        for shape, seed in product(data.FAMILIES, data.SEEDS):
            reqs, independent = data.schedule(windows, shape, seed)
            repeated = list(dict.fromkeys(r.old_keys for r in reqs))[:16]
            source = engine.Source(old, new)
            for label, candidates in (("independent", independent), ("repeated_customer", repeated)):
                earlier = data.earlier_reads(old, candidates)
                for tier, layout, policy in product(prices, LAYOUTS, ("raw_heuristic", "old_answer", "directed")):
                    store = memory(earlier, layout)
                    result = run_actor(policy, source, store, reqs, experiment.MENUS[tier])
                    yield native, shape, seed, label, tier, layout, policy, len(store.raw), len(store.receipts), earlier.cost, result


def run():
    totals = defaultdict(Counter)
    walks = {}
    for native, shape, seed, alignment, tariff, layout, method, raw, cert, earlier, row in experiment_rows():
        walk = f"{native}/{shape}/{seed}/{alignment}/{tariff}/{layout}/{method}"
        walks[walk] = dict(raw_retained=raw, counts_retained=cert, old_cost=earlier, evaluated=row)
        for n, rec in row.items():
            key = f"{shape}/{alignment}/{tariff}/{layout}/{n}/{method}"
            totals[key].update(rec)
            totals[key]["traces"] += 1
    writers.files.save(OUT, dict(totals=totals, walks=walks))
    return len(walks)


def signatures():
    paths = [OUT, PROTOCOL, transfer.SEAL, experiment.SEAL, writers.ROOT / "vintage_stream_receipt_ablation.py"]
    return {str(p.relative_to(writers.ROOT)): writers.files.sha(p.read_bytes()) for p in paths}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    n = run()
    checks = signatures()
    if args.record:
        if SEAL.exists():
            raise ValueError("Receipt acquisition reference already exists")
        writers.files.save(SEAL, checks)
    elif SEAL.exists() and writers.files.load(SEAL) != checks:
        raise ValueError("Receipt acquisition replay differs")
    print(f"Replayed {n} tariffs, retention layouts and workload combinations")
