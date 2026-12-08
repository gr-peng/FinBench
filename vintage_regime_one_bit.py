"""Select a one-bit archival receipt and measure where any receipt would be insufficient."""

import argparse
from collections import Counter, defaultdict
from decimal import Decimal
from functools import lru_cache
from itertools import product

import vintage_gdpnow_transfer as atlanta
import vintage_probe_writer as writers
import vintage_regime_experiment as study
import vintage_regime_migration as migrate
import vintage_regime_monitor as monitor

PROTOCOL = writers.PROTOCOL.with_name("vintage_regime_one_bit.json")
SELECTED = writers.OUT / "vintage_regime_one_bit_frozen.json"
OUT = writers.OUT / "vintage_regime_one_bit.json"
SEAL = writers.OUT / "vintage_regime_one_bit_sha256.json"
FEE = 4
BITS = ("zero", "count_parity", "bought_midpoint", "any_flat", "any_contraction",
        "flat_midpoint", "differs_from_left", "two_labels")
LAYOUTS = (*BITS, "full_transcript")


def receipt(world):
    old, positions, _, _ = migrate.legacy(world, 0, FEE)
    ordered = tuple(sorted(positions))
    values = [world[i] for i in ordered]
    mid = (len(world) - 1) // 2
    bits = (0, old % 2, int(mid in ordered), int(1 in values), int(0 in values),
            int(mid in ordered and world[mid] == 1), int(any(x != world[0] for x in values)),
            int(len(set(values)) > 1))
    return (world[0], world[-1], old), bits, tuple(zip(ordered, values))


class Possibilities:
    def __init__(self, worlds):
        self.worlds = worlds
        self.answer = tuple({monitor.actual(w, q) for w in worlds} for q in (0, 2))
        self.options = tuple(set(vs) for vs in zip(*worlds))
        self.children = {}

    def read(self, i, v):
        key = i, v
        if key not in self.children:
            self.children[key] = Possibilities([w for w in self.worlds if w[i] == v])
        return self.children[key]

    def run(self, world, q):
        index = bool(q)
        bought = 0
        node = self
        while len(node.answer[index]) > 1:
            unknown = [i for i, domain in enumerate(node.options) if len(domain) > 1]
            if len(unknown) > FEE:
                return bought + FEE, False, monitor.actual(world, q)
            shape = tuple(next(iter(v)) if len(v) == 1 else monitor.UNKNOWN for v in node.options)
            i = monitor.middle(shape, unknown)
            node = node.read(i, world[i])
            bought += 1
        return bought, bought == 0, next(iter(node.answer[index]))


def compile_decoders():
    decoders = {}
    for g in study.GAPS:
        blocks = {k: defaultdict(list) for k in LAYOUTS}
        for world in product(range(3), repeat=g + 1):
            known, bits, transcript = receipt(world)
            for key, bit in zip(BITS, bits):
                blocks[key][known, bit].append(world)
            blocks["full_transcript"][known, transcript].append(world)
        decoders[g] = {k: {key: Possibilities(worlds) for key, worlds in block.items()} for k, block in blocks.items()}
    return decoders


def exhaustive(decoders):
    output = {}
    for g, layouts in decoders.items():
        table = {}
        for name, groups in layouts.items():
            scores = Counter()
            for node in groups.values():
                for q in (0, 2):
                    uncertain = len(node.answer[bool(q)]) > 1
                    scores[f"{q}/ambiguous_receipts"] += uncertain
                    scores[f"{q}/worlds_in_ambiguous_receipts"] += uncertain * len(node.worlds)
                    for w in node.worlds:
                        _, _, answer = node.run(w, q)
                        if answer != monitor.actual(w, q):
                            raise ValueError("Decoded receipt proposed an incorrect answer")
                        scores[f"{q}/verified"] += 1
            table[name] = scores
        output[str(g)] = table
    return output


def scorer(decoders):
    @lru_cache(maxsize=32768)
    def play(world, layout, q):
        known, bits, full = receipt(world)
        saved = full if layout == "full_transcript" else bits[BITS.index(layout)]
        node = decoders[len(world) - 1][layout][known, saved]
        cost, immediate, answer = node.run(world, q)
        if answer != monitor.actual(world, q):
            raise ValueError("Archive replay disagreed with actual category history")
        return cost, immediate, len(node.answer[bool(q)]) > 1

    def score(patterns):
        reports = defaultdict(Counter)
        for world, n in patterns.items():
            for q in (0, 2):
                for name in LAYOUTS:
                    cost, immediate, uncertain = play(world, name, q)
                    r = reports[f"{q}/{name}"]
                    r["requests"] += n
                    r["cost"] += n * cost
                    r["immediate"] += n * immediate
                    r["ambiguous"] += n * uncertain
        return reports
    return score, play


def forecast_patterns():
    count = Counter()
    for values in atlanta.releases().values():
        levels = tuple(atlanta.classify(x, Decimal("0.25")) for _, x, _ in values[:13])
        for g in study.GAPS:
            for i in range(len(levels) - g):
                count[levels[i:i + g + 1]] += 1
    return count


def run():
    decoders = compile_decoders()
    score, play = scorer(decoders)
    british, *_ = study.histories(study.ons())
    training = score(british["through_2023"])
    costs = {b: sum(training[f"{q}/{b}"]["cost"] for q in (0, 2)) for b in BITS}
    selected = min(BITS, key=costs.__getitem__)
    freeze = dict(selected=selected, development_costs=costs, protocol_sha256=writers.files.sha(PROTOCOL.read_bytes()))
    if SELECTED.exists() and writers.files.load(SELECTED) != freeze:
        raise ValueError("Frozen one-bit selection differs")
    writers.files.save(SELECTED, freeze)
    archive = {"ons_2024_25": british["2024_25"], "gdpnow_near_zero": forecast_patterns()}
    for place in ("eu", "ea"):
        groups, *_ = study.histories(study.eurostat(place, True))
        archive[place + "_display"] = sum(groups.values(), Counter())
    receivers = {k: score(rows) for k, rows in archive.items()}
    examples = {}
    for label, rows in {"development": british["through_2023"], **archive}.items():
        found = {}
        for world in sorted(rows):
            known, bits, transcript = receipt(world)
            for q in (0, 2):
                cold = play(world, "zero", q)[0]
                with_bit = play(world, selected, q)[0]
                sign = "cheaper" if with_bit < cold else "dearer" if with_bit > cold else "equal"
                if sign not in found and sign != "equal":
                    found[sign] = dict(abstract_history=world, previous_public=known, paid_transcript=transcript,
                                       saved_bit=bits[BITS.index(selected)], caller=q, zero_bit_cost=cold,
                                       selected_bit_cost=with_bit)
        examples[label] = found
    writers.files.save(OUT, dict(frozen=freeze, development=training, receivers=receivers,
                                witnesses=examples, exhaustive=exhaustive(decoders)))


def signatures():
    paths = [OUT, SELECTED, PROTOCOL, atlanta.SEAL, migrate.SEAL, writers.ROOT / "vintage_regime_one_bit.py"]
    return {str(p.relative_to(writers.ROOT)): writers.files.sha(p.read_bytes()) for p in paths}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--record", action="store_true")
    args = p.parse_args()
    run()
    sig = signatures()
    if args.record:
        if SEAL.exists():
            raise ValueError("One-bit reference already exists")
        writers.files.save(SEAL, sig)
    elif SEAL.exists() and sig != writers.files.load(SEAL):
        raise ValueError("One-bit replay differs")
    print("Verified all eight coded receipts and unlimited-transcript control")
