"""Count admissible receipt patches and find a minimum cost-sensitive witness set."""

import argparse
from hashlib import sha256
from itertools import combinations, product

import vintage_fork_receipt_feedback as reflection

first, policy, files = reflection.first, reflection.policy, reflection.files
OUT = reflection.OUT.with_name("vintage_fork_receipt_identification.json.gz")
SUMMARY = reflection.SUMMARY.with_name("vintage_fork_receipt_identification_summary.json")
SEAL = reflection.SEAL.with_name("vintage_fork_receipt_identification_sha256.json")


def local_truth(suites, axis, receipts_fee, stamp, subset, modes):
    authority = first.references()["minimal_adaptive"]
    minimum = policy.score_witnesses(suites, authority, receipts_fee, stamp)
    correct, affordable = {}, {}
    for label, event in suites.items():
        kind, delivery = event[0].notice, event[0].delivery
        pairs = {}
        for keys, mode in product(subset, modes):
            patch = dict(keys={kind: keys}, modes={delivery: mode})
            status = policy.apply(event, patch, receipts_fee, stamp)[0]
            safe = all(status[tag] == 0 for tag in ("wrong_scope", "stale", "wrong_bit"))
            economical = safe and reflection.amount(status) <= reflection.amount(minimum[label])
            pairs[keys, mode] = safe, economical
        correct[label], affordable[label] = [], []
        for i, (kn, kl, mp, ml) in enumerate(axis):
            key = kn if kind == "next_snapshot" else kl
            method = mp if delivery == "prompt" else ml
            safe, economical = pairs[key, method]
            if safe:
                correct[label].append(i)
            if economical:
                affordable[label].append(i)
    return {k: mask(ids) for k, ids in correct.items()}, {k: mask(ids) for k, ids in affordable.items()}


def mask(ids):
    bits = 0
    for i in ids:
        bits |= 1 << i
    return bits


def intersect(names, masks, all_states):
    selected = all_states
    for n in names:
        selected &= masks[n]
    return selected


def minimal_certificate(masks, all_states):
    names = sorted(masks)
    target = intersect(names, masks, all_states)
    required = [n for n in names if intersect((k for k in names if k != n), masks, all_states) != target]
    optional = [n for n in names if n not in required]
    starting = intersect(required, masks, all_states)
    for n in range(len(optional) + 1):
        for cover in combinations(optional, n):
            if intersect(cover, masks, starting) == target:
                return sorted((*required, *cover)), required
    raise ValueError("Full witness suite failed to characterize its own feasible set")


def program_space(cfg):
    subsets = [c for n in range(len(policy.FIELDS) + 1) for c in combinations(policy.FIELDS, n)]
    axes = list(product(subsets, subsets, policy.MODES, policy.MODES))
    universe = (1 << len(axes)) - 1
    suites = policy.witness_suites()
    safe, metered = local_truth(suites, axes, cfg["receipt_fee"], cfg["stamp_fee"], subsets, policy.MODES)
    exact = intersect(metered, metered, universe)
    certificate, mandatory = minimal_certificate(metered, universe)
    axis_results = {"paired": {"safe_programs": intersect(safe, safe, universe).bit_count(),
                               "fee_compliant_programs": exact.bit_count()}}
    for arm in ("omit_horizon", "omit_lag"):
        scope, charged = local_truth(first.evidence(arm), axes, cfg["receipt_fee"], cfg["stamp_fee"], subsets, policy.MODES)
        axis_results[arm] = {"safe_programs": intersect(scope, scope, universe).bit_count(),
                             "fee_compliant_programs": intersect(charged, charged, universe).bit_count()}
    survivors = []
    for j, (kn, kl, mp, ml) in enumerate(axes):
        if (exact >> j) & 1:
            survivors.append(dict(keys=dict(next_snapshot=list(kn), prolonged_outage=list(kl)), modes=dict(prompt=mp, lagged=ml)))
    return dict(programs=len(axes), training_witness_pairs=len(suites), accepted=survivors, minimum_pairs=certificate,
                individually_necessary_pairs=mandatory, min_receipt_spend=2 * cfg["receipt_fee"] * len(certificate),
                full_receipt_spend=2 * cfg["receipt_fee"] * len(suites), ablations=axis_results)


def unchanged(data, delivery, seed):
    archives = {k: i for i, k in enumerate(sorted({row[0] for row in data}))}
    order = sorted(data, key=lambda k: (k[1], sha256(f"{seed}/{k[4]}".encode()).digest()))
    for archive, successor, entitlement, end, client, kind, scenarios in order:
        state = scenarios[(archives[archive] + 2 * entitlement + seed) % 3]
        yield policy.Visit(kind, archive, successor, entitlement, end, client, delivery, 0, 0,
                           state["short_bit"] if kind == "next_snapshot" else state["long_bit"], state["cost"])


def compare_stable(cfg, best):
    frozen = files.load(reflection.FIT)
    manifest = files.load(first.MANIFEST)
    if manifest["fit"] != files.sha(first.FIT.read_bytes()):
        raise ValueError("Matched no-amendment sensitivity requires the same receivers")
    books = first.study.editions(manifest["assets"], cfg["receiver_vintages"])
    layout = files.load(first.study.market.PROTOCOL)["arrival"]
    proposals = {**frozen["programs"], "identified": policy.parse(best)}
    outcomes = {}
    for rate in cfg["region_fees"]:
        data = tuple(first.cohort(books, layout, rate, cfg["client_seeds"]))
        for delivery, seed in product(policy.DELIVERIES, cfg["schedule_seeds"]):
            stable = tuple(unchanged(data, delivery, seed))
            amended = tuple(first.timeline(data, delivery, seed))
            if [r.client for r in stable] != [r.client for r in amended]:
                raise ValueError("A correction changed which customers arrived")
            for kind, visits in (("stable", stable), ("amended", amended)):
                for name, program in proposals.items():
                    outcomes[f"{rate}/{delivery}/{seed}/{kind}/{name}"] = policy.apply(visits, program, cfg["receipt_fee"], cfg["stamp_fee"])[0]
    return outcomes


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    config = files.load(first.PROTOCOL)
    summary = program_space(config)
    if len(summary["accepted"]) != 1:
        raise ValueError("The current finite unit suite no longer identifies a unique economical executable program")
    results = dict(identification=summary, matched_stability=compare_stable(config, summary["accepted"][0]))
    files.save(OUT, results)
    files.save(SUMMARY, results)
    paths = (OUT, SUMMARY, reflection.SEAL, first.ROOT / "vintage_fork_receipt_identification.py")
    stamps = {str(p.relative_to(first.ROOT)): files.sha(p.read_bytes()) for p in paths}
    if args.record:
        first.study.valuation.interventions.scope.recorded(SEAL, stamps)
    elif stamps != files.load(SEAL):
        raise ValueError("Receipt identification did not reproduce")
    print(f"Identified one program among {summary['programs']} with {len(summary['minimum_pairs'])} metered witness pairs", flush=True)
