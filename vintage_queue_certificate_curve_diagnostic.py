"""Audit price-frontier transfer on every offered held path, including declined trials."""

import argparse
from collections import Counter

import numpy as np

import vintage_queue_certificate_curve as curve
import vintage_queue_certificate_curve_experiment as study

OUT = study.SUMMARY.with_name(f"{study.NAME}_diagnostic.json")


def concordance(predictions, positive):
    scores = np.array(predictions)
    mask = np.array(positive, dtype=bool)
    a, b = scores[mask, None], scores[None, ~mask]
    if not a.size or not b.size:
        return None
    return float(((a > b) + .5 * (a == b)).mean())


def audit():
    for path, digest in study.files.load(study.SEAL).items():
        if study.files.sha((study.ROOT / path).read_bytes()) != digest:
            raise ValueError(f"Certified-path score input changed: {path}")
    cfg = study.files.load(study.PROTOCOL)
    archive = study.files.load(study.MANIFEST)
    truth = study.methods.tariffs_for(cfg)
    registry = tuple(truth.values())
    bank = curve.PathBank(study.files.load(study.BANK)["rows"], cfg["neighbors"])
    rows = {str(price): [] for price in cfg["rates"]}
    panel_counts = {}
    for name, term, receiver, market, slots, groups, _ in study.methods.prior.prior.panel_data(cfg, archive):
        plausible = 0
        for i, case in enumerate(market):
            if not study.methods.prior.forecast(case, registry)[0]:
                continue
            pair = study.new_pair(receiver, slots[i], groups)
            try:
                exact = joint_evidence_planner(pair, cfg)
                read = study.methods.prior.make_reader(receiver.batches[i])
                deterministic = []
                for tariff in registry:
                    gain = study.actual_gain(case, tariff)
                    public, path = curve.observed_path(case, exact, exact.new((tariff,)), read)
                    if path[-1] != (gain, gain):
                        raise ValueError("A hypothetical full shadow disagrees with the acquired receipt outcome")
                    deterministic.append((public[0], path, gain))
                for price in cfg["rates"]:
                    quote = cfg["quote_price"]
                    horizon = int((cfg["cap"] - quote) // price)
                    checks = []
                    for feature, path, gain in deterministic:
                        estimate = bank.estimate(feature, 0, price, quote, horizon)
                        plan, value = curve.best_depth(estimate, price)
                        wanted, gross, depth = curve.finish_at(path, gain, horizon, price, quote)
                        frontier = curve.break_even_price(path[:horizon + 1], quote)
                        if wanted != (price < frontier - 1e-9):
                            raise ValueError("Replay and critical-price bound disagree")
                        actual = max(0, gross - depth * price) if wanted else 0
                        continuation = max((point.net(price) for point in estimate[1:]), default=0.)
                        checks.append(dict(score=value, forced_score=continuation,
                                           max_prob=estimate[-1].probability, certified=wanted,
                                           terminal_oracle=actual, choices=plan, cheapest_steps=depth if wanted else None))
                    expected = sum(max(0, x["score"]) for x in checks) / len(checks) - quote
                    usable = max(0, sum(x["terminal_oracle"] for x in checks) / len(checks) - quote)
                    rows[str(price)].append(dict(panel=f"{name}/{term}", authority=case.authority,
                                                quote_value=expected, net_oracle=usable, evaluations=checks))
                plausible += 1
            finally:
                pair.close()
        panel_counts[f"{name}/{term}"] = plausible
    total = {}
    for price, paths in rows.items():
        individual = [row for trial in paths for row in trial["evaluations"]]
        values = [tr["quote_value"] for tr in paths]
        positive = [tr["net_oracle"] > 0 for tr in paths]
        counts = Counter(row["cheapest_steps"] for row in individual if row["cheapest_steps"] is not None)
        average_probability = [float(np.mean([p["max_prob"] for p in trial["evaluations"]])) for trial in paths]
        forced_continuation = [float(np.mean([p["forced_score"] for p in trial["evaluations"]])) for trial in paths]
        total[price] = dict(offered_pairs=len(paths), profitable_pairs=sum(positive),
                            rank_concordance=concordance(values, positive),
                            probability_concordance=concordance(average_probability, positive),
                            forced_concordance=concordance(forced_continuation, positive),
                            predicted_probability=float(np.mean([r["max_prob"] for r in individual])),
                            certified_rate=float(np.mean([r["certified"] for r in individual])),
                            brier=float(np.mean([(r["max_prob"] - r["certified"]) ** 2 for r in individual])),
                            steps_by_certificate={str(k): v for k, v in counts.items()},
                            positive_entry=sum(v > 1e-9 for v in values),
                            oracle_net=sum(tr["net_oracle"] for tr in paths) * len(registry))
    return dict(prices=total, rows=rows, by_panel=panel_counts, source=study.files.sha(study.SEAL.read_bytes()))


def joint_evidence_planner(pair, cfg):
    return study.joint.Planner(pair, 1., cfg["quote_price"], 100, "none", 1, cfg["seed"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    report = audit()
    if args.record:
        study.record(OUT, report)
    elif report != study.files.load(OUT):
        raise ValueError("Proof frontier diagnosis did not reproduce")
    print(report["prices"])
