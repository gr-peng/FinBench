"""Test archive-acquisition edits on UK GDP and replay the crossed authoring treatment."""

import argparse
from calendar import month_abbr
from collections import Counter
import re

import openpyxl
from openpyxl.utils import get_column_letter

import vintage_probe as sim
import vintage_probe_data as data
import vintage_probe_experiment as study
import vintage_probe_surface as edit
import vintage_probe_writer as writers

MANIFEST = writers.PROTOCOL.with_name("vintage_probe_ons.json")
OUT = writers.OUT / "vintage_probe_uk_evaluation.json.gz"
SUMMARY = writers.OUT / "vintage_probe_uk_summary.json"
SEAL = writers.OUT / "vintage_probe_uk_sha256.json"
MONTH = {m.lower(): n for n, m in enumerate(month_abbr) if n}


def release_month(header):
    m = re.match(r"\s*([A-Za-z]+)[- ]\s*(\d{4}|\d{2})", str(header))
    if not m or m[1][:3].lower() not in MONTH:
        raise ValueError("Unknown ONS publication month")
    y = int(m[2])
    if y < 100:
        y += 1900 if y >= 55 else 2000
    return y * 12 + MONTH[m[1][:3].lower()]


def ods():
    meta = writers.files.load(MANIFEST)
    path = data.vint.RAW / meta["file"]
    if data.vint.codec.itch.digest(path) != meta["sha256"] or path.stat().st_size != meta["bytes"]:
        raise ValueError("UK snapshot differs")
    w = openpyxl.load_workbook(path, read_only=True, data_only=True)
    levels = {f"Q{q} {year}": [] for year in range(2000, 2024) for q in range(1,5)}
    locations = {k: [] for k in levels}
    months = []
    try:
        for name in meta["sheets"]:
            rows = list(w[name].values)
            if rows[3][0].strip() != "Publication date and time period":
                raise ValueError("Unknown UK vintage schema")
            selected = [(n, release_month(h)) for n, h in enumerate(rows[3][1:], 1)
                        if release_month(h) >= 1999 * 12 + 12]
            months.extend(date for _, date in selected)
            labels = {r[0].strip(): (i, r) for i, r in enumerate(rows[4:], 5) if isinstance(r[0], str)}
            for period, series in levels.items():
                rownum, row = labels.get(period, (None, None))
                for col, _ in selected:
                    value = data.vint.value(row[col]) if row else None
                    series.append(value)
                    locations[period].append(f"{name}!{get_column_letter(col + 1)}{rownum}" if row else None)
    finally:
        w.close()
    if (not months or months[0] != 1999 * 12 + 12 or months[-1] != 2026 * 12 + 11
            or any(b <= a for a, b in zip(months, months[1:]))):
        raise ValueError("Out-of-order or out-of-edition ONS releases")
    result = data.Panel()
    for period, cells in levels.items():
        result.add(period, cells, locations[period])
    return result


def score_submission(submission):
    policy = (edit.GatedPolicy if set(submission) == set(edit.GATED_PARENT) else sim.SqlPolicy)(submission)
    try:
        return study.score_one(policy, {**data.datasets(), "uk_ons": ods()}, verification=True)
    finally:
        policy.close()


def period_metrics(policy, panel):
    cache = {}
    rows = {}
    for period, hist in panel.periods.items():
        total = Counter()
        for (g, w), n in hist.items():
            if (g, w) not in cache:
                item = Counter()
                for q in sim.cutoffs(g):
                    item.update(sim.run(policy, g, w, q, 4))
                cache[g, w] = item
            study.counts(total, cache[g, w], n)
        rows[period] = total
    return rows


def visibility_contrasts(rows):
    comparisons = {}
    for k, hidden in rows.items():
        if "/hidden/" not in k:
            continue
        shown = rows[k.replace("/hidden/", "/shown/")]
        counts = {}
        for metric in ("wrong", "unsupported", "invalid", "cost"):
            signs = Counter()
            for period, metrics in hidden.items():
                delta = metrics[metric] - shown[period][metric]
                signs["less" if delta < 0 else "more" if delta > 0 else "equal"] += 1
                signs["total_delta"] += delta
            counts[metric] = signs
        comparisons[k] = counts
    return comparisons


def evaluate():
    sources = data.datasets()
    sources["uk_ons"] = ods()
    uk = {"uk_ons": sources["uk_ons"]}
    programs = writers.files.load(edit.FROZEN)
    if programs["protocol_sha256"] != writers.files.sha(edit.PROTOCOL.read_bytes()):
        raise ValueError("Visibility protocol changed")
    scores = {}
    by_period = {}
    for k, v in programs["proposals"].items():
        policy = (edit.GatedPolicy if "/gated/" in k else sim.SqlPolicy)(v["source"])
        try:
            scores[k] = study.score_one(policy, sources, verification=True)
            by_period[k] = period_metrics(policy, uk["uk_ons"])
        finally:
            policy.close()
    for stage, path in (("initial", writers.FROZEN), ("second", study.second.FROZEN)):
        for k, v in writers.files.load(path)["proposals"].items():
            policy = sim.SqlPolicy(v["source"])
            try:
                scores[stage + "/" + k] = study.score_one(policy, uk, verification=False)
            finally:
                policy.close()
    controls = {"minimum": "minimum", "full": lambda s: sim.FULL, "exact_for_all": "exact_for_all",
                "descending": sim.exact_or_probe, "ascending": lambda s: sim.exact_or_probe(s, ascending=True),
                "fee_gate": lambda s: sim.exact_or_probe(s, limit=True),
                "cpi_tree": sim.LearnedTree(sources["dev_cpi"].patterns()), "uniform_tree": sim.LearnedTree({})}
    for key, policy in controls.items():
        scores[key] = study.score_one(policy, uk)
    parent = sim.SqlPolicy({"action": writers.PARENT})
    try:
        scores["parent"] = study.score_one(parent, uk)
    finally:
        parent.close()
    coverage = uk["uk_ons"].coverage()
    contrasts = study.cluster_comparisons(uk, controls["cpi_tree"], controls["uniform_tree"])
    visibility = visibility_contrasts(by_period)
    writers.files.save(OUT, dict(coverage=coverage, scores=scores, paired_control_periods=contrasts,
                                 paired_visibility_periods=visibility))
    summary = {}
    for k, record in scores.items():
        pnl = record["panels"]["uk_ons"]
        formal = sum((Counter(v) for v in record["synthetic"].values()), Counter())
        summary[k] = dict(exact=pnl["4/exact"], alert=pnl["4/alert"],
                          synthetic_wrong=formal["wrong"] if formal else None,
                          synthetic_unsupported=formal["unsupported"] if formal else None)
    writers.files.save(SUMMARY, dict(coverage=coverage, fee4=summary, paired_control_periods=contrasts,
                                     paired_visibility_periods=visibility))
    return scores


def signatures():
    paths = [MANIFEST, data.vint.RAW / writers.files.load(MANIFEST)["file"], edit.PROTOCOL, edit.FROZEN, edit.CACHE,
             writers.ROOT / "vintage_probe_uk.py", writers.ROOT / "vintage_probe_surface.py", OUT, SUMMARY, study.SEAL]
    return {str(p.relative_to(writers.ROOT)): data.vint.codec.itch.digest(p) for p in paths}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--record", action="store_true")
    args = p.parse_args()
    edit.freeze(False)
    scores = evaluate()
    sig = signatures()
    if args.record:
        if SEAL.exists():
            raise ValueError("UK reference already exists")
        writers.files.save(SEAL, sig)
    elif SEAL.exists() and sig != writers.files.load(SEAL):
        raise ValueError("UK replay differs")
    print(f"Verified {len(scores)} policy entries on ONS, with {len(sig)} reproduction fingerprints")
