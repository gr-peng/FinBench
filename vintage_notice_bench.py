"""Test submitted source-notice interpreters on exhaustive contracts and real archive versions."""

import argparse
from collections import Counter, defaultdict
import csv
from decimal import Decimal
from functools import lru_cache
from itertools import product
import sqlite3

from receipt_interface_repair import scalar
import vintage_notice_writer as authored
import vintage_paired_experiment as study
import vintage_paired_sources as corpus
import vintage_paired_version as paired
import vintage_regime_monitor as monitor

writers = authored.writers
MANIFEST = writers.PROTOCOL.with_name("vintage_notice_business_sources.json")
OUT = writers.OUT / "vintage_notice_bench.json.gz"
SUMMARY = writers.OUT / "vintage_notice_summary.json"
SEAL = writers.OUT / "vintage_notice_sha256.json"
KINDS = ("identical", "unbound", "empty", "edits", "equality", "partial")


def reference(s):
    if s["samesnapshot"]:
        return 0
    if not s["bound"] or s["format"] == 0:
        return s["shared"]
    if s["format"] == 1:
        return s["shared"] & s["payload"]
    if s["format"] == 2:
        return s["shared"] & ~s["payload"]
    return s["shared"] & (~s["covered"] | s["payload"])


def reference_by_key(s):
    """Truth conditions on each position, independent from the vectorized dispatch above."""
    keep = 0
    for i in monitor.labels(s["shared"]):
        bit = 1 << i
        possible = set()
        for change in (False, True):
            if s["samesnapshot"]:
                allowed = not change
            elif not s["bound"]:
                allowed = True
            elif s["format"] == 1:
                allowed = not change or s["payload"] & bit
            elif s["format"] == 2:
                allowed = not change or not s["payload"] & bit
            elif s["format"] == 3 and s["covered"] & bit:
                allowed = not change or s["payload"] & bit
            else:
                allowed = True
            if allowed:
                possible.add(change)
        if True in possible:
            keep |= bit
    return keep


class SqlAdapter:
    def __init__(self, result):
        self.db = sqlite3.connect(":memory:")
        self.error = None
        try:
            if not isinstance(result, dict) or set(result) != {"suspect"}:
                raise ValueError("Expected a suspect-mask expression")
            expr = "".join(scalar(result["suspect"], {":" + f for f in authored.FIELDS}, bitwise=True))
            self.query = "SELECT (" + expr + ")"
            self.db.execute("EXPLAIN " + self.query, dict.fromkeys(authored.FIELDS, 0))
        except (ValueError, sqlite3.Error) as exc:
            self.error = str(exc)

    def __call__(self, inputs):
        if self.error is None:
            try:
                return self.db.execute(self.query, inputs).fetchone()[0]
            except sqlite3.Error:
                pass
        return None

    def close(self):
        self.db.close()


def formal_notices():
    for width in range(1, 5):
        shared = (1 << width) - 1
        for same, bound, format_, eq in product(range(2), range(2), range(4), range(2)):
            for payload, covered in product(range(1 << (width + 1)), repeat=2):
                yield dict(samesnapshot=same, bound=bound, format=format_, shared=shared,
                           payload=payload, covered=covered, endequal=eq)


def decision(fn, inputs, checked=False):
    expected = reference(inputs)
    predicted = fn(inputs)
    invalid = type(predicted) is not int or predicted < 0 or predicted & ~inputs["shared"]
    if invalid:
        proposed = expected if checked else inputs["shared"]
    else:
        proposed = predicted
    omitted = (expected & ~proposed).bit_count()
    extra = (proposed & ~expected).bit_count()
    suspect = proposed | expected if checked else proposed
    return suspect, dict(requests=1, missed_keys=omitted, extra_keys=extra, unsafe=int(omitted > 0),
                         invalid=int(bool(invalid)), checked_additions=omitted if checked else 0)


def fixture(kind, width, changed, eq):
    shared = (1 << width) - 1
    covered = sum(1 << i for i in range(0, width, 2))
    extra = 1 << width
    formats = {
        "identical": (1, 0, 3, shared | extra, 0),
        "unbound": (0, 0, 1, extra, shared),
        "empty": (0, 1, 0, 0, shared),
        "edits": (0, 1, 1, study.coarse(changed, width) | extra, shared),
        "equality": (0, 1, 2, (shared & ~changed) | extra, 0),
        "partial": (0, 1, 3, (changed & covered) | (shared & ~covered) | extra, covered),
    }
    same, bound, layout, payload, scope = formats[kind]
    return dict(samesnapshot=same, bound=bound, format=layout, shared=shared,
                payload=payload, covered=scope, endequal=eq)


def business(meta):
    path = corpus.verify(meta)
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.reader(handle))
    if (rows[1] != ["CDID", "A25M"] or rows[2] != ["Source dataset ID", "QNA"]
            or rows[5] != ["Release date", meta["label"]]):
        raise ValueError("Business investment edition differs")
    out = {}
    for i, (period, value) in enumerate(rows, 1):
        key = corpus.quarter(period)
        if key is None or key < 1997 * 4 or not value:
            continue
        if key in out or not Decimal(value).is_finite():
            raise ValueError("Duplicate or invalid quarterly growth")
        out[key] = corpus.Observation(Decimal(value), f"{path.name}:{i}")
    keys = tuple(sorted(out))
    if not keys or any(b != a + 1 for a, b in zip(keys, keys[1:])):
        raise ValueError("Missing quarterly business investment growth")
    return corpus.Archive(meta["date"], keys, {"A25M": out}, False)


@lru_cache(maxsize=65536)
def episode(before, current, guessed, guaranteed, alphabet, q, fee):
    """Run an authored assumption without hiding errors behind the verified migration executor."""
    total, old, _, _ = paired.release_cache(before, fee, "cells")
    actual = paired.output(current, alphabet, q)
    checked = tuple(1 << label if i == 0 or i == len(current) - 1 else paired.ALL
                    for i, label in enumerate(current))
    probes, full, contradiction, wrong, unsupported = 0, False, False, False, False
    while True:
        possible = paired.support(old, checked, guessed, total, alphabet, q)
        if possible == 0:
            full, contradiction = True, True
            break
        if possible.bit_count() == 1:
            verified = paired.support(old, checked, guaranteed, total, alphabet, q)
            wrong = (possible.bit_length() - 1) != actual
            unsupported = possible != verified
            break
        unknown = [i for i, m in enumerate(checked) if m == paired.ALL
                   and (i >= len(old) or guessed & (1 << i) or old[i] == paired.ALL)]
        if len(unknown) > fee:
            full = True
            break
        shape = tuple(monitor.UNKNOWN if i in unknown else 0 for i in range(len(checked)))
        probe = monitor.middle(shape, unknown)
        checked = checked[:probe] + (1 << current[probe],) + checked[probe + 1:]
        probes += 1
    return dict(wrong=int(wrong), unsupported=int(unsupported), contradiction=int(contradiction),
                point=probes, full=int(full), cost=probes + full * fee)


def base_patterns(past, present, band):
    out = Counter()
    for _, _, archived, current, added in study.windows(past, present):
        old = tuple(study.category(x.value, band) for x in archived)
        new = tuple(study.category(x.value, band) for x in current)
        changed = study.mask(i for i, (a, b) in enumerate(zip(archived, current)) if a.value != b.value)
        eq = archived[0].value == current[0].value and archived[-1].value == current[-1].value
        for mode, latest in (("cross", new), ("identical", old)):
            out[mode, "fixed", old, latest, changed if mode == "cross" else 0, eq or mode == "identical"] += 1
        if added:
            final = study.category(added.value, band)
            out["cross", "extended", old, new + (final,), changed, eq] += 1
    return out


def evaluate(past, present, all_policies, band):
    patterns = base_patterns(past, present, band)
    report = defaultdict(Counter)
    for (mode, extent, old, latest, changed, eq), n in patterns.items():
        for kind in (("identical",) if mode == "identical" else KINDS[1:]):
            s = fixture(kind, len(old), changed, int(eq))
            minimum = reference(s)
            for name, policy in all_policies.items():
                predicted, diag = decision(policy, s, name.startswith("checked/"))
                stratum = "numeric_edit" if changed else "same_values"
                for q, fee in product((0, 2), study.FEES):
                    result = episode(old, latest, predicted, minimum, 3, q, fee)
                    if name.startswith(("reference", "cold", "checked/")) and (result["wrong"] or result["unsupported"]):
                        raise ValueError("Sound guard failed an original source window")
                    keys = (f"{extent}/{kind}/{stratum}/{q}/{fee}/{name}", f"all/{q}/{fee}/{name}")
                    for k in keys:
                        for metric, x in {**diag, **result}.items():
                            report[k][metric] += x * n
    return report


def run():
    frozen = writers.files.load(authored.FROZEN)
    if frozen["protocol_sha256"] != writers.files.sha(authored.PROTOCOL.read_bytes()):
        raise ValueError("Model batch was not frozen under the recorded protocol")
    models = {k: SqlAdapter(v["source"]) for k, v in frozen["policies"].items()}
    parent = SqlAdapter({"suspect": authored.PARENT})
    all_policies = {"parent": parent, "reference": reference, "cold": lambda s: s["shared"], **models,
                    **{"checked/" + k: model for k, model in models.items()}}
    formal = defaultdict(Counter)
    try:
        for s in formal_notices():
            if reference(s) != reference_by_key(s):
                raise ValueError("Reference dispatch disagrees with positional schema")
            for key, policy in all_policies.items():
                _, result = decision(policy, s, checked=key.startswith("checked/"))
                formal[key].update(result)
        manifest = writers.files.load(MANIFEST)
        editions = [business(doc) for doc in manifest["editions"]]
        reports = {}
        compact = {}
        for past, present in zip(editions, editions[1:]):
            key = f"{past.release}/{present.release}"
            paired_scores = {x: evaluate(past, present, all_policies, Decimal(x)) for x in ("0", "0.25")}
            coverage = corpus.align(past, present)
            reports[key] = dict(coverage=coverage, scores=paired_scores)
            compact[key] = dict(coverage=coverage, fee4={
                x: {k: v for k, v in table.items() if k.startswith("all/") and "/4/" in k}
                for x, table in paired_scores.items()})
        result = dict(contracts=formal, pairs=reports, compilation_errors={k: v.error for k, v in models.items()})
        writers.files.save(OUT, result)
        writers.files.save(SUMMARY, dict(contracts=formal, pairs=compact, compilation_errors=result["compilation_errors"]))
    finally:
        for m in (parent, *models.values()):
            m.close()
    return formal["reference"]["requests"]


def fingerprints():
    docs = writers.files.load(MANIFEST)
    paths = [authored.PROTOCOL, authored.CACHE, authored.FROZEN, MANIFEST, study.SEAL, OUT, SUMMARY,
             writers.ROOT / "vintage_notice_bench.py", writers.ROOT / "vintage_notice_writer.py",
             *(corpus.RAW / d["file"] for d in docs["editions"])]
    return {str(p.relative_to(writers.ROOT)): writers.files.sha(p.read_bytes()) for p in paths}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    authored.freeze(False)
    n = run()
    hashes = fingerprints()
    if args.record:
        if SEAL.exists():
            raise ValueError("Notice benchmark reference already exists")
        writers.files.save(SEAL, hashes)
    elif SEAL.exists() and hashes != writers.files.load(SEAL):
        raise ValueError("Frozen notice benchmark differs")
    print(f"Verified {n:,} tool-notice inputs and two fresh source pairs")
