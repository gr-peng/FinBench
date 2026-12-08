"""Learn which previously cached Close values survive real connector releases."""

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal
from itertools import product

from benchmark import stable
from campus_api import Campus, FLASH
from native_route_bench import OUT as RESULTS
from scope_experiment import FlashBank
import yfinance_semantics as native

OUT = RESULTS / "yfinance_receipt_evolution.json"
ARCHIVE = RESULTS / "yfinance_receipt_evolution_responses.jsonl"
BASIS = ("quote", "adjusted")
DEFAULT = "omitted"
MODES = (*BASIS, DEFAULT)
SEQUENCES = {
    "restart_then_upgrade": ("0.2.50", "0.2.50", "0.2.51", "0.2.54"),
    "skip_release": ("0.2.50", "0.2.54", "0.2.54"),
    "already_adjusted": ("0.2.51", "0.2.51", "0.2.54"),
}
PROCEDURAL = (
    "retain_all",
    "cold",
    "version_cache",
    "pin_explicit",
    "ordered",
    "contrast",
    "batch",
    "native_schema",
)
MODEL = ("model_ordered", "model_contrast", "model_choose")
MENU_SIZE = 5


@dataclass(frozen=True)
class Receipt:
    release: str
    close: float
    basis: str | None


@dataclass(frozen=True)
class Download:
    close: float
    separate_adjusted: bool


def prices():
    return {
        (row["version"], row["ticker"], row["trade_date"], row["call"]): Download(
            row["close"], row["has_separate_adjusted_column"]
        )
        for row in json.loads(native.OUT.read_text())["rows"]
    }


def display(price, resolution):
    scaled = Decimal(str(price)) / Decimal(resolution)
    return int(scaled.to_integral_value(rounding=ROUND_HALF_UP))


def witness_panel(book, seed_release, ticker, days, resolution):
    return {
        key: {
            basis: display(book[seed_release, ticker, day, basis].close, resolution)
            for basis in BASIS
        }
        for key, day in enumerate(days, start=1)
    }


def compatible(panel, observed):
    return tuple(
        basis
        for basis in BASIS
        if all(panel[i][basis] == value for i, value in observed.items())
    )


def choose_probes(method, panel, budget):
    if method == "batch":
        return tuple(panel) if budget else ()
    if method in {"ordered", "model_ordered"}:
        return tuple(panel)[:budget]
    if method in {"contrast", "model_contrast"}:
        return tuple(
            key for key, values in panel.items() if len(set(values.values())) > 1
        )[: min(budget, 1)]
    return ()


def model_action(bank, instructions, visible, key, allowed):
    reply = bank.get(
        instructions + "\n" + json.dumps(visible, sort_keys=True, separators=(",", ":"))
    )
    text = (reply["text"] or "").strip()
    if text.startswith("```") and text.endswith("```"):
        text = text.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
    try:
        result = json.loads(text)
    except json.JSONDecodeError:
        result = None
    value = (
        result.get(key) if isinstance(result, dict) and set(result) == {key} else None
    )
    if type(value) not in (int, str) or value not in allowed:
        value = None
    return value, reply["billing_id"]


def observe(
    book, seed, release, ticker, days, resolution, policy, budget, previous, bank
):
    panel = witness_panel(book, seed, ticker, days, resolution)
    probes = choose_probes(policy, panel, budget)
    # Visibility is exactly what is preserved by the harness. The actual versions
    # are used by its runtime adapter and the evaluator, never sent to the editor.
    visible = {
        "previous_default_guess": previous,
        "reference_closes_by_probe": panel,
        "rendering_resolution_dollars": str(resolution),
    }
    bills = []
    if policy == "model_choose" and budget:
        probe, bill = model_action(
            bank,
            "An updated connector returns an unlabeled Close. Select one probe that will identify "
            "which of the two explicit price bases its omitted-argument call uses. The tables contain "
            "the two possible rendered values. If no available probe can identify it, return null. "
            'Return only {"probe": 1} with your selected integer, or {"probe": null}.',
            visible,
            "probe",
            panel,
        )
        bills.append(bill)
        probes = () if probe is None else (probe,)
    observed = {
        i: display(book[release, ticker, days[i - 1], DEFAULT].close, resolution)
        for i in probes
    }
    supported = compatible(panel, observed)
    schema_read = policy == "native_schema" and budget > 0
    if schema_read:
        has_column = book[release, ticker, days[0], DEFAULT].separate_adjusted
        supported = ("quote" if has_column else "adjusted",)
    certified = supported[0] if len(supported) == 1 else None
    if policy in MODEL:
        visible["new_connector_default_closes"] = observed
        reported, bill = model_action(
            bank,
            "Update the deployed default price-basis rule. The current omitted-argument answer must use "
            "one of the two explicit price bases. Match current rendered Close to the saved reference "
            "for each probed ID. The connector may change at any deployment. Return only "
            '{"basis":"quote"}, {"basis":"adjusted"}, or {"basis":null} when both still fit.',
            visible,
            "basis",
            BASIS,
        )
        bills.append(bill)
    else:
        reported = certified
    return {
        "panel": panel,
        "probes": observed,
        "paid_calls": int(bool(probes))
        if policy == "batch"
        else len(probes) + int(schema_read),
        "schema_read": schema_read,
        "supported": supported,
        "certified": certified,
        "proposed": reported,
        "billing_ids": bills,
    }


def actual_basis(book, release, ticker, day):
    current = book[release, ticker, day, DEFAULT].close
    matches = [
        basis for basis in BASIS if current == book[release, ticker, day, basis].close
    ]
    if len(matches) != 1:
        raise ValueError(f"Non-distinguishing evaluation row {release} {ticker} {day}")
    return matches[0]


def can_reuse(old, mode, release, current_basis, policy):
    if policy == "cold":
        return False
    if policy == "retain_all":
        return True
    if policy == "version_cache":
        return old.release == release
    if mode in BASIS:
        return old.basis == mode
    return current_basis is not None and old.basis == current_basis


def seed_cache(book, release, ticker, day):
    basis = actual_basis(book, release, ticker, day)
    # Learn the starting default on calibration data and tag historical receipts.
    return {
        (symbol, date, mode): Receipt(
            release, result.close, mode if mode in BASIS else basis
        )
        for (version, symbol, date, mode), result in book.items()
        if version == release and symbol != ticker
    }


def serve(book, cache, release, basis, policy):
    fresh = set()
    counts = Counter(
        cached=0, incorrect=0, provider_rows=0, explicit_cached=0, default_cached=0
    )
    for (symbol, day, mode), old in cache.items():
        reference = book[release, symbol, day, mode].close
        if can_reuse(old, mode, release, basis, policy):
            value = old.close
            counts["cached"] += 1
            counts["default_cached" if mode == DEFAULT else "explicit_cached"] += 1
        else:
            value = reference
            cache[symbol, day, mode] = Receipt(
                release, value, basis if mode == DEFAULT else mode
            )
            fresh.add((symbol, mode))
            counts["provider_rows"] += 1
        counts["incorrect"] += value != reference
    return {"published": len(cache), "provider_batch_reads": len(fresh), **counts}


def replay(
    book, epochs, ticker, days, resolution, policy, budget, bank=None, shield=False
):
    seed = epochs[0]
    cache = seed_cache(book, seed, ticker, days[0])
    previous = actual_basis(book, seed, ticker, days[0])
    rows = []
    for edition, release in enumerate(epochs[1:], start=1):
        feedback = observe(
            book,
            seed,
            release,
            ticker,
            days,
            resolution,
            policy,
            budget,
            previous,
            bank,
        )
        proposed = feedback["proposed"]
        active = feedback["certified"] if shield else proposed
        # The shield controls deployment without changing the editor's prompts.
        previous = proposed
        rows.append(
            {
                "edition": edition,
                "release": release,
                "basis": actual_basis(book, release, ticker, days[0]),
                **feedback,
                "used": active,
                **serve(book, cache, release, active, policy),
            }
        )
    return rows


def rolling_upgrades(book, panels):
    """Interleave authentic releases, delimiting what a worker can attest to."""
    original, changed, later = native.VERSIONS
    sources = json.loads((native.SOURCE / "sources.json").read_text())
    fingerprints = {
        release: stable(
            *(
                r["git_blob"]
                for r in sources
                if r["version"] == release and r["path"].endswith(".py")
            )
        )[:16]
        for release in native.VERSIONS
    }
    paths = (
        ((original, changed), (changed, changed), (later, changed), (later, later)),
        ((changed, original), (changed, changed), (changed, later), (later, later)),
    )
    policies = (
        "pin_explicit",
        "version_cache",
        "global_replay",
        "worker_scoped",
        "build_scoped",
    )
    traces = []
    for sequence, (ticker, days), policy in product(paths, panels, policies):
        caches = [seed_cache(book, original, ticker, days[0]) for _ in range(2)]
        traces_by_build = {
            fingerprints[original]: actual_basis(book, original, ticker, days[0])
        }
        editions = []
        for releases in sequence:
            lineage = tuple(fingerprints[release] for release in releases)
            bases = [None, None]
            probes = {}
            if policy in ("global_replay", "worker_scoped"):
                probes[0] = observe(
                    book,
                    original,
                    releases[0],
                    ticker,
                    days,
                    "0.01",
                    "contrast",
                    1,
                    None,
                    None,
                )
                bases[0] = probes[0]["certified"]
                if policy == "global_replay":
                    bases[1] = bases[0]
            if policy == "build_scoped":
                unseen = next(
                    (i for i, key in enumerate(lineage) if key not in traces_by_build),
                    None,
                )
                if unseen is not None:
                    probe = observe(
                        book,
                        original,
                        releases[unseen],
                        ticker,
                        days,
                        "0.01",
                        "contrast",
                        1,
                        None,
                        None,
                    )
                    probes[unseen] = probe
                    if probe["certified"] is not None:
                        traces_by_build[lineage[unseen]] = probe["certified"]
                bases = [traces_by_build.get(key) for key in lineage]
            editions.append(
                {
                    "releases": releases,
                    "fingerprints": lineage,
                    "bases": bases,
                    "probe_reads": sum(p["paid_calls"] for p in probes.values()),
                    "observed": {i: p["probes"] for i, p in probes.items()},
                    "workers": [
                        serve(book, cache, release, basis, policy)
                        for cache, release, basis in zip(
                            caches, releases, bases, strict=True
                        )
                    ],
                }
            )
        traces.append(
            {
                "policy": policy,
                "calibration_ticker": ticker,
                "days": days,
                "editions": editions,
            }
        )
    totals = {}
    for trace in traces:
        counts = totals.setdefault(trace["policy"], Counter())
        for row in trace["editions"]:
            counts["probe_reads"] += row["probe_reads"]
            for worker in row["workers"]:
                counts.update(
                    {
                        k: worker[k]
                        for k in (
                            "incorrect",
                            "published",
                            "provider_batch_reads",
                            "default_cached",
                        )
                    }
                )
    return {"summary": {k: dict(v) for k, v in totals.items()}, "tracks": traces}


def summarize(tracks):
    summary = {}
    for track in tracks:
        mode = track["policy"] + ("_verified" if track["shield"] else "")
        key = f"{track['resolution']}/{track['budget']}/{mode}"
        counts = summary.setdefault(key, Counter())
        counts["streams"] += 1
        counts["streams_without_wrong"] += int(
            not any(row["incorrect"] for row in track["rows"])
        )
        for row in track["rows"]:
            counts.update(
                {
                    k: row[k]
                    for k in (
                        "cached",
                        "default_cached",
                        "incorrect",
                        "published",
                        "provider_rows",
                        "provider_batch_reads",
                    )
                }
            )
            counts["probe_reads"] += row["paid_calls"]
            counts["probe_values"] += len(row["probes"])
            counts["identified"] += row["certified"] == row["basis"]
            counts["reported_exact"] += row["proposed"] == row["basis"]
            counts["reported_without_support"] += (
                row["proposed"] is not None and row["certified"] is None
            )
            counts["editions"] += 1
    return {key: dict(value) for key, value in summary.items()}


def track(book, spec, bank=None, shield=False):
    path, ticker, days, resolution, policy, budget = spec
    return {
        "path": path,
        "ticker": ticker,
        "days": days,
        "resolution": resolution,
        "policy": policy,
        "budget": budget,
        "shield": shield,
        "rows": replay(
            book,
            SEQUENCES[path],
            ticker,
            days,
            resolution,
            policy,
            budget,
            bank,
            shield,
        ),
    }


def run(live=False, model=True, workers=1):
    book = prices()
    panels = []
    for ticker in native.TICKERS:
        days = sorted({d for _, symbol, d, _ in book if ticker == symbol})
        panels.extend(
            (ticker, tuple(days[i : i + MENU_SIZE]))
            for i in range(0, len(days) - MENU_SIZE + 1, MENU_SIZE)
        )
    specs = [
        (path, ticker, days, resolution, policy, budget)
        for path, (ticker, days), resolution, policy, budget in product(
            SEQUENCES, panels, ("0.01", "10"), PROCEDURAL, (0, 1)
        )
    ]
    traces = [track(book, spec) for spec in specs]
    if model:
        bank = FlashBank(
            Campus(FLASH) if live else None,
            cache_path=ARCHIVE,
            label="yfinance_receipt_evolution",
            ordinary_limit=100,
        )
        # Select a disjoint early and late calibration panel for each instrument.
        model_panels = [panel for i, panel in enumerate(panels) if i % 4 in (0, 3)]
        model_specs = [
            (path, ticker, days, resolution, policy, 1)
            for path, (ticker, days), resolution, policy in product(
                SEQUENCES, model_panels, ("10",), MODEL
            )
        ]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            traces.extend(pool.map(lambda spec: track(book, spec, bank), model_specs))
            traces.extend(
                pool.map(lambda spec: track(book, spec, bank, shield=True), model_specs)
            )
    result = {
        "summary": summarize(traces),
        "tracks": traces,
        "rolling": rolling_upgrades(book, panels),
    }
    OUT.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n")
    print(
        json.dumps(
            {
                "single_release": result["summary"],
                "rolling": result["rolling"]["summary"],
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--protocol-only", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    run(args.live, not args.protocol_only, args.workers)
