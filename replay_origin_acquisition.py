"""Rebuild financial source-selection and persistent-evidence scores from frozen inputs offline."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys

import market_itch_execution as itch
import market_origin_acquisition as acquisition
import market_origin_callers as callers
import market_origin_fitting as fitting
import market_origin_memory as memory
import market_origin_relations as relations
import market_origin_synthesis as synth
import market_origin_witness_audit as audit
import plot_order_evidence as figure

ROOT = Path(__file__).resolve().parent
data = acquisition.data
DIGESTS = acquisition.DIGESTS


def inputs():
    sources = data.files.load(itch.SOURCES)
    return [
        data.PROTOCOL,
        memory.PROTOCOL,
        callers.PROTOCOL,
        synth.PROTOCOL,
        relations.PROTOCOL,
        itch.SOURCES,
        data.origin.data.SOURCES,
        acquisition.RESPONSES,
        memory.RESPONSES,
        relations.RESPONSES,
        *(
            data.origin.data.fetch_data.RAW / data.origin.data.filename(t)
            for t in data.origin.data.TICKERS
        ),
        *(itch.archive_file(s) for s in sources.values()),
    ]


def products():
    return [
        acquisition.FROZEN,
        fitting.FIT,
        memory.PARENTS,
        memory.FROZEN,
        synth.OUT,
        relations.FROZEN,
        relations.OUT,
        itch.EXTRACT,
        *(itch.extracted_file(s["venue"]) for s in itch.registered()["files"]),
        acquisition.OUT,
        memory.OUT,
        callers.OUT,
        audit.OUT,
        figure.PNG,
        figure.PDF,
    ]


def hashes(paths):
    return {str(p.relative_to(ROOT)): itch.digest(p) for p in paths}


def compare(paths, expected):
    actual = hashes(paths)
    changed = [
        k
        for k in sorted(actual.keys() | expected.keys())
        if actual.get(k) != expected.get(k)
    ]
    if changed:
        raise ValueError(f"Offline replay digest mismatch: {changed}")


def score():
    scripts = (
        "market_origin_acquisition.py",
        "market_origin_memory.py",
        "market_origin_callers.py",
    )

    def execute(name):
        subprocess.run([sys.executable, str(ROOT / name)], cwd=ROOT, check=True)

    with ThreadPoolExecutor(max_workers=len(scripts)) as pool:
        list(pool.map(execute, scripts))
    audit.run()
    figure.run()


def run():
    expected = data.files.load(DIGESTS)
    compare(inputs(), expected["inputs"])
    acquisition.freeze(False)
    fitting.fit()
    memory.freeze(False)
    synth.run()
    relations.freeze(False)
    relations.run()
    itch.extract()
    score()
    compare(products(), expected["products"])
    print(
        "Verified byte-identical input and output fingerprints",
        len(inputs()),
        len(products()),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--record",
        action="store_true",
        help="Register the initial completed reference once",
    )
    p.add_argument(
        "--score",
        action="store_true",
        help="Run the three receivers and raw-frame audit",
    )
    args = p.parse_args()
    if args.record:
        if DIGESTS.exists():
            raise ValueError("Reference digests already exist")
        data.files.save(
            DIGESTS, dict(inputs=hashes(inputs()), products=hashes(products()))
        )
    elif args.score:
        score()
    else:
        run()
